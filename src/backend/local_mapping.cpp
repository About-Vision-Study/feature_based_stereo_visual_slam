#include "visual_slam/backend/local_mapping.hpp"

#include <algorithm>
#include <chrono>
#include <iterator>
#include <utility>

#include <rclcpp/logging.hpp>
#include <rclcpp/time.hpp>
#include <rclcpp/utilities.hpp>

namespace visual_slam
{

LocalMapping::LocalMapping(const CameraRig & rig, MapStore & map, IPoseGraph & pose_graph, ILoopDetector & loop_detector, KeyframeCallback on_keyframe,
                           rclcpp::Logger logger)
: rig_(rig),
  map_(map),
  pose_graph_(pose_graph),
  loop_detector_(loop_detector),
  on_keyframe_(std::move(on_keyframe)),
  logger_(std::move(logger))
{}

LocalMapping::~LocalMapping()
{
  stop();
}

void LocalMapping::start()
{
  thread_ = std::thread(&LocalMapping::run, this);
}

void LocalMapping::stop()
{
  {
    std::lock_guard<std::mutex> lock(mutex_);
    stop_requested_ = true;
  }
  queue_cv_.notify_all();
  if(thread_.joinable())
  {
    thread_.join();
  }
}

void LocalMapping::insertKeyframe(KeyframeJob job)
{
  // Never dropped: every keyframe is a link of the VIO chain.
  {
    std::lock_guard<std::mutex> lock(mutex_);
    queue_.push_back(std::move(job));
  }
  queue_cv_.notify_one();
}

Eigen::Isometry3d LocalMapping::mapFromVio() const
{
  std::lock_guard<std::mutex> lock(mutex_);
  return map_from_vio_;
}

size_t LocalMapping::pendingKeyframes() const
{
  std::lock_guard<std::mutex> lock(mutex_);
  return queue_.size();
}

void LocalMapping::run()
{
  while(rclcpp::ok())
  {
    KeyframeJob job;
    {
      std::unique_lock<std::mutex> lock(mutex_);
      queue_cv_.wait(lock, [this]() { return stop_requested_ || !queue_.empty(); });
      if(queue_.empty())
      {
        return;
      }
      job = std::move(queue_.front());
      queue_.pop_front();
    }
    processKeyframe(job);
    on_keyframe_(job, pendingKeyframes() == 0);
  }
}

void LocalMapping::processKeyframe(const KeyframeJob & job)
{
  const auto start = std::chrono::steady_clock::now();
  const auto previous = map_.latestKeyframePose();
  Keyframe keyframe;
  keyframe.id = job.keyframe_id;
  keyframe.stamp_sec = rclcpp::Time(job.frame->header.stamp).seconds();
  keyframe.pose = previous ? previous->second * job.previous_to_current : job.vio_pose;
  std::vector<Features> features;
  std::transform(job.frame->views.begin(), job.frame->views.end(), std::back_inserter(features), [](const StereoView & view) { return view.left; });
  keyframe.features = std::make_shared<const std::vector<Features>>(std::move(features));

  auto landmarks = job.landmarks;
  for(auto & landmark : landmarks)
  {
    landmark.position = keyframe.pose * landmark.position;
  }
  map_.addKeyframe(keyframe);
  map_.mergeMapPoints(landmarks);
  map_.setActiveWindow(job.window_ids);
  pose_graph_.addKeyframe(keyframe.id, keyframe.pose, job.imu_only);
  closeLoop(keyframe);

  const Eigen::Isometry3d map_from_vio = map_.keyframePose(keyframe.id).value_or(keyframe.pose) * job.vio_pose.inverse();
  {
    std::lock_guard<std::mutex> lock(mutex_);
    map_from_vio_ = map_from_vio;
  }
  const double elapsed_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
  RCLCPP_INFO(logger_, "Keyframe added: id=%zu landmarks=%zu total_points=%zu pending=%zu time_ms=%.1f", keyframe.id, landmarks.size(), map_.mapPointCount(),
              pendingKeyframes(), elapsed_ms);
}

void LocalMapping::closeLoop(const Keyframe & keyframe)
{
  const auto loop = loop_detector_.detect(keyframe, map_, rig_, pendingKeyframes() == 0);
  if(loop && pose_graph_.addLoop(loop->matched_id, loop->current_id, loop->relative_pose))
  {
    map_.applyCorrections(pose_graph_.optimize());
  }
}

}  // namespace visual_slam
