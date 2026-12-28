#include "visual_slam/backend/local_mapping.hpp"

#include <algorithm>
#include <cmath>
#include <utility>

#include <rclcpp/logging.hpp>
#include <rclcpp/time.hpp>
#include <rclcpp/utilities.hpp>

namespace visual_slam
{

namespace
{

/** Drops points whose depth lies outside median / span .. median * span. */
void filterByMedianDepth(std::vector<StereoPoint> & points, double span)
{
  if(points.empty() || span <= 1.0)
  {
    return;
  }
  std::vector<double> depths;
  for(const auto & point : points)
  {
    depths.push_back(point.position.x());
  }
  const auto median = depths.begin() + static_cast<long>(depths.size() / 2);
  std::nth_element(depths.begin(), median, depths.end());
  const double low = *median / span;
  const double high = *median * span;
  points.erase(std::remove_if(points.begin(), points.end(), [&](const StereoPoint & point) { return point.position.x() < low || point.position.x() > high; }),
               points.end());
}

Keyframe makeKeyframe(const KeyframeJob & job)
{
  return {job.keyframe_id, rclcpp::Time(job.frame->header.stamp).seconds(), job.world_to_cam.inverse(), std::make_shared<Features>(job.frame->left)};
}

}  // namespace

LocalMapping::LocalMapping(const Params & params, const StereoCamera & camera, MapStore & map, const Submap & submap, const LocalBundleAdjustment & local_ba,
                           IPoseGraph & pose_graph, ILoopDetector & loop_detector, KeyframeCallback on_keyframe, rclcpp::Logger logger)
: params_(params),
  camera_(camera),
  map_(map),
  submap_(submap),
  local_ba_(local_ba),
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
    std::lock_guard<std::mutex> lock(queue_mutex_);
    stop_requested_ = true;
  }
  queue_cv_.notify_all();
  if(thread_.joinable())
  {
    thread_.join();
  }
}

bool LocalMapping::initialized() const
{
  return initialized_;
}

bool LocalMapping::readyForInitialKeyframe() const
{
  // initialized_ is set before the job count drops, so reading in this order cannot miss a success.
  return jobs_in_flight_ == 0 && !initialized_;
}

void LocalMapping::insertKeyframe(KeyframeJob job)
{
  {
    std::lock_guard<std::mutex> lock(queue_mutex_);
    while(queue_.size() >= static_cast<size_t>(std::max(1, params_.max_pending_keyframes)))
    {
      queue_.pop_front();
      --jobs_in_flight_;
      RCLCPP_WARN(logger_, "Mapping queue overloaded: dropped the oldest keyframe (total=%zu)", ++dropped_keyframes_);
    }
    queue_.push_back(std::move(job));
    ++jobs_in_flight_;
  }
  queue_cv_.notify_one();
}

void LocalMapping::run()
{
  while(rclcpp::ok())
  {
    KeyframeJob job;
    {
      std::unique_lock<std::mutex> lock(queue_mutex_);
      queue_cv_.wait(lock, [this]() { return stop_requested_ || !queue_.empty(); });
      if(queue_.empty())
      {
        return;
      }
      job = std::move(queue_.front());
      queue_.pop_front();
    }
    const bool accepted = initialized_ ? processKeyframe(job) : initializeMap(job);
    if(accepted)
    {
      on_keyframe_(job);
    }
    --jobs_in_flight_;
  }
}

bool LocalMapping::initializeMap(const KeyframeJob & job)
{
  const auto points = createMapPoints(job, {});
  if(points.size() < params_.min_initial_map_points)
  {
    RCLCPP_WARN(logger_, "Map initialization rejected: only %zu stereo points", points.size());
    return false;
  }
  const Keyframe keyframe = makeKeyframe(job);
  map_.addKeyframe(keyframe);
  map_.addMapPoints(points);
  map_.setActiveWindow({keyframe.id});
  pose_graph_.addKeyframe(keyframe.id, keyframe.pose);
  initialized_ = true;
  RCLCPP_INFO(logger_, "Map initialized: keyframe=%zu map_points=%zu", keyframe.id, points.size());
  return true;
}

bool LocalMapping::processKeyframe(const KeyframeJob & job)
{
  const StereoFrame & frame = *job.frame;
  const auto matches = submap_.matchExistingMapPoints(map_, frame.left, job.world_to_cam, camera_.left, frame.left_gray.size(), job.keyframe_id);
  const auto new_points = createMapPoints(job, matches.unmatched_features);
  if(matches.updated_points.empty() && new_points.empty())
  {
    RCLCPP_WARN(logger_, "Keyframe %zu rejected: no matched or new map points", job.keyframe_id);
    return false;
  }

  Keyframe keyframe = makeKeyframe(job);
  const auto stats = submap_.insertKeyframe(map_, keyframe, matches, new_points);
  const bool ba_ok = local_ba_.run(map_, submap_.selectWindow(map_), camera_.left);
  map_.setActiveWindow(submap_.selectWindow(map_));

  keyframe.pose = map_.keyframePose(keyframe.id).value_or(keyframe.pose);
  pose_graph_.addKeyframe(keyframe.id, keyframe.pose);
  closeLoop(std::move(keyframe));

  RCLCPP_INFO(logger_, "LocalMapping accepted keyframe: id=%zu matched=%zu new_points=%zu culled=%zu fused=%zu local_ba=%d total_points=%zu", job.keyframe_id,
              matches.updated_points.size(), new_points.size(), stats.culled, stats.fused, ba_ok, map_.mapPointCount());
  return true;
}

void LocalMapping::closeLoop(Keyframe keyframe)
{
  const auto loop = loop_detector_.detect(keyframe, map_, camera_.left);
  if(!loop || !pose_graph_.addLoop(loop->matched_id, loop->current_id, loop->relative_pose))
  {
    return;
  }
  const auto world_deltas = pose_graph_.optimize();
  map_.applyCorrections(world_deltas);

  // Queued jobs still carry pre-correction poses; move them along with the newest keyframe.
  const auto delta = world_deltas.find(keyframe.id);
  if(delta != world_deltas.end())
  {
    const Eigen::Isometry3d delta_inverse = delta->second.inverse();
    std::lock_guard<std::mutex> lock(queue_mutex_);
    for(auto & job : queue_)
    {
      job.world_to_cam = job.world_to_cam * delta_inverse;
    }
  }
}

std::vector<MapPoint> LocalMapping::createMapPoints(const KeyframeJob & job, const std::vector<bool> & eligible)
{
  // sigma_z / z = z * sigma_disparity / (fx * baseline), with sigma_disparity = 1 px.
  const double uncertainty_depth_m = params_.max_depth_uncertainty_ratio > 0.0 ? params_.max_depth_uncertainty_ratio * std::abs(camera_.tx_delta) : HUGE_VAL;
  const double max_depth_m = std::min(params_.max_depth_m, uncertainty_depth_m);
  std::vector<StereoPoint> accepted;
  for(const auto & point : job.frame->stereo_points)
  {
    const double depth_m = point.position.x();
    if((eligible.empty() || eligible[point.left_index]) && depth_m >= params_.min_depth_m && depth_m <= max_depth_m)
    {
      accepted.push_back(point);
    }
  }
  filterByMedianDepth(accepted, params_.median_span_ratio);

  const Eigen::Isometry3d cam_to_world = job.world_to_cam.inverse();
  const cv::Mat & image = job.frame->left_bgr;
  std::vector<MapPoint> points;
  for(const auto & source : accepted)
  {
    MapPoint point;
    point.id = next_map_point_id_++;
    point.source_keyframe_id = job.keyframe_id;
    point.position = cam_to_world * source.position;
    point.observations.push_back({job.keyframe_id, source.left_index, source.left_pixel});
    point.descriptor = source.descriptor;
    const cv::Vec3b color =
        image.at<cv::Vec3b>(std::clamp(cvRound(source.left_pixel.y), 0, image.rows - 1), std::clamp(cvRound(source.left_pixel.x), 0, image.cols - 1));
    point.b = color[0];
    point.g = color[1];
    point.r = color[2];
    points.push_back(point);
  }
  return points;
}

}  // namespace visual_slam
