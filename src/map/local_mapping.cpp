#include "visual_slam/map/local_mapping.hpp"

#include <algorithm>
#include <utility>

#include "visual_slam/util.hpp"

namespace visual_slam::map
{

LocalMapping::LocalMapping(
  rclcpp::Node & node, const Params & params,
  GlobalMap & map_db,
  visual_slam::tracking::Feature & feature,
  visual_slam::tracking::Initialization & initialization,
  visual_slam::tracking::PoseOptimization & pose_optimization,
  visual_slam::debug::StereoDebugVisualizer & debug_visualizer,
  std::mutex & initialization_mutex,
  std::function<void()> initial_keyframe_processed_cb)
: node_(node),
  logger_(node.get_logger().get_child("local_mapping")),
  clock_(node.get_clock()),
  params_(params),
  map_db_(map_db),
  feature_(feature),
  initialization_(initialization),
  pose_optimization_(pose_optimization),
  debug_visualizer_(debug_visualizer),
  initialization_mutex_(initialization_mutex),
  initial_keyframe_processed_cb_(std::move(initial_keyframe_processed_cb))
{
}

LocalMapping::~LocalMapping()
{
  requestFinish();
}

void LocalMapping::start()
{
  local_mapping_thread_ = std::thread(&LocalMapping::run, this);
}

void LocalMapping::requestFinish()
{
  {
    std::lock_guard<std::mutex> lock(queue_mutex_);
    finish_requested_ = true;
  }
  queue_cv_.notify_all();
  if (local_mapping_thread_.joinable()) {
    local_mapping_thread_.join();
  }
}

void LocalMapping::insertKeyframe(KeyframeJob job)
{
  const bool initial_job = job.initial;
  job.P_left_34 = job.P_left_34.clone();
  job.P_right_34 = job.P_right_34.clone();
  job.left_color_bgr8 = job.left_color_bgr8.clone();
  job.descriptors_left = job.descriptors_left.clone();
  job.descriptors_right = job.descriptors_right.clone();

  size_t dropped_now = 0;
  size_t dropped_total = 0;
  size_t pending_after_push = 0;
  {
    std::lock_guard<std::mutex> lock(queue_mutex_);
    if (!initial_job) {
      const size_t max_pending =
        static_cast<size_t>(std::max(1, params_.max_pending_keyframes));
      size_t pending_keyframes = 0;
      for (const auto & queued_job : keyframe_queue_) {
        if (!queued_job.initial) {
          ++pending_keyframes;
        }
      }

      while (pending_keyframes >= max_pending) {
        const auto old_job_it = std::find_if(
          keyframe_queue_.begin(), keyframe_queue_.end(),
          [](const KeyframeJob & queued_job) {return !queued_job.initial;});
        if (old_job_it == keyframe_queue_.end()) {
          break;
        }
        keyframe_queue_.erase(old_job_it);
        --pending_keyframes;
        ++dropped_now;
        ++dropped_keyframes_;
      }
    }
    keyframe_queue_.push_back(std::move(job));
    dropped_total = dropped_keyframes_;
    pending_after_push = keyframe_queue_.size();
  }

  if (dropped_now > 0) {
    RCLCPP_WARN_THROTTLE(
      logger_, *clock_, 2000,
      "LocalMapping queue overloaded: dropped stale keyframes=%zu "
      "total_dropped=%zu pending=%zu max_pending_keyframes=%d",
      dropped_now, dropped_total, pending_after_push,
      params_.max_pending_keyframes);
  }
  queue_cv_.notify_one();
}

size_t LocalMapping::pendingKeyframes() const
{
  std::lock_guard<std::mutex> lock(queue_mutex_);
  return keyframe_queue_.size();
}

void LocalMapping::run()
{
  RCLCPP_INFO(logger_, "LocalMapping thread started");
  while (rclcpp::ok()) {
    KeyframeJob job;
    {
      std::unique_lock<std::mutex> lock(queue_mutex_);
      queue_cv_.wait(
        lock, [this]() {
          return finish_requested_ || !keyframe_queue_.empty();
        });
      if (finish_requested_ && keyframe_queue_.empty()) {
        break;
      }
      job = std::move(keyframe_queue_.front());
      keyframe_queue_.pop_front();
    }
    processNewKeyframe(job);
  }
  RCLCPP_INFO(logger_, "LocalMapping thread finished");
}

void LocalMapping::processNewKeyframe(const KeyframeJob & job)
{
  if (job.initial) {
    std::vector<MapPoint> stereo_map_points =
      feature_.createStereoMapPoints(
      job.P_left_34, job.P_right_34, job.left_color_bgr8,
      job.keypoints_left, job.descriptors_left, job.keypoints_right,
      job.descriptors_right, params_.stereo_max_vertical_disparity_px,
      params_.stereo_max_descriptor_distance, params_.stereo_cross_check,
      job.keyframe_id, next_map_point_id_);

    bool initialized = false;
    std::string last_stage;
    {
      std::lock_guard<std::mutex> lock(initialization_mutex_);
      initialized = initialization_.tryStereoFirstKeyframe(
        stereo_map_points, job.keypoints_left, job.descriptors_left, map_db_,
        job.keyframe_id, job.stamp_sec, job.pose_world_to_cam.inverse());
      last_stage = initialization_.lastStage();
    }
    if (initial_keyframe_processed_cb_) {
      initial_keyframe_processed_cb_();
    }

    if (initialized) {
      next_map_point_id_ += stereo_map_points.size();
      publishLocalMapDebug(job.header);
      RCLCPP_INFO(
        logger_,
        "LocalMapping initialized first keyframe: id=%zu map_points=%zu",
        job.keyframe_id, map_db_.allMapPoints().size());
    } else {
      RCLCPP_WARN(
        logger_,
        "LocalMapping initialization rejected: %s "
        "(candidate map_points=%zu)",
        last_stage.c_str(), stereo_map_points.size());
    }
    return;
  }

  Submap local_map(params_.submap);
  const auto existing_matches = local_map.matchExistingMapPoints(
    map_db_, job.keypoints_left, job.descriptors_left,
    job.pose_world_to_cam, job.P_left_34,
    cv::Size(job.left_color_bgr8.cols, job.left_color_bgr8.rows),
    job.keyframe_id);

  std::vector<MapPoint> new_map_points =
    feature_.createStereoMapPoints(
    job.P_left_34, job.P_right_34, job.left_color_bgr8,
    job.keypoints_left, job.descriptors_left, job.keypoints_right,
    job.descriptors_right, params_.stereo_max_vertical_disparity_px,
    params_.stereo_max_descriptor_distance, params_.stereo_cross_check,
    job.keyframe_id, next_map_point_id_,
    existing_matches.unmatched_features);
  const size_t reserved_point_count = new_map_points.size();
  new_map_points = visual_slam::util::initialization::filterDepthOutliers(
    new_map_points, params_.stereo_min_depth_m, params_.stereo_max_depth_m,
    params_.stereo_median_span_ratio);
  if (new_map_points.size() != reserved_point_count) {
    RCLCPP_INFO(
      logger_,
      "LocalMapping depth filter: keyframe=%zu stereo_points=%zu accepted=%zu "
      "min_depth=%.2f max_depth=%.2f median_span=%.2f",
      job.keyframe_id, reserved_point_count, new_map_points.size(),
      params_.stereo_min_depth_m, params_.stereo_max_depth_m,
      params_.stereo_median_span_ratio);
  }
  Submap::transformLocalMapPointsToWorld(new_map_points, job.pose_world_to_cam);

  const auto insert_result = local_map.insertKeyframe(
    map_db_,
    Keyframe(
      job.keyframe_id, job.stamp_sec, job.pose_world_to_cam.inverse(),
      job.keypoints_left, job.descriptors_left),
    existing_matches, new_map_points, job.keyframe_id,
    params_.merge_distance_m, params_.merge_max_descriptor_distance);
  if (!insert_result.accepted) {
    RCLCPP_WARN(
      logger_,
      "LocalMapping rejected keyframe: id=%zu no existing observations or "
      "new stereo points",
      job.keyframe_id);
    return;
  }

  next_map_point_id_ += reserved_point_count;
  bool ba_succeeded = false;
  if (params_.ba_enabled) {
    ba_succeeded = pose_optimization_.runLocalPoseOnlyBundleAdjustment(map_db_);
  }
  publishLocalMapDebug(job.header);
  RCLCPP_INFO(
    logger_,
    "LocalMapping accepted keyframe: id=%zu existing_observations=%zu "
    "new_points=%zu culled=%zu fused=%zu local_ba=%s total_points=%zu",
    job.keyframe_id, insert_result.existing_observations,
    insert_result.new_points, insert_result.culled_points,
    insert_result.fused_points,
    params_.ba_enabled ? (ba_succeeded ? "ok" : "skipped_or_failed") : "disabled",
    insert_result.total_points);
}

void LocalMapping::publishLocalMapDebug(const std_msgs::msg::Header & header)
{
  Submap local_map(params_.submap);
  if (debug_visualizer_.mapPointsEnabled()) {
    debug_visualizer_.publishMapPoints(
      "map", header,
      local_map.activeMapPoints(map_db_));
  }
  if (debug_visualizer_.globalMapPointsEnabled()) {
    debug_visualizer_.publishGlobalMapPoints(
      "map", header, local_map.globalMapPoints(map_db_));
  }
  if (debug_visualizer_.keyframePosesEnabled()) {
    debug_visualizer_.publishKeyframePoses(
      "map", header,
      local_map.localKeyframes(map_db_));
  }
}

}  // namespace visual_slam::map
