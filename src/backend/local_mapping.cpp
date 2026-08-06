#include "visual_slam/backend/local_mapping.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <unordered_map>
#include <unordered_set>
#include <utility>

#include "visual_slam/core/feature_utils.hpp"

namespace visual_slam::map
{

LocalMapping::LocalMapping(
  rclcpp::Node & node, const Params & params,
  MapStore & map_db,
  visual_slam::tracking::IStereoTriangulator & triangulator,
  visual_slam::tracking::DenseStereoMapper & dense_mapper,
  visual_slam::tracking::Initialization & initialization,
  visual_slam::debug::StereoDebugVisualizer & debug_visualizer,
  std::mutex & initialization_mutex,
  std::function<void()> initial_keyframe_processed_cb)
: node_(node),
  logger_(node.get_logger().get_child("local_mapping")),
  clock_(node.get_clock()),
  params_(params),
  map_db_(map_db),
  triangulator_(triangulator),
  dense_mapper_(dense_mapper),
  initialization_(initialization),
  debug_visualizer_(debug_visualizer),
  initialization_mutex_(initialization_mutex),
  initial_keyframe_processed_cb_(std::move(initial_keyframe_processed_cb)),
  submap_(params.submap),
  global_graph_(params.global_graph),
  loop_detector_(params.loop_closure)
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
  job.left_gray_8u = job.left_gray_8u.clone();
  job.right_gray_8u = job.right_gray_8u.clone();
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
      triangulator_.createStereoMapPoints(
      job.P_left_34, job.P_right_34, job.left_color_bgr8,
      job.keypoints_left, job.descriptors_left, job.keypoints_right,
      job.descriptors_right, params_.stereo_max_vertical_disparity_px,
      params_.stereo_max_descriptor_distance, params_.stereo_cross_check,
      job.keyframe_id, next_map_point_id_, {},
      params_.stereo_disparity_sigma_px,
      params_.stereo_max_depth_uncertainty_ratio);

    bool initialized = false;
    std::string last_stage;
    std::vector<MapPoint> accepted_points;
    {
      std::lock_guard<std::mutex> lock(initialization_mutex_);
      initialized = initialization_.tryStereoFirstKeyframe(
        stereo_map_points, job.keypoints_left, job.descriptors_left, map_db_,
        job.keyframe_id, job.stamp_sec, job.pose_world_to_cam.inverse(),
        accepted_points);
      last_stage = initialization_.lastStage();
    }
    if (initial_keyframe_processed_cb_) {
      initial_keyframe_processed_cb_();
    }

    if (initialized) {
      map_db_.setActiveWindow({job.keyframe_id});
      next_map_point_id_ += stereo_map_points.size();
      if (!accepted_points.empty() && util::feature::validProjectionMatrix(job.P_left_34)) {
        const Keyframe keyframe(
          job.keyframe_id, job.stamp_sec, job.pose_world_to_cam.inverse(),
          job.keypoints_left, job.descriptors_left);
        global_graph_.addKeyframe(
          keyframe, accepted_points,
          job.P_left_34.at<double>(0, 0), job.P_left_34.at<double>(1, 1),
          job.P_left_34.at<double>(0, 2), job.P_left_34.at<double>(1, 2),
          /*is_first_keyframe=*/true);
        global_graph_.optimize(map_db_);
      }
      storeDenseKeyframeCloud(job);
      publishDenseGlobalMap(job.header);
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

  // Window before this keyframe; used as hysteresis so near-tied covisibility
  // does not flap the window membership between insertions.
  const auto previous_window_ids = map_db_.activeWindowIds();
  const auto existing_matches = submap_.matchExistingMapPoints(
    map_db_, job.keypoints_left, job.descriptors_left,
    job.pose_world_to_cam, job.P_left_34,
    cv::Size(job.left_color_bgr8.cols, job.left_color_bgr8.rows),
    job.keyframe_id);

  std::vector<MapPoint> new_map_points =
    triangulator_.createStereoMapPoints(
    job.P_left_34, job.P_right_34, job.left_color_bgr8,
    job.keypoints_left, job.descriptors_left, job.keypoints_right,
    job.descriptors_right, params_.stereo_max_vertical_disparity_px,
    params_.stereo_max_descriptor_distance, params_.stereo_cross_check,
    job.keyframe_id, next_map_point_id_,
    existing_matches.unmatched_features,
    params_.stereo_disparity_sigma_px,
    params_.stereo_max_depth_uncertainty_ratio);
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

  const Keyframe keyframe(
    job.keyframe_id, job.stamp_sec, job.pose_world_to_cam.inverse(),
    job.keypoints_left, job.descriptors_left);
  const auto insert_result = submap_.insertKeyframe(
    map_db_, keyframe,
    existing_matches, new_map_points, job.keyframe_id,
    params_.merge_distance_m, params_.merge_max_descriptor_distance,
    previous_window_ids);
  if (!insert_result.accepted) {
    RCLCPP_WARN(
      logger_,
      "LocalMapping rejected keyframe: id=%zu no existing observations or "
      "new stereo points",
      job.keyframe_id);
    return;
  }

  next_map_point_id_ += reserved_point_count;

  // Camera intrinsics of this keyframe's rectified projection; used by local
  // BA and the global graph below.
  const bool projection_valid =
    util::feature::validProjectionMatrix(job.P_left_34);
  double fx = 0.0;
  double fy = 0.0;
  double cx = 0.0;
  double cy = 0.0;
  if (projection_valid) {
    fx = job.P_left_34.at<double>(0, 0);
    fy = job.P_left_34.at<double>(1, 1);
    cx = job.P_left_34.at<double>(0, 2);
    cy = job.P_left_34.at<double>(1, 2);
  }

  bool ba_succeeded = false;
  if (params_.ba_enabled && projection_valid) {
    ba_succeeded = submap_.runLocalBundleAdjustment(
      map_db_, fx, fy, cx, cy, previous_window_ids);
  }

  // Recompute the window once with the new keyframe (and post-BA
  // observations) and cache it in the map DB; tracking and matching read the
  // cache instead of re-running the covisibility scan per frame.
  const auto updated_window =
    submap_.localKeyframes(map_db_, previous_window_ids);
  std::vector<size_t> updated_window_ids;
  updated_window_ids.reserve(updated_window.size());
  for (const auto & window_keyframe : updated_window) {
    updated_window_ids.push_back(window_keyframe.id);
  }
  map_db_.setActiveWindow(updated_window_ids);

  // Feed the post-local-BA pose (the best estimate available) into the
  // incremental global graph, together with every map point this keyframe
  // observed (re-observed existing points + newly triangulated ones).
  std::vector<MapPoint> observed_points;
  observed_points.reserve(
    existing_matches.updated_points.size() + new_map_points.size());
  observed_points.insert(
    observed_points.end(), existing_matches.updated_points.begin(),
    existing_matches.updated_points.end());
  observed_points.insert(
    observed_points.end(), new_map_points.begin(), new_map_points.end());
  if (!observed_points.empty() && projection_valid) {
    const auto latest_keyframe_after_ba = map_db_.latestKeyframe();
    global_graph_.addKeyframe(
      latest_keyframe_after_ba.value_or(keyframe), observed_points,
      fx, fy, cx, cy,
      /*is_first_keyframe=*/false);

    auto loop = loop_detector_.detect(
      latest_keyframe_after_ba.value_or(keyframe), map_db_, fx, fy, cx, cy);
    if (!loop.has_value()) {
      // The radius search ranks candidates by the drifted pose estimate;
      // appearance voting finds the truly co-visible keyframes instead.
      loop = loop_detector_.detectByAppearance(
        latest_keyframe_after_ba.value_or(keyframe), map_db_, fx, fy, cx, cy);
    }
    if (loop.has_value()) {
      const bool loop_added = global_graph_.addLoopFactor(
        loop->matched_keyframe_id, loop->current_keyframe_id,
        loop->relative_pose_optical);
      if (loop_added) {
        RCLCPP_INFO(
          logger_,
          "Loop closing: keyframe %zu matched %zu (inliers=%d, drift=%.2fm); "
          "running forced global optimization",
          loop->current_keyframe_id, loop->matched_keyframe_id,
          loop->inliers, loop->correction_m);
      }
    }
    global_graph_.optimize(map_db_);

    // A loop correction moves the map; keyframe jobs still waiting in the
    // queue carry pre-correction tracking poses and would re-insert the
    // local submap at the old location. Migrate them into the corrected
    // frame with the newest keyframe's world delta.
    const auto loop_delta = global_graph_.consumeLastLoopCorrection();
    if (loop_delta.has_value()) {
      const Eigen::Isometry3d delta_inverse = loop_delta->inverse();
      size_t migrated_jobs = 0;
      {
        std::lock_guard<std::mutex> lock(queue_mutex_);
        for (auto & queued_job : keyframe_queue_) {
          queued_job.pose_world_to_cam =
            queued_job.pose_world_to_cam * delta_inverse;
          ++migrated_jobs;
        }
      }
      if (migrated_jobs > 0) {
        RCLCPP_INFO(
          logger_,
          "Loop correction: migrated %zu queued keyframe jobs into the "
          "corrected frame",
          migrated_jobs);
      }
    }
  }

  storeDenseKeyframeCloud(job);
  publishDenseGlobalMap(job.header);
  publishLocalMapDebug(job.header);
  const char * ba_status = "disabled";
  if (params_.ba_enabled && ba_succeeded) {
    ba_status = "ok";
  } else if (params_.ba_enabled) {
    ba_status = "skipped_or_failed";
  }
  RCLCPP_INFO(
    logger_,
    "LocalMapping accepted keyframe: id=%zu existing_observations=%zu "
    "new_points=%zu culled=%zu (unaligned=%zu) fused=%zu local_ba=%s "
    "total_points=%zu",
    job.keyframe_id, insert_result.existing_observations,
    insert_result.new_points, insert_result.culled_points,
    insert_result.unaligned_culled_points,
    insert_result.fused_points,
    ba_status,
    insert_result.total_points);
}

namespace
{

int64_t denseVoxelKey(float x, float y, float z, float voxel_size_m)
{
  const auto index = [voxel_size_m](float value) {
      return static_cast<int64_t>(std::floor(value / voxel_size_m));
    };
  // 21 bits per axis (signed) packed into one key; covers ~±100km at 0.1m.
  constexpr int64_t kAxisBits = 21;
  constexpr int64_t kAxisMask = (1LL << kAxisBits) - 1;
  return ((index(x) & kAxisMask) << (2 * kAxisBits)) |
         ((index(y) & kAxisMask) << kAxisBits) |
         (index(z) & kAxisMask);
}

}  // namespace

void LocalMapping::storeDenseKeyframeCloud(const KeyframeJob & job)
{
  if (!params_.dense_map_enabled || !debug_visualizer_.denseMapEnabled()) {
    return;
  }

  const auto dense_points = dense_mapper_.createDenseStereoMapPoints(
    job.P_left_34, job.P_right_34, job.left_gray_8u, job.right_gray_8u,
    params_.dense_map_min_depth_m, params_.dense_map_max_depth_m,
    job.keyframe_id, 0, job.left_color_bgr8);
  if (dense_points.empty()) {
    return;
  }

  // Voxel-downsample in the keyframe-local frame: unlike stride sampling this
  // keeps the point budget spatially uniform, so surfaces stay filled instead
  // of thinning wherever SGBM produced many redundant pixels per voxel.
  const float voxel_size_m =
    static_cast<float>(std::max(0.01, params_.dense_map_voxel_size_m));
  const size_t max_points = static_cast<size_t>(
    std::max(1, params_.dense_map_max_points_per_keyframe));
  std::unordered_set<int64_t> occupied_voxels;
  occupied_voxels.reserve(std::min(dense_points.size(), max_points));
  std::vector<DenseVizPoint> compact_points;
  compact_points.reserve(std::min(dense_points.size(), max_points));
  for (const auto & point : dense_points) {
    const Eigen::Vector3f position = point.position.cast<float>();
    if (!occupied_voxels.insert(
        denseVoxelKey(position.x(), position.y(), position.z(), voxel_size_m))
      .second)
    {
      continue;
    }
    DenseVizPoint compact;
    compact.position = position;
    compact.r = point.r;
    compact.g = point.g;
    compact.b = point.b;
    compact_points.push_back(compact);
    if (compact_points.size() >= max_points) {
      break;
    }
  }

  dense_keyframe_clouds_.emplace_back(job.keyframe_id, std::move(compact_points));
  ++keyframes_since_dense_publish_;
}

void LocalMapping::publishDenseGlobalMap(const std_msgs::msg::Header & header)
{
  if (!params_.dense_map_enabled || !debug_visualizer_.denseMapEnabled() ||
    dense_keyframe_clouds_.empty())
  {
    return;
  }
  if (keyframes_since_dense_publish_ <
    static_cast<size_t>(std::max(1, params_.dense_map_publish_every_n_keyframes)))
  {
    return;
  }
  keyframes_since_dense_publish_ = 0;

  // Re-transform every stored keyframe-local cloud with the CURRENT optimized
  // pose so the dense map follows local BA / iSAM2 corrections instead of
  // freezing at the pose the keyframe had when it was created.
  std::unordered_map<size_t, Eigen::Isometry3d> pose_by_id;
  for (const auto & keyframe : map_db_.allKeyframes()) {
    pose_by_id.emplace(keyframe.id, keyframe.pose);
  }

  size_t total_points = 0;
  for (const auto & [keyframe_id, points] : dense_keyframe_clouds_) {
    if (pose_by_id.find(keyframe_id) != pose_by_id.end()) {
      total_points += points.size();
    }
  }

  // World-frame voxel dedup across keyframes: overlapping views re-image the
  // same surfaces, so without this the message grows with keyframe overlap
  // instead of with newly covered area. Newest keyframes win the voxel.
  const float voxel_size_m =
    static_cast<float>(std::max(0.01, params_.dense_map_voxel_size_m));
  std::unordered_set<int64_t> occupied_voxels;
  occupied_voxels.reserve(total_points);
  std::vector<DenseVizPoint> world_points;
  world_points.reserve(total_points);
  for (auto it = dense_keyframe_clouds_.rbegin();
    it != dense_keyframe_clouds_.rend(); ++it)
  {
    const auto pose_it = pose_by_id.find(it->first);
    if (pose_it == pose_by_id.end()) {
      continue;
    }
    const Eigen::Isometry3f pose_camera_to_world = pose_it->second.cast<float>();
    for (const auto & point : it->second) {
      DenseVizPoint world_point = point;
      world_point.position = pose_camera_to_world * point.position;
      if (!occupied_voxels.insert(
          denseVoxelKey(
            world_point.position.x(), world_point.position.y(),
            world_point.position.z(), voxel_size_m))
        .second)
      {
        continue;
      }
      world_points.push_back(world_point);
    }
  }

  debug_visualizer_.publishDenseMapPoints("map", header, world_points);
  RCLCPP_DEBUG(
    logger_, "Dense global map published: keyframes=%zu points=%zu (of %zu stored)",
    dense_keyframe_clouds_.size(), world_points.size(), total_points);
}

void LocalMapping::publishLocalMapDebug(const std_msgs::msg::Header & header)
{
  const auto window_keyframes = map_db_.activeWindowKeyframes();
  std::unordered_set<size_t> window_ids;
  window_ids.reserve(window_keyframes.size());
  for (const auto & keyframe : window_keyframes) {
    window_ids.insert(keyframe.id);
  }

  if (debug_visualizer_.mapPointsEnabled() ||
    debug_visualizer_.globalMapPointsEnabled())
  {
    const auto all_points = map_db_.allMapPoints();
    std::vector<MapPoint> active_points;
    std::vector<MapPoint> global_points;
    const int min_confirmed_observations =
      std::max(2, params_.submap.min_observations);
    for (const auto & point : all_points) {
      const bool observed_in_window = std::any_of(
        point.observations.begin(), point.observations.end(),
        [&](const Observation & observation) {
          return window_ids.count(observation.keyframe_id) > 0;
        });
      if (observed_in_window) {
        active_points.push_back(point);
      } else if (point.observation_count >= min_confirmed_observations) {
        // Persistent global cloud shows only confirmed multi-view structure
        // so single-view stereo points (noisy, unrefined) don't blur it.
        global_points.push_back(point);
      }
    }
    if (debug_visualizer_.mapPointsEnabled()) {
      debug_visualizer_.publishMapPoints("map", header, active_points);
    }
    if (debug_visualizer_.globalMapPointsEnabled()) {
      debug_visualizer_.publishGlobalMapPoints("map", header, global_points);
    }
  }
  if (debug_visualizer_.keyframePosesEnabled()) {
    debug_visualizer_.publishKeyframePoses("map", header, window_keyframes);
  }
  if (debug_visualizer_.keyframePathEnabled()) {
    debug_visualizer_.publishKeyframePath("map", header, map_db_.allKeyframes());
  }
  if (debug_visualizer_.graphMarkersEnabled()) {
    const auto graph_node_ids = global_graph_.keyframeNodeIds();
    const std::unordered_set<size_t> graph_node_id_set(
      graph_node_ids.begin(), graph_node_ids.end());
    std::vector<Keyframe> graph_keyframes;
    graph_keyframes.reserve(graph_node_ids.size());
    for (const auto & keyframe : map_db_.allKeyframes()) {
      if (graph_node_id_set.find(keyframe.id) != graph_node_id_set.end()) {
        graph_keyframes.push_back(keyframe);
      }
    }
    debug_visualizer_.publishGraphMarkers(
      "map", header, graph_keyframes, global_graph_.poseEdges(),
      global_graph_.loopEdges());
  }
  if (debug_visualizer_.covisibilityMarkersEnabled()) {
    // Covisibility is a map-level relation, so it is queried from the refiner
    // rather than the pose graph — its edges exist for keyframes the global
    // graph has not batched yet, and they survive keyframes it never took.
    // Nodes come from the map for the same reason.
    debug_visualizer_.publishCovisibilityMarkers(
      "map", header, map_db_.allKeyframes(),
      submap_.covisibilityEdges(map_db_));
  }
}

}  // namespace visual_slam::map
