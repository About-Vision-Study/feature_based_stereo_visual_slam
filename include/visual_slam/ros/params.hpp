#pragma once

/**
 * All ROS parameter loading in one place.
 *
 * The yaml exposes, per pipeline stage, the parameters that actually decide
 * performance (gates, sigmas, thresholds) plus the per-dataset knobs (topics,
 * calibration, camera rate). Solver internals that are never tuned per run
 * (iteration counts, LM lambda, anchor sigmas, fixed matcher constants) live
 * as documented C++ defaults in the owning module's Params struct.
 */

#include <string>
#include <vector>

#include <rclcpp/rclcpp.hpp>

#include "visual_slam/backend/global_graph.hpp"
#include "visual_slam/backend/local_mapping.hpp"
#include "visual_slam/backend/loop_detector.hpp"
#include "visual_slam/backend/submap.hpp"
#include "visual_slam/core/keyframe.hpp"
#include "visual_slam/frontend/initialization.hpp"
#include "visual_slam/frontend/orb_extractor.hpp"
#include "visual_slam/frontend/pose_optimization.hpp"
#include "visual_slam/frontend/stereo_rectifier.hpp"
#include "visual_slam/frontend/tracking_frontend.hpp"

namespace visual_slam::params
{

/**
 * Declares (once) and reads one ROS parameter. Loaders share raw parameter
 * domains (e.g. tracking.stereo.*, loop_closure.*), so every read goes
 * through this guard to stay order-independent instead of assuming a single
 * declaration point.
 */
template<typename T>
T declareAndGet(rclcpp::Node & node, const std::string & name, const T & default_value)
{
  if (!node.has_parameter(name)) {
    node.declare_parameter<T>(name, default_value);
  }
  T value = default_value;
  node.get_parameter(name, value);
  return value;
}

/** Node-level I/O: input topics are parameters, output topics are fixed. */
struct NodeParams
{
  bool debug_mode{true};

  std::string input_left_cam_topic{"/kitti/camera/color/left/image_raw"};
  std::string input_right_cam_topic{"/kitti/camera/color/right/image_raw"};
  /** NavSatFix topic used as evaluation ground truth; empty string disables. */
  std::string input_gps_fix_topic{"/kitti/oxts/gps/fix"};
  /** Absolute-orientation IMU: aligns the ground-truth heading and supplies
   *  the rotation prior for tracking; empty string disables both. */
  std::string input_imu_topic{"/kitti/oxts/imu"};
  int stereo_sync_queue_size{30};
  double ground_truth_min_heading_distance_m{1.5};

  std::string output_odometry_topic{"/visual_slam/tracking/odom"};
  /** Online estimated trajectory (follows loop corrections from the moment
   *  they happen, but past poses are not rewritten). */
  std::string output_path_topic{"/visual_slam/tracking/path"};
  /** GPS ground-truth trajectory in the map frame. */
  std::string output_ground_truth_path_topic{"/visual_slam/ground_truth/path"};

  // Debug outputs below are blanked (disabled) when debug_mode is false.
  /** Optimized keyframe trajectory (rewritten by loop closure / iSAM2). */
  std::string output_keyframe_path_topic{"/visual_slam/global_graph/keyframe_path"};
  std::string output_map_points_topic{"/visual_slam/submap/map_points"};
  std::string output_global_map_points_topic{"/visual_slam/global_map/map_points"};
  std::string output_keyframe_poses_topic{"/visual_slam/submap/keyframe_poses"};
  std::string output_graph_markers_topic{"/visual_slam/global_graph/markers"};
  /** Covisibility graph on its own topic so it can be toggled independently
   *  of the pose graph (edge weight = shared map points). */
  std::string output_covisibility_markers_topic{"/visual_slam/global_graph/covisibility"};
  std::string output_dense_map_points_topic{"/visual_slam/global_map/dense_points"};
  std::string output_orb_debug_image_topic{"/visual_slam/tracking/orb_overlay"};
  std::string output_projection_debug_image_topic{"/visual_slam/tracking/projection_overlay"};
};

inline NodeParams loadNodeParams(rclcpp::Node & node)
{
  NodeParams p;
  p.debug_mode = declareAndGet<bool>(node, "debug_mode", p.debug_mode);
  p.input_left_cam_topic = declareAndGet<std::string>(
    node, "input.left_cam_topic", p.input_left_cam_topic);
  p.input_right_cam_topic = declareAndGet<std::string>(
    node, "input.right_cam_topic", p.input_right_cam_topic);
  p.input_gps_fix_topic = declareAndGet<std::string>(
    node, "input.gps_fix_topic", p.input_gps_fix_topic);
  p.input_imu_topic = declareAndGet<std::string>(
    node, "input.imu_topic", p.input_imu_topic);

  if (!p.debug_mode) {
    p.output_keyframe_path_topic.clear();
    p.output_map_points_topic.clear();
    p.output_global_map_points_topic.clear();
    p.output_keyframe_poses_topic.clear();
    p.output_graph_markers_topic.clear();
    p.output_covisibility_markers_topic.clear();
    p.output_dense_map_points_topic.clear();
    p.output_orb_debug_image_topic.clear();
    p.output_projection_debug_image_topic.clear();
  }
  return p;
}

/**
 * Raw tracking.stereo.* domain, shared by tracking, initialization, and
 * local mapping (both threads must triangulate with the same gates).
 */
struct StereoParams
{
  double max_vertical_disparity_px{3.0};
  int max_descriptor_distance{100};
  bool cross_check{false};
  /** Reject stereo points whose relative depth stddev sigma_z/z exceeds this
   *  (0 disables). Cuts far "fuzz" where 1px disparity noise dominates. */
  double max_depth_uncertainty_ratio{0.10};
  double init_min_depth_m{0.3};
  double init_max_depth_m{60.0};
  /** After depth clip: keep z in [median/ratio, median*ratio] (0 = off). */
  double init_median_span_ratio{6.0};
};

inline StereoParams loadStereoParams(rclcpp::Node & node)
{
  StereoParams p;
  p.max_vertical_disparity_px = declareAndGet<double>(
    node, "tracking.stereo.max_vertical_disparity_px", p.max_vertical_disparity_px);
  p.max_descriptor_distance = declareAndGet<int>(
    node, "tracking.stereo.max_descriptor_distance", p.max_descriptor_distance);
  p.cross_check = declareAndGet<bool>(
    node, "tracking.stereo.cross_check", p.cross_check);
  p.max_depth_uncertainty_ratio = declareAndGet<double>(
    node, "tracking.stereo.max_depth_uncertainty_ratio",
    p.max_depth_uncertainty_ratio);
  p.init_min_depth_m = declareAndGet<double>(
    node, "tracking.stereo.init.min_depth_m", p.init_min_depth_m);
  p.init_max_depth_m = declareAndGet<double>(
    node, "tracking.stereo.init.max_depth_m", p.init_max_depth_m);
  p.init_median_span_ratio = declareAndGet<double>(
    node, "tracking.stereo.init.median_span_ratio", p.init_median_span_ratio);

  if (p.init_min_depth_m < 1e-6) {
    p.init_min_depth_m = 0.3;
  }
  if (p.init_max_depth_m <= p.init_min_depth_m) {
    p.init_max_depth_m = p.init_min_depth_m + 1.0;
  }
  return p;
}

inline tracking::Initialization::Params loadInitializationParams(rclcpp::Node & node)
{
  const StereoParams stereo = loadStereoParams(node);
  tracking::Initialization::Params p;
  p.min_depth_m = stereo.init_min_depth_m;
  p.max_depth_m = stereo.init_max_depth_m;
  p.median_span_ratio = stereo.init_median_span_ratio;
  return p;
}

inline tracking::OrbExtractor::Params loadOrbParams(rclcpp::Node & node)
{
  tracking::OrbExtractor::Params p;
  p.n_features = declareAndGet<int>(node, "tracking.orb.n_features", p.n_features);
  p.scale_factor = declareAndGet<double>(
    node, "tracking.orb.scale_factor", p.scale_factor);
  p.n_levels = declareAndGet<int>(node, "tracking.orb.n_levels", p.n_levels);
  p.fast_threshold = declareAndGet<int>(
    node, "tracking.orb.fast_threshold", p.fast_threshold);
  return p;
}

inline tracking::PoseOptimization::Params loadPoseOptimizationParams(
  rclcpp::Node & node)
{
  tracking::PoseOptimization::Params p;
  p.min_feature_count = declareAndGet<int>(
    node, "tracking.min_feature_count", p.min_feature_count);
  p.stereo_vo_min_correspondences = declareAndGet<int>(
    node, "tracking.stereo_vo.min_correspondences",
    p.stereo_vo_min_correspondences);

  auto & c = p.coarse_tracking;
  c.enabled = declareAndGet<bool>(node, "tracking.coarse_tracking.enabled", c.enabled);
  c.spatial_gate_m = declareAndGet<double>(
    node, "tracking.coarse_tracking.spatial_gate_m", c.spatial_gate_m);
  c.max_descriptor_distance = declareAndGet<int>(
    node, "tracking.coarse_tracking.max_descriptor_distance",
    c.max_descriptor_distance);
  c.descriptor_ratio = declareAndGet<double>(
    node, "tracking.coarse_tracking.descriptor_ratio", c.descriptor_ratio);
  c.minimum_correspondences = declareAndGet<int>(
    node, "tracking.coarse_tracking.minimum_correspondences",
    c.minimum_correspondences);
  c.minimum_inliers = declareAndGet<int>(
    node, "tracking.coarse_tracking.minimum_inliers", c.minimum_inliers);
  c.minimum_inlier_ratio = declareAndGet<double>(
    node, "tracking.coarse_tracking.minimum_inlier_ratio",
    c.minimum_inlier_ratio);
  c.inlier_residual_m = declareAndGet<double>(
    node, "tracking.coarse_tracking.inlier_residual_m", c.inlier_residual_m);
  c.maximum_mean_residual_m = declareAndGet<double>(
    node, "tracking.coarse_tracking.maximum_mean_residual_m",
    c.maximum_mean_residual_m);
  c.maximum_translation_increment_m = declareAndGet<double>(
    node, "tracking.coarse_tracking.maximum_translation_increment_m",
    c.maximum_translation_increment_m);
  c.maximum_rotation_increment_deg = declareAndGet<double>(
    node, "tracking.coarse_tracking.maximum_rotation_increment_deg",
    c.maximum_rotation_increment_deg);
  c.depth_uncertainty_ref_m = declareAndGet<double>(
    node, "tracking.coarse_tracking.depth_uncertainty_ref_m",
    c.depth_uncertainty_ref_m);
  return p;
}

inline map::Keyframe::SuccessorParams loadKeyframeParams(rclcpp::Node & node)
{
  map::Keyframe::SuccessorParams p;
  p.min_tracked_correspondences = declareAndGet<int>(
    node, "keyframe.min_tracked_correspondences", p.min_tracked_correspondences);
  p.min_visible_map_points = declareAndGet<int>(
    node, "keyframe.min_visible_map_points", p.min_visible_map_points);
  p.min_feature_overlap_ratio = declareAndGet<double>(
    node, "keyframe.min_feature_overlap_ratio", p.min_feature_overlap_ratio);
  p.view_change_deg = declareAndGet<double>(
    node, "keyframe.view_change_deg", p.view_change_deg);
  p.cooldown_frames = declareAndGet<int>(
    node, "keyframe.cooldown_frames", p.cooldown_frames);
  return p;
}

inline map::LoopDetector::Params loadLoopClosureParams(rclcpp::Node & node)
{
  map::LoopDetector::Params p;
  p.enabled = declareAndGet<bool>(node, "loop_closure.enabled", p.enabled);
  p.min_keyframe_gap = declareAndGet<int>(
    node, "loop_closure.min_keyframe_gap", p.min_keyframe_gap);
  p.search_radius_m = declareAndGet<double>(
    node, "loop_closure.search_radius_m", p.search_radius_m);
  p.max_candidates = declareAndGet<int>(
    node, "loop_closure.max_candidates", p.max_candidates);
  p.max_descriptor_distance = declareAndGet<int>(
    node, "loop_closure.max_descriptor_distance", p.max_descriptor_distance);
  p.descriptor_ratio = declareAndGet<double>(
    node, "loop_closure.descriptor_ratio", p.descriptor_ratio);
  p.min_matches = declareAndGet<int>(
    node, "loop_closure.min_matches", p.min_matches);
  p.pnp_reprojection_error_px = declareAndGet<double>(
    node, "loop_closure.pnp_reprojection_error_px", p.pnp_reprojection_error_px);
  p.pnp_min_inliers = declareAndGet<int>(
    node, "loop_closure.pnp_min_inliers", p.pnp_min_inliers);
  p.pnp_min_inlier_ratio = declareAndGet<double>(
    node, "loop_closure.pnp_min_inlier_ratio", p.pnp_min_inlier_ratio);
  p.max_correction_m = declareAndGet<double>(
    node, "loop_closure.max_correction_m", p.max_correction_m);
  p.max_correction_deg = declareAndGet<double>(
    node, "loop_closure.max_correction_deg", p.max_correction_deg);
  p.cooldown_keyframes = declareAndGet<int>(
    node, "loop_closure.cooldown_keyframes", p.cooldown_keyframes);
  p.relocalization_enabled = declareAndGet<bool>(
    node, "loop_closure.relocalization.enabled", p.relocalization_enabled);
  p.reloc_min_inliers = declareAndGet<int>(
    node, "loop_closure.relocalization.min_inliers", p.reloc_min_inliers);
  p.reloc_max_distance_from_candidate_m = declareAndGet<double>(
    node, "loop_closure.relocalization.max_distance_from_candidate_m",
    p.reloc_max_distance_from_candidate_m);
  return p;
}

inline map::Submap::Params loadSubmapParams(rclcpp::Node & node)
{
  map::Submap::Params p;
  p.window_size = declareAndGet<int>(
    node, "localmap.window_size", p.window_size);
  p.optimize_landmarks = declareAndGet<bool>(
    node, "localmap.ba.optimize_landmarks", p.optimize_landmarks);
  p.max_optimized_landmark_depth_m = declareAndGet<double>(
    node, "localmap.ba.max_optimized_landmark_depth_m",
    p.max_optimized_landmark_depth_m);
  p.landmark_prior_sigma_m = declareAndGet<double>(
    node, "localmap.ba.landmark_prior_sigma_m", p.landmark_prior_sigma_m);
  p.boundary_max_keyframes = declareAndGet<int>(
    node, "localmap.ba.boundary_max_keyframes", p.boundary_max_keyframes);
  p.boundary_min_shared_points = declareAndGet<int>(
    node, "localmap.ba.boundary_min_shared_points",
    p.boundary_min_shared_points);
  p.outlier_chi2_threshold = declareAndGet<double>(
    node, "localmap.ba.outlier_chi2_threshold", p.outlier_chi2_threshold);
  p.reprojection_sigma_px = declareAndGet<double>(
    node, "localmap.ba.reprojection_sigma_px", p.reprojection_sigma_px);
  p.huber_k = declareAndGet<double>(node, "localmap.ba.huber_k", p.huber_k);
  p.cull_min_visible = declareAndGet<int>(
    node, "localmap.cull.min_visible", p.cull_min_visible);
  p.cull_min_found_ratio = declareAndGet<double>(
    node, "localmap.cull.min_found_ratio", p.cull_min_found_ratio);
  return p;
}

inline map::GlobalGraph::Params loadGlobalGraphParams(rclcpp::Node & node)
{
  map::GlobalGraph::Params p;
  p.enabled = declareAndGet<bool>(node, "global_graph.enabled", p.enabled);
  p.use_projection_factors = declareAndGet<bool>(
    node, "global_graph.use_projection_factors", p.use_projection_factors);
  p.odometry_translation_sigma_m = declareAndGet<double>(
    node, "global_graph.odometry_translation_sigma_m",
    p.odometry_translation_sigma_m);
  p.odometry_rotation_sigma_deg = declareAndGet<double>(
    node, "global_graph.odometry_rotation_sigma_deg",
    p.odometry_rotation_sigma_deg);
  p.odometry_jump_threshold_m = declareAndGet<double>(
    node, "global_graph.odometry_jump_threshold_m", p.odometry_jump_threshold_m);
  p.odometry_jump_sigma_scale = declareAndGet<double>(
    node, "global_graph.odometry_jump_sigma_scale", p.odometry_jump_sigma_scale);
  p.projection_sigma_px = declareAndGet<double>(
    node, "global_graph.projection_sigma_px", p.projection_sigma_px);
  p.update_every_n_keyframes = declareAndGet<int>(
    node, "global_graph.update_every_n_keyframes", p.update_every_n_keyframes);
  p.loop_translation_sigma_m = declareAndGet<double>(
    node, "global_graph.loop_translation_sigma_m", p.loop_translation_sigma_m);
  p.loop_rotation_sigma_deg = declareAndGet<double>(
    node, "global_graph.loop_rotation_sigma_deg", p.loop_rotation_sigma_deg);
  p.loop_huber_k = declareAndGet<double>(
    node, "global_graph.loop_huber_k", p.loop_huber_k);
  p.loop_extra_update_iterations = declareAndGet<int>(
    node, "global_graph.loop_extra_update_iterations",
    p.loop_extra_update_iterations);
  return p;
}

inline tracking::TrackingFrontend::Params loadTrackingParams(rclcpp::Node & node)
{
  const StereoParams stereo = loadStereoParams(node);

  tracking::TrackingFrontend::Params p;
  p.stereo_max_vertical_disparity_px = stereo.max_vertical_disparity_px;
  p.stereo_max_descriptor_distance = stereo.max_descriptor_distance;
  p.stereo_cross_check = stereo.cross_check;
  p.stereo_min_depth_m = stereo.init_min_depth_m;
  p.stereo_max_depth_m = stereo.init_max_depth_m;

  p.use_imu_orientation = declareAndGet<bool>(
    node, "tracking.use_imu_orientation", p.use_imu_orientation);
  p.imu_rotation_prior_sigma_deg = declareAndGet<double>(
    node, "tracking.imu_rotation_prior_sigma_deg", p.imu_rotation_prior_sigma_deg);

  p.motion_prediction_enabled = declareAndGet<bool>(
    node, "tracking.motion_prediction.enabled", p.motion_prediction_enabled);
  p.motion_prediction_dt_s = declareAndGet<double>(
    node, "tracking.motion_prediction.dt_s", p.motion_prediction_dt_s);
  p.motion_prediction_max_translation_m = declareAndGet<double>(
    node, "tracking.motion_prediction.max_translation_m",
    p.motion_prediction_max_translation_m);
  p.motion_prediction_max_rotation_deg = declareAndGet<double>(
    node, "tracking.motion_prediction.max_rotation_deg",
    p.motion_prediction_max_rotation_deg);
  if (p.motion_prediction_dt_s < 1e-6) {
    p.motion_prediction_dt_s = 0.1;
  }

  p.pose_fusion_enabled = declareAndGet<bool>(
    node, "tracking.pose_fusion.enabled", p.pose_fusion_enabled);
  p.pose_fusion_min_alpha = declareAndGet<double>(
    node, "tracking.pose_fusion.min_alpha", p.pose_fusion_min_alpha);
  p.pose_fusion_full_confidence_correspondences = declareAndGet<int>(
    node, "tracking.pose_fusion.full_confidence_correspondences",
    p.pose_fusion_full_confidence_correspondences);

  p.keyframe = loadKeyframeParams(node);
  p.loop_closure = loadLoopClosureParams(node);
  return p;
}

inline map::LocalMapping::Params loadLocalMappingParams(rclcpp::Node & node)
{
  const StereoParams stereo = loadStereoParams(node);

  map::LocalMapping::Params p;
  p.submap = loadSubmapParams(node);
  p.global_graph = loadGlobalGraphParams(node);
  p.loop_closure = loadLoopClosureParams(node);
  p.ba_enabled = declareAndGet<bool>(node, "localmap.ba.enabled", p.ba_enabled);
  p.max_pending_keyframes = declareAndGet<int>(
    node, "localmap.max_pending_keyframes", p.max_pending_keyframes);
  p.stereo_max_vertical_disparity_px = stereo.max_vertical_disparity_px;
  p.stereo_max_descriptor_distance = stereo.max_descriptor_distance;
  p.stereo_cross_check = stereo.cross_check;
  p.stereo_min_depth_m = stereo.init_min_depth_m;
  p.stereo_max_depth_m = stereo.init_max_depth_m;
  p.stereo_median_span_ratio = stereo.init_median_span_ratio;
  p.stereo_max_depth_uncertainty_ratio = stereo.max_depth_uncertainty_ratio;
  p.merge_distance_m = declareAndGet<double>(
    node, "localmap.merge.distance_m", p.merge_distance_m);
  p.merge_max_descriptor_distance = declareAndGet<int>(
    node, "localmap.merge.max_descriptor_distance",
    p.merge_max_descriptor_distance);
  p.dense_map_enabled = declareAndGet<bool>(
    node, "dense_map.enabled", p.dense_map_enabled);
  return p;
}

inline camera::StereoRectifier::Params loadRectifierParams(rclcpp::Node & node)
{
  const auto load_side =
    [&node](const std::string & prefix) {
      camera::StereoRectifier::CameraCalibration calibration;
      const std::vector<double> empty;
      calibration.raw_size =
        declareAndGet<std::vector<double>>(node, prefix + ".size", empty);
      calibration.rect_size =
        declareAndGet<std::vector<double>>(node, prefix + ".rect_size", empty);
      calibration.k = declareAndGet<std::vector<double>>(node, prefix + ".k", empty);
      calibration.d = declareAndGet<std::vector<double>>(node, prefix + ".d", empty);
      calibration.r = declareAndGet<std::vector<double>>(node, prefix + ".r", empty);
      calibration.p = declareAndGet<std::vector<double>>(node, prefix + ".p", empty);
      return calibration;
    };

  camera::StereoRectifier::Params p;
  p.enable = declareAndGet<bool>(node, "tracking.rectification.enable", false);
  p.left = load_side("tracking.rectification.left");
  p.right = load_side("tracking.rectification.right");
  return p;
}

}  // namespace visual_slam::params
