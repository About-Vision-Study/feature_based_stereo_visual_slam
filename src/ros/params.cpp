#include "visual_slam/ros/params.hpp"

#include <algorithm>
#include <utility>
#include <vector>

namespace visual_slam
{

namespace
{

/** Declares parameters under one prefix, using the variable's current value as the default. */
class Loader
{
public:
  Loader(rclcpp::Node & node, std::string prefix)
  : node_(node),
    prefix_(std::move(prefix))
  {}

  template <typename T>
  void operator()(const std::string & name, T & value) const
  {
    value = node_.declare_parameter<T>(prefix_ + name, value);
  }

private:
  rclcpp::Node & node_;
  std::string prefix_;
};

void loadCalibration(rclcpp::Node & node, const std::string & prefix, StereoRectifier::CameraCalibration & calibration)
{
  const Loader load(node, prefix);
  load("size", calibration.raw_size);
  load("rect_size", calibration.rect_size);
  load("k", calibration.k);
  load("d", calibration.d);
  load("r", calibration.r);
  load("p", calibration.p);
}

void loadTracking(rclcpp::Node & node, NodeParams & p)
{
  const Loader load(node, "tracking.");
  load("min_feature_count", p.tracker.min_feature_count);
  load("stereo_vo.min_correspondences", p.tracker.min_correspondences);
  load("use_imu_orientation", p.frontend.use_imu_orientation);
  load("imu_rotation_prior_sigma_deg", p.frontend.imu_rotation_prior_sigma_deg);
  load("motion_prediction.enabled", p.frontend.motion_prediction_enabled);
  load("motion_prediction.max_translation_m", p.frontend.motion_limits.max_translation_m);
  load("motion_prediction.max_rotation_deg", p.frontend.motion_limits.max_rotation_deg);
  load("pose_fusion.enabled", p.frontend.pose_fusion_enabled);
  load("pose_fusion.min_alpha", p.frontend.pose_fusion_min_alpha);
  load("pose_fusion.full_confidence_correspondences", p.frontend.pose_fusion_full_confidence_correspondences);

  auto & coarse = p.tracker.coarse;
  load("coarse_tracking.enabled", coarse.enabled);
  load("coarse_tracking.spatial_gate_m", coarse.spatial_gate_m);
  load("coarse_tracking.max_descriptor_distance", coarse.max_descriptor_distance);
  load("coarse_tracking.descriptor_ratio", coarse.descriptor_ratio);
  load("coarse_tracking.minimum_correspondences", coarse.minimum_correspondences);
  load("coarse_tracking.minimum_inliers", coarse.minimum_inliers);
  load("coarse_tracking.minimum_inlier_ratio", coarse.minimum_inlier_ratio);
  load("coarse_tracking.inlier_residual_m", coarse.inlier_residual_m);
  load("coarse_tracking.maximum_mean_residual_m", coarse.maximum_mean_residual_m);
  load("coarse_tracking.maximum_translation_increment_m", coarse.maximum_translation_increment_m);
  load("coarse_tracking.maximum_rotation_increment_deg", coarse.maximum_rotation_increment_deg);
  load("coarse_tracking.depth_uncertainty_ref_m", coarse.depth_uncertainty_ref_m);

  load("orb.n_features", p.orb.n_features);
  load("orb.scale_factor", p.orb.scale_factor);
  load("orb.n_levels", p.orb.n_levels);
  load("orb.fast_threshold", p.orb.fast_threshold);

  load("stereo.max_vertical_disparity_px", p.stereo.max_vertical_disparity_px);
  load("stereo.max_descriptor_distance", p.stereo.max_descriptor_distance);
  load("stereo.cross_check", p.stereo.cross_check);
  load("stereo.max_depth_uncertainty_ratio", p.mapping.max_depth_uncertainty_ratio);
  load("stereo.init.min_depth_m", p.mapping.min_depth_m);
  load("stereo.init.max_depth_m", p.mapping.max_depth_m);
  load("stereo.init.median_span_ratio", p.mapping.median_span_ratio);
  p.mapping.min_depth_m = std::max(1e-6, p.mapping.min_depth_m);
  p.mapping.max_depth_m = p.mapping.max_depth_m > p.mapping.min_depth_m ? p.mapping.max_depth_m : p.mapping.min_depth_m + 1.0;
  p.frontend.min_depth_m = p.mapping.min_depth_m;
  p.frontend.max_depth_m = p.mapping.max_depth_m;

  load("rectification.enable", p.rectifier.enable);
  loadCalibration(node, "tracking.rectification.left.", p.rectifier.left);
  loadCalibration(node, "tracking.rectification.right.", p.rectifier.right);
}

void loadKeyframe(rclcpp::Node & node, NodeParams & p)
{
  const Loader load(node, "keyframe.");
  load("min_tracked_correspondences", p.frontend.keyframe.min_tracked_correspondences);
  load("min_visible_map_points", p.frontend.keyframe.min_visible_map_points);
  load("min_feature_overlap_ratio", p.frontend.keyframe.min_feature_overlap_ratio);
  load("view_change_deg", p.frontend.keyframe.view_change_deg);
  load("cooldown_frames", p.frontend.keyframe.cooldown_frames);
}

void loadLocalMap(rclcpp::Node & node, NodeParams & p)
{
  const Loader load(node, "localmap.");
  load("window_size", p.submap.window_size);
  load("max_pending_keyframes", p.mapping.max_pending_keyframes);
  load("ba.enabled", p.local_ba.enabled);
  load("ba.optimize_landmarks", p.local_ba.optimize_landmarks);
  load("ba.max_optimized_landmark_depth_m", p.local_ba.max_optimized_landmark_depth_m);
  load("ba.landmark_prior_sigma_m", p.local_ba.landmark_prior_sigma_m);
  load("ba.boundary_max_keyframes", p.local_ba.boundary_max_keyframes);
  load("ba.boundary_min_shared_points", p.local_ba.boundary_min_shared_points);
  load("ba.outlier_chi2_threshold", p.local_ba.outlier_chi2_threshold);
  load("ba.reprojection_sigma_px", p.local_ba.reprojection_sigma_px);
  load("ba.huber_k", p.local_ba.huber_k);
  load("cull.min_visible", p.submap.cull_min_visible);
  load("cull.min_found_ratio", p.submap.cull_min_found_ratio);
  load("merge.distance_m", p.submap.merge_distance_m);
  load("merge.max_descriptor_distance", p.submap.merge_max_descriptor_distance);
}

void loadPoseGraph(rclcpp::Node & node, NodeParams & p)
{
  const Loader load(node, "global_graph.");
  load("enabled", p.pose_graph.enabled);
  load("odometry_translation_sigma_m", p.pose_graph.odometry_translation_sigma_m);
  load("odometry_rotation_sigma_deg", p.pose_graph.odometry_rotation_sigma_deg);
  load("odometry_jump_threshold_m", p.pose_graph.odometry_jump_threshold_m);
  load("odometry_jump_sigma_scale", p.pose_graph.odometry_jump_sigma_scale);
  load("loop_translation_sigma_m", p.pose_graph.loop_translation_sigma_m);
  load("loop_rotation_sigma_deg", p.pose_graph.loop_rotation_sigma_deg);
  load("loop_huber_k", p.pose_graph.loop_huber_k);
}

void loadLoopClosure(rclcpp::Node & node, NodeParams & p)
{
  const Loader load(node, "loop_closure.");
  load("enabled", p.loop.enabled);
  load("min_keyframe_gap", p.loop.min_keyframe_gap);
  load("search_radius_m", p.loop.search_radius_m);
  load("max_candidates", p.loop.max_candidates);
  load("max_descriptor_distance", p.loop.max_descriptor_distance);
  load("descriptor_ratio", p.loop.descriptor_ratio);
  load("min_matches", p.loop.min_matches);
  load("pnp_reprojection_error_px", p.loop.pnp_reprojection_error_px);
  load("pnp_min_inliers", p.loop.pnp_min_inliers);
  load("pnp_min_inlier_ratio", p.loop.pnp_min_inlier_ratio);
  load("max_correction_m", p.loop.max_correction_m);
  load("max_correction_deg", p.loop.max_correction_deg);
  load("cooldown_keyframes", p.loop.cooldown_keyframes);
  load("relocalization.enabled", p.loop.relocalization_enabled);
  load("relocalization.min_inliers", p.loop.reloc_min_inliers);
  load("relocalization.max_distance_from_candidate_m", p.loop.reloc_max_distance_from_candidate_m);
  p.frontend.relocalization_enabled = p.loop.relocalization_enabled;
}

}  // namespace

NodeParams loadParams(rclcpp::Node & node)
{
  NodeParams p;
  const Loader load(node, "");
  load("debug_mode", p.debug_mode);
  load("input.left_cam_topic", p.left_cam_topic);
  load("input.right_cam_topic", p.right_cam_topic);
  load("input.gps_fix_topic", p.gps_fix_topic);
  load("input.imu_topic", p.imu_topic);
  load("dense_map.enabled", p.dense_map.enabled);
  loadTracking(node, p);
  loadKeyframe(node, p);
  loadLocalMap(node, p);
  loadPoseGraph(node, p);
  loadLoopClosure(node, p);
  return p;
}

}  // namespace visual_slam
