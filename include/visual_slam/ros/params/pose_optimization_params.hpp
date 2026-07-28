#pragma once

#include <rclcpp/rclcpp.hpp>

#include "visual_slam/modules/refine/pose_optimization.hpp"
#include "visual_slam/ros/params/declare_util.hpp"

namespace visual_slam::params
{

struct PoseOptimizationParams
{
  int min_feature_count{120};
  int stereo_vo_min_correspondences{20};
  tracking::PoseOptimization::CoarseTrackingParams coarse_tracking;
};

inline tracking::PoseOptimization::CoarseTrackingParams
loadCoarseTrackingParams(rclcpp::Node & node)
{
  tracking::PoseOptimization::CoarseTrackingParams p;
  p.enabled = declareAndGet<bool>(node, "tracking.coarse_tracking.enabled", true);
  p.spatial_gate_m =
    declareAndGet<double>(node, "tracking.coarse_tracking.spatial_gate_m", 1.0);
  p.max_descriptor_distance =
    declareAndGet<int>(node, "tracking.coarse_tracking.max_descriptor_distance", 80);
  p.descriptor_ratio =
    declareAndGet<double>(node, "tracking.coarse_tracking.descriptor_ratio", 0.85);
  p.minimum_correspondences =
    declareAndGet<int>(node, "tracking.coarse_tracking.minimum_correspondences", 20);
  p.minimum_inliers =
    declareAndGet<int>(node, "tracking.coarse_tracking.minimum_inliers", 15);
  p.minimum_inlier_ratio =
    declareAndGet<double>(node, "tracking.coarse_tracking.minimum_inlier_ratio", 0.4);
  p.inlier_residual_m =
    declareAndGet<double>(node, "tracking.coarse_tracking.inlier_residual_m", 0.5);
  p.maximum_mean_residual_m = declareAndGet<double>(
    node, "tracking.coarse_tracking.maximum_mean_residual_m", 1.0);
  p.maximum_translation_increment_m = declareAndGet<double>(
    node, "tracking.coarse_tracking.maximum_translation_increment_m", 5.0);
  p.maximum_rotation_increment_deg = declareAndGet<double>(
    node, "tracking.coarse_tracking.maximum_rotation_increment_deg", 45.0);
  p.noise_sigma_m =
    declareAndGet<double>(node, "tracking.coarse_tracking.noise_sigma_m", 0.1);
  p.huber_k = declareAndGet<double>(node, "tracking.coarse_tracking.huber_k", 1.0);
  p.max_iterations =
    declareAndGet<int>(node, "tracking.coarse_tracking.max_iterations", 30);
  p.depth_uncertainty_ref_m = declareAndGet<double>(
    node, "tracking.coarse_tracking.depth_uncertainty_ref_m", 10.0);
  return p;
}

inline PoseOptimizationParams loadPoseOptimizationParams(rclcpp::Node & node)
{
  PoseOptimizationParams p;
  p.min_feature_count = declareAndGet<int>(node, "tracking.min_feature_count", 120);
  p.stereo_vo_min_correspondences =
    declareAndGet<int>(node, "tracking.stereo_vo.min_correspondences", 20);
  p.coarse_tracking = loadCoarseTrackingParams(node);
  return p;
}

}  // namespace visual_slam::params
