#pragma once

#include <rclcpp/rclcpp.hpp>

#include "visual_slam/pipeline/tracking_frontend.hpp"
#include "visual_slam/ros/params/declare_util.hpp"
#include "visual_slam/ros/params/keyframe_params.hpp"
#include "visual_slam/ros/params/loop_closure_params.hpp"
#include "visual_slam/ros/params/stereo_params.hpp"

namespace visual_slam::params
{

inline tracking::TrackingFrontend::Params loadTrackingFrontendParams(rclcpp::Node & node)
{
  const StereoParams stereo = loadStereoParams(node);

  tracking::TrackingFrontend::Params p;
  p.stereo_max_vertical_disparity_px = stereo.max_vertical_disparity_px;
  p.stereo_max_descriptor_distance = stereo.max_descriptor_distance;
  p.stereo_cross_check = stereo.cross_check;
  p.stereo_min_depth_m = stereo.init_min_depth_m;
  p.stereo_max_depth_m = stereo.init_max_depth_m;

  p.motion_prediction_enabled =
    declareAndGet<bool>(node, "tracking.motion_prediction.enabled", true);
  p.motion_prediction_dt_s =
    declareAndGet<double>(node, "tracking.motion_prediction.dt_s", 1.0 / 30.0);
  p.motion_prediction_max_translation_m = declareAndGet<double>(
    node, "tracking.motion_prediction.max_translation_m", 2.0);
  p.motion_prediction_max_rotation_deg = declareAndGet<double>(
    node, "tracking.motion_prediction.max_rotation_deg", 20.0);
  if (p.motion_prediction_dt_s < 1e-6) {
    p.motion_prediction_dt_s = 1.0 / 30.0;
  }
  if (p.motion_prediction_max_translation_m < 1e-6) {
    p.motion_prediction_max_translation_m = 2.0;
  }
  if (p.motion_prediction_max_rotation_deg < 1e-6) {
    p.motion_prediction_max_rotation_deg = 20.0;
  }

  p.pose_fusion_enabled =
    declareAndGet<bool>(node, "tracking.pose_fusion.enabled", true);
  p.pose_fusion_min_alpha =
    declareAndGet<double>(node, "tracking.pose_fusion.min_alpha", 0.35);
  p.pose_fusion_full_confidence_correspondences = declareAndGet<int>(
    node, "tracking.pose_fusion.full_confidence_correspondences", 120);

  p.use_imu_orientation =
    declareAndGet<bool>(node, "tracking.use_imu_orientation", false);
  p.imu_rotation_prior_sigma_deg = declareAndGet<double>(
    node, "tracking.imu_rotation_prior_sigma_deg", 3.0);

  p.keyframe = loadKeyframeSuccessorParams(node);
  p.loop_closure = loadLoopClosureParams(node);
  return p;
}

}  // namespace visual_slam::params
