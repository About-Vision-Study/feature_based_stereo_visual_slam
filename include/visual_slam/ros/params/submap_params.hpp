#pragma once

#include <rclcpp/rclcpp.hpp>

#include "visual_slam/modules/refine/submap.hpp"
#include "visual_slam/ros/params/declare_util.hpp"

namespace visual_slam::params
{

inline map::Submap::Params loadSubmapParams(rclcpp::Node & node)
{
  map::Submap::Params p;
  p.window_size = declareAndGet<int>(node, "submapping.window_size", 10);
  p.min_observations = declareAndGet<int>(node, "submapping.ba.min_observations", 2);
  p.min_landmarks = declareAndGet<int>(node, "submapping.ba.min_landmarks", 6);
  p.min_active_poses = declareAndGet<int>(node, "submapping.ba.min_active_poses", 2);
  p.max_descriptor_distance =
    declareAndGet<int>(node, "submapping.ba.max_descriptor_distance", 64);
  p.descriptor_ratio =
    declareAndGet<double>(node, "submapping.ba.descriptor_ratio", 0.8);
  p.reprojection_gate_px =
    declareAndGet<double>(node, "submapping.ba.reprojection_gate_px", 30.0);
  p.reprojection_sigma_px =
    declareAndGet<double>(node, "submapping.ba.reprojection_sigma_px", 2.0);
  p.huber_k = declareAndGet<double>(node, "submapping.ba.huber_k", 4.0);
  p.max_iterations = declareAndGet<int>(node, "submapping.ba.max_iterations", 30);
  p.lambda_initial = declareAndGet<double>(node, "submapping.ba.lambda_initial", 1e-3);
  p.anchor_sigma = declareAndGet<double>(node, "submapping.ba.anchor_sigma", 1e-6);
  p.orb_scale_factor = declareAndGet<double>(node, "tracking.orb.scale_factor", 1.2);
  p.orb_n_levels = declareAndGet<int>(node, "tracking.orb.n_levels", 8);
  p.window_hysteresis_margin =
    declareAndGet<double>(node, "submapping.window_hysteresis_margin", 1.0);
  p.optimize_landmarks =
    declareAndGet<bool>(node, "submapping.ba.optimize_landmarks", true);
  p.max_optimized_landmark_depth_m = declareAndGet<double>(
    node, "submapping.ba.max_optimized_landmark_depth_m", 50.0);
  p.landmark_prior_sigma_m =
    declareAndGet<double>(node, "submapping.ba.landmark_prior_sigma_m", 0.5);
  p.outlier_chi2_threshold =
    declareAndGet<double>(node, "submapping.ba.outlier_chi2_threshold", 5.991);
  p.cull_min_visible =
    declareAndGet<int>(node, "submapping.cull.min_visible", 5);
  p.cull_min_found_ratio =
    declareAndGet<double>(node, "submapping.cull.min_found_ratio", 0.25);
  p.covisibility_min_shared_points =
    declareAndGet<int>(node, "submapping.covisibility.min_shared_points", 15);
  return p;
}

}  // namespace visual_slam::params
