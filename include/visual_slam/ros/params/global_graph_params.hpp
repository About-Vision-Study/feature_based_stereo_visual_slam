#pragma once

#include <rclcpp/rclcpp.hpp>

#include "visual_slam/modules/refine/global_graph.hpp"
#include "visual_slam/ros/params/declare_util.hpp"

namespace visual_slam::params
{

inline map::GlobalGraph::Params loadGlobalGraphParams(rclcpp::Node & node)
{
  map::GlobalGraph::Params p;
  p.enabled = declareAndGet<bool>(node, "global_graph.enabled", true);
  p.use_projection_factors =
    declareAndGet<bool>(node, "global_graph.use_projection_factors", false);
  p.odometry_translation_sigma_m =
    declareAndGet<double>(node, "global_graph.odometry_translation_sigma_m", 0.05);
  p.odometry_rotation_sigma_deg =
    declareAndGet<double>(node, "global_graph.odometry_rotation_sigma_deg", 1.0);
  p.odometry_jump_threshold_m =
    declareAndGet<double>(node, "global_graph.odometry_jump_threshold_m", 10.0);
  p.odometry_jump_sigma_scale =
    declareAndGet<double>(node, "global_graph.odometry_jump_sigma_scale", 100.0);
  p.projection_sigma_px =
    declareAndGet<double>(node, "global_graph.projection_sigma_px", 2.0);
  p.huber_k = declareAndGet<double>(node, "global_graph.huber_k", 4.0);
  p.prior_sigma = declareAndGet<double>(node, "global_graph.prior_sigma", 1e-6);
  p.update_every_n_keyframes =
    declareAndGet<int>(node, "global_graph.update_every_n_keyframes", 1);
  p.loop_translation_sigma_m =
    declareAndGet<double>(node, "global_graph.loop_translation_sigma_m", 0.3);
  p.loop_rotation_sigma_deg =
    declareAndGet<double>(node, "global_graph.loop_rotation_sigma_deg", 2.0);
  p.loop_huber_k = declareAndGet<double>(node, "global_graph.loop_huber_k", 1.0);
  p.loop_extra_update_iterations =
    declareAndGet<int>(node, "global_graph.loop_extra_update_iterations", 5);
  return p;
}

}  // namespace visual_slam::params
