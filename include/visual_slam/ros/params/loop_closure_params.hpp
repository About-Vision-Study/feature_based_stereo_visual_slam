#pragma once

#include <rclcpp/rclcpp.hpp>

#include "visual_slam/modules/loop/loop_detector.hpp"
#include "visual_slam/ros/params/declare_util.hpp"

namespace visual_slam::params
{

inline map::LoopDetector::Params loadLoopClosureParams(rclcpp::Node & node)
{
  map::LoopDetector::Params p;
  p.enabled = declareAndGet<bool>(node, "loop_closure.enabled", true);
  p.min_keyframe_gap =
    declareAndGet<int>(node, "loop_closure.min_keyframe_gap", 50);
  p.search_radius_m =
    declareAndGet<double>(node, "loop_closure.search_radius_m", 15.0);
  p.max_candidates =
    declareAndGet<int>(node, "loop_closure.max_candidates", 3);
  p.max_descriptor_distance =
    declareAndGet<int>(node, "loop_closure.max_descriptor_distance", 64);
  p.descriptor_ratio =
    declareAndGet<double>(node, "loop_closure.descriptor_ratio", 0.75);
  p.min_matches = declareAndGet<int>(node, "loop_closure.min_matches", 30);
  p.pnp_reprojection_error_px =
    declareAndGet<double>(node, "loop_closure.pnp_reprojection_error_px", 4.0);
  p.pnp_iterations =
    declareAndGet<int>(node, "loop_closure.pnp_iterations", 200);
  p.pnp_min_inliers =
    declareAndGet<int>(node, "loop_closure.pnp_min_inliers", 25);
  p.pnp_min_inlier_ratio =
    declareAndGet<double>(node, "loop_closure.pnp_min_inlier_ratio", 0.4);
  p.max_correction_m =
    declareAndGet<double>(node, "loop_closure.max_correction_m", 10.0);
  p.max_correction_deg =
    declareAndGet<double>(node, "loop_closure.max_correction_deg", 30.0);
  p.cooldown_keyframes =
    declareAndGet<int>(node, "loop_closure.cooldown_keyframes", 15);
  p.relocalization_enabled =
    declareAndGet<bool>(node, "loop_closure.relocalization.enabled", true);
  p.reloc_min_inliers =
    declareAndGet<int>(node, "loop_closure.relocalization.min_inliers", 20);
  p.reloc_max_distance_from_candidate_m = declareAndGet<double>(
    node, "loop_closure.relocalization.max_distance_from_candidate_m", 40.0);
  return p;
}

}  // namespace visual_slam::params
