#pragma once

#include <rclcpp/rclcpp.hpp>

#include "visual_slam/core/keyframe.hpp"
#include "visual_slam/ros/params/declare_util.hpp"

namespace visual_slam::params
{

inline map::Keyframe::SuccessorParams loadKeyframeSuccessorParams(rclcpp::Node & node)
{
  map::Keyframe::SuccessorParams p;
  p.min_tracked_correspondences =
    declareAndGet<int>(node, "keyframe.min_tracked_correspondences", 20);
  p.min_visible_map_points =
    declareAndGet<int>(node, "keyframe.min_visible_map_points", 20);
  p.min_new_map_points = declareAndGet<int>(node, "keyframe.min_new_map_points", 30);
  p.view_change_deg = declareAndGet<double>(node, "keyframe.view_change_deg", 12.0);
  p.min_feature_overlap_ratio =
    declareAndGet<double>(node, "keyframe.min_feature_overlap_ratio", 0.35);
  p.cooldown_frames = declareAndGet<int>(node, "keyframe.cooldown_frames", 5);
  return p;
}

}  // namespace visual_slam::params
