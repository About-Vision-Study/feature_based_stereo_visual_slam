#pragma once

#include <rclcpp/rclcpp.hpp>

#include "visual_slam/pipeline/local_mapping.hpp"
#include "visual_slam/ros/params/declare_util.hpp"
#include "visual_slam/ros/params/global_graph_params.hpp"
#include "visual_slam/ros/params/loop_closure_params.hpp"
#include "visual_slam/ros/params/stereo_params.hpp"
#include "visual_slam/ros/params/submap_params.hpp"

namespace visual_slam::params
{

inline map::LocalMapping::Params loadLocalMappingParams(rclcpp::Node & node)
{
  const StereoParams stereo = loadStereoParams(node);

  map::LocalMapping::Params p;
  p.submap = loadSubmapParams(node);
  p.global_graph = loadGlobalGraphParams(node);
  p.loop_closure = loadLoopClosureParams(node);
  p.ba_enabled = declareAndGet<bool>(node, "submapping.ba.enabled", true);
  p.max_pending_keyframes =
    declareAndGet<int>(node, "submapping.max_pending_keyframes", 1);
  p.stereo_max_vertical_disparity_px = stereo.max_vertical_disparity_px;
  p.stereo_max_descriptor_distance = stereo.max_descriptor_distance;
  p.stereo_cross_check = stereo.cross_check;
  p.stereo_min_depth_m = stereo.init_min_depth_m;
  p.stereo_max_depth_m = stereo.init_max_depth_m;
  p.stereo_median_span_ratio = stereo.init_median_span_ratio;
  p.stereo_disparity_sigma_px = stereo.disparity_sigma_px;
  p.stereo_max_depth_uncertainty_ratio = stereo.max_depth_uncertainty_ratio;
  p.merge_distance_m = declareAndGet<double>(node, "submapping.merge.distance_m", 0.20);
  p.merge_max_descriptor_distance =
    declareAndGet<int>(node, "submapping.merge.max_descriptor_distance", 32);
  p.dense_map_enabled = declareAndGet<bool>(node, "dense_map.enabled", true);
  p.dense_map_max_points_per_keyframe =
    declareAndGet<int>(node, "dense_map.max_points_per_keyframe", 20000);
  p.dense_map_min_depth_m = declareAndGet<double>(node, "dense_map.min_depth_m", 0.5);
  p.dense_map_max_depth_m = declareAndGet<double>(node, "dense_map.max_depth_m", 25.0);
  p.dense_map_publish_every_n_keyframes =
    declareAndGet<int>(node, "dense_map.publish_every_n_keyframes", 3);
  p.dense_map_voxel_size_m =
    declareAndGet<double>(node, "dense_map.voxel_size_m", 0.15);
  return p;
}

}  // namespace visual_slam::params
