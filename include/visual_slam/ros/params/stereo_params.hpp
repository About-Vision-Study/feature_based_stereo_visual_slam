#pragma once

#include <rclcpp/rclcpp.hpp>

#include "visual_slam/ros/params/declare_util.hpp"

namespace visual_slam::params
{

/**
 * Raw tracking.stereo.* parameter domain, shared by the initialization,
 * tracking-frontend, and local-mapping loaders.
 */
struct StereoParams
{
  int min_matches{40};
  int min_initial_map_points{15};
  double max_vertical_disparity_px{3.0};
  int max_descriptor_distance{80};
  bool cross_check{true};
  /** Triangulated 3D in left camera frame; use with rectified images + matching projection parameters. */
  double init_min_depth_m{0.3};
  double init_max_depth_m{150.0};
  /** After depth clip: keep z in [median/ratio, median*ratio] (0 = disable). Cuts bad stereo matches. */
  double init_median_span_ratio{6.0};
  /** Assumed stereo disparity matching noise, used by the depth-uncertainty gate. */
  double disparity_sigma_px{1.0};
  /** Reject stereo points whose relative depth stddev sigma_z/z exceeds this (0 = disable). */
  double max_depth_uncertainty_ratio{0.0};
};

inline StereoParams loadStereoParams(rclcpp::Node & node)
{
  StereoParams p;
  p.min_matches = declareAndGet<int>(node, "tracking.stereo.min_matches", 40);
  p.min_initial_map_points =
    declareAndGet<int>(node, "tracking.stereo.min_initial_map_points", 15);
  p.max_vertical_disparity_px =
    declareAndGet<double>(node, "tracking.stereo.max_vertical_disparity_px", 3.0);
  p.max_descriptor_distance =
    declareAndGet<int>(node, "tracking.stereo.max_descriptor_distance", 80);
  p.cross_check = declareAndGet<bool>(node, "tracking.stereo.cross_check", true);
  p.init_min_depth_m =
    declareAndGet<double>(node, "tracking.stereo.init.min_depth_m", 0.3);
  p.init_max_depth_m =
    declareAndGet<double>(node, "tracking.stereo.init.max_depth_m", 150.0);
  p.init_median_span_ratio =
    declareAndGet<double>(node, "tracking.stereo.init.median_span_ratio", 6.0);
  p.disparity_sigma_px =
    declareAndGet<double>(node, "tracking.stereo.disparity_sigma_px", 1.0);
  p.max_depth_uncertainty_ratio = declareAndGet<double>(
    node, "tracking.stereo.max_depth_uncertainty_ratio", 0.0);

  if (p.init_min_depth_m < 1e-6) {
    p.init_min_depth_m = 0.3;
  }
  if (p.init_max_depth_m <= p.init_min_depth_m) {
    p.init_max_depth_m = p.init_min_depth_m + 1.0;
  }
  return p;
}

}  // namespace visual_slam::params
