#pragma once

#include <vector>

#include "visual_slam/core/geometry.hpp"
#include "visual_slam/core/types.hpp"

namespace visual_slam
{

struct ProjectionMatchParams
{
  /** Search radius around the projected point. */
  double gate_px{20.0};
  int max_descriptor_distance{64};
  double descriptor_ratio{0.8};
};

struct ProjectionMatch
{
  size_t point_index{0};
  size_t feature_index{0};
};

/** One-to-one matches of map points to the features around their projection, best descriptor first. */
std::vector<ProjectionMatch> matchByProjection(const std::vector<MapPoint> & points, const Features & features, const Eigen::Isometry3d & world_to_cam,
                                               const PinholeCamera & camera, const cv::Size & image_size, const ProjectionMatchParams & params);

}  // namespace visual_slam
