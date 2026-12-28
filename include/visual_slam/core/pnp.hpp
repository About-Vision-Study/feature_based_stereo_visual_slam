#pragma once

#include <optional>
#include <vector>

#include "visual_slam/core/geometry.hpp"

namespace visual_slam
{

struct PnpOptions
{
  int iterations{100};
  double reprojection_px{5.0};
  size_t min_inliers{12};
  double min_inlier_ratio{0.0};
  /** Polish the RANSAC pose on its inliers. */
  bool refine{false};
};

struct PnpResult
{
  Eigen::Isometry3d world_to_cam{Eigen::Isometry3d::Identity()};
  std::vector<int> inliers;
};

/** EPnP-RANSAC camera body pose from world points and pixels; empty when the consensus is too weak. */
std::optional<PnpResult> solvePnp(const std::vector<Eigen::Vector3d> & points, const std::vector<cv::Point2f> & pixels, const PinholeCamera & camera,
                                  const PnpOptions & options);

}  // namespace visual_slam
