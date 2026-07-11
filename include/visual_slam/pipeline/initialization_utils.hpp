#pragma once

#include <algorithm>
#include <cmath>
#include <vector>

#include "visual_slam/core/types.hpp"

namespace visual_slam::util::initialization
{

inline std::vector<map::MapPoint>
filterDepthOutliers(
  const std::vector<map::MapPoint> & points,
  double min_depth_m, double max_depth_m,
  double median_span_ratio)
{
  std::vector<map::MapPoint> depth_filtered;
  depth_filtered.reserve(points.size());
  for (const auto & point : points) {
    const double depth = point.position.x();
    if (point.position.allFinite() && depth >= min_depth_m &&
      depth <= max_depth_m)
    {
      depth_filtered.push_back(point);
    }
  }

  if (depth_filtered.empty() || median_span_ratio <= 1.0) {
    return depth_filtered;
  }

  std::vector<double> depths;
  depths.reserve(depth_filtered.size());
  for (const auto & point : depth_filtered) {
    depths.push_back(point.position.x());
  }
  const auto median_it = depths.begin() + static_cast<long>(depths.size() / 2);
  std::nth_element(depths.begin(), median_it, depths.end());
  const double median_depth = *median_it;
  if (!std::isfinite(median_depth) || median_depth <= 0.0) {
    return depth_filtered;
  }

  const double min_median_depth = median_depth / median_span_ratio;
  const double max_median_depth = median_depth * median_span_ratio;
  std::vector<map::MapPoint> median_filtered;
  median_filtered.reserve(depth_filtered.size());
  for (const auto & point : depth_filtered) {
    const double depth = point.position.x();
    if (depth >= min_median_depth && depth <= max_median_depth) {
      median_filtered.push_back(point);
    }
  }
  return median_filtered;
}

} // namespace visual_slam::util::initialization
