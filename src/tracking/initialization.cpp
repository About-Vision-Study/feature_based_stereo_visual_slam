#include "visual_slam/tracking/initialization.hpp"

#include <algorithm>
#include <cmath>

#include "visual_slam/map/global_map.hpp"
#include "visual_slam/map/keyframe.hpp"

namespace visual_slam::tracking
{

namespace
{
std::vector<visual_slam::map::MapPoint> filterDepthOutliers(
  const std::vector<visual_slam::map::MapPoint> & points, double min_depth_m, double max_depth_m,
  double median_span_ratio)
{
  std::vector<visual_slam::map::MapPoint> depth_filtered;
  depth_filtered.reserve(points.size());
  for (const auto & point : points)
  {
    const double depth = point.position.x();
    if (point.position.allFinite() && depth >= min_depth_m && depth <= max_depth_m)
    {
      depth_filtered.push_back(point);
    }
  }

  if (depth_filtered.empty() || median_span_ratio <= 1.0)
  {
    return depth_filtered;
  }

  std::vector<double> depths;
  depths.reserve(depth_filtered.size());
  for (const auto & point : depth_filtered)
  {
    depths.push_back(point.position.x());
  }
  const auto median_it = depths.begin() + static_cast<long>(depths.size() / 2);
  std::nth_element(depths.begin(), median_it, depths.end());
  const double median_depth = *median_it;
  if (!std::isfinite(median_depth) || median_depth <= 0.0)
  {
    return depth_filtered;
  }

  const double min_median_depth = median_depth / median_span_ratio;
  const double max_median_depth = median_depth * median_span_ratio;
  std::vector<visual_slam::map::MapPoint> median_filtered;
  median_filtered.reserve(depth_filtered.size());
  for (const auto & point : depth_filtered)
  {
    const double depth = point.position.x();
    if (depth >= min_median_depth && depth <= max_median_depth)
    {
      median_filtered.push_back(point);
    }
  }
  return median_filtered;
}
}

Initialization::Initialization(
  int min_stereo_matches, int min_initial_map_points, double max_vertical_disparity_px, double init_min_depth_m,
  double init_max_depth_m, double init_median_span_ratio)
: min_stereo_matches_(min_stereo_matches),
  min_initial_map_points_(min_initial_map_points),
  init_min_depth_m_(init_min_depth_m),
  init_max_depth_m_(init_max_depth_m),
  init_median_span_ratio_(init_median_span_ratio)
{
  (void)max_vertical_disparity_px;
}

bool Initialization::tryStereoFirstKeyframe(
  const std::vector<visual_slam::map::MapPoint> & stereo_map_points, const cv::Mat & descriptors_left,
  visual_slam::map::GlobalMap & map_db, size_t keyframe_id, double stamp_sec,
  const Eigen::Isometry3d & first_keyframe_pose)
{
  if (initialized_)
  {
    last_stage_ = "already_initialized";
    return true;
  }

  if (stereo_map_points.size() < static_cast<size_t>(min_stereo_matches_))
  {
    last_stage_ = "not_enough_stereo_points";
    return false;
  }

  std::vector<visual_slam::map::MapPoint> accepted_points = filterDepthOutliers(
    stereo_map_points, init_min_depth_m_, init_max_depth_m_, init_median_span_ratio_);
  if (accepted_points.size() < static_cast<size_t>(min_initial_map_points_))
  {
    last_stage_ = "not_enough_initial_map_points";
    return false;
  }

  map_db.addKeyframe(visual_slam::map::Keyframe(keyframe_id, stamp_sec, first_keyframe_pose, descriptors_left));
  map_db.addMapPoints(accepted_points);
  initialized_ = true;
  last_stage_ = "initialized";
  return true;
}

bool Initialization::isInitialized() const
{
  return initialized_;
}

void Initialization::reset()
{
  initialized_ = false;
}

std::string Initialization::lastStage() const
{
  return last_stage_;
}

}
