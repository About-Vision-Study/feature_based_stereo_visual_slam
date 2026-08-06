#pragma once

#include <algorithm>
#include <cmath>
#include <string>
#include <vector>

#include <Eigen/Dense>

#include <opencv2/core.hpp>

#include "visual_slam/core/types.hpp"

namespace visual_slam::map
{
class MapStore;
}

namespace visual_slam::tracking
{

class Initialization
{
public:
  struct Params
  {
    /** Minimum left/right descriptor matches to accept the bootstrap pair. */
    int min_stereo_matches{10};
    /** Minimum surviving map points after depth filtering. */
    int min_initial_map_points{10};
    double min_depth_m{0.3};
    double max_depth_m{60.0};
    /** After depth clip: keep z in [median/ratio, median*ratio] (0 = off). */
    double median_span_ratio{6.0};
  };

  Initialization();
  explicit Initialization(const Params & params);

  bool tryStereoFirstKeyframe(
    const std::vector<visual_slam::map::MapPoint> & stereo_map_points,
    const std::vector<cv::KeyPoint> & keypoints_left, const cv::Mat & descriptors_left,
    visual_slam::map::MapStore & map_db, size_t keyframe_id, double stamp_sec,
    const Eigen::Isometry3d & first_keyframe_pose,
    std::vector<visual_slam::map::MapPoint> & accepted_points_out);

  void updateStereoGeometry(const cv::Mat & P_left_34, const cv::Mat & P_right_34, const cv::Size & image_size);

  cv::Rect overlapRoi() const;

  Eigen::Isometry3d rightCameraPoseInLeft() const;

  bool isInitialized() const;

  void reset();

  std::string lastStage() const;

private:
  bool initialized_{false};
  std::string last_stage_{"startup"};
  int min_stereo_matches_{10};
  int min_initial_map_points_{10};
  double init_min_depth_m_{0.3};
  double init_max_depth_m_{60.0};
  double init_median_span_ratio_{6.0};
  cv::Rect overlap_roi_;
  Eigen::Isometry3d right_camera_pose_in_left_{Eigen::Isometry3d::Identity()};
};

}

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
