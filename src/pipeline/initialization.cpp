#include "visual_slam/pipeline/initialization.hpp"

#include <algorithm>
#include <cmath>

#include "visual_slam/core/interfaces/map_store.hpp"
#include "visual_slam/core/keyframe.hpp"
#include "visual_slam/pipeline/initialization_utils.hpp"

namespace visual_slam::tracking
{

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

void Initialization::updateStereoGeometry(
  const cv::Mat & P_left_34, const cv::Mat & P_right_34, const cv::Size & image_size)
{
  overlap_roi_ = cv::Rect(0, 0, std::max(0, image_size.width), std::max(0, image_size.height));
  right_camera_pose_in_left_ = Eigen::Isometry3d::Identity();

  if (
    P_left_34.empty() || P_right_34.empty() || P_left_34.rows != 3 || P_left_34.cols != 4 ||
    P_right_34.rows != 3 || P_right_34.cols != 4 || P_left_34.type() != CV_64F || P_right_34.type() != CV_64F ||
    image_size.empty())
  {
    return;
  }

  const double fx_left = P_left_34.at<double>(0, 0);
  const double cx_left = P_left_34.at<double>(0, 2);
  const double cx_right = P_right_34.at<double>(0, 2);
  if (std::abs(fx_left) <= 1e-9)
  {
    return;
  }

  const double right_center_x_in_left = -P_right_34.at<double>(0, 3) / fx_left;
  right_camera_pose_in_left_.translation().x() = -right_center_x_in_left;

  const double principal_shift = cx_left - cx_right;
  const int x0 = std::max(0, static_cast<int>(std::ceil(principal_shift)));
  const int x1 = std::min(image_size.width, image_size.width + static_cast<int>(std::floor(principal_shift)));
  if (x1 > x0)
  {
    overlap_roi_ = cv::Rect(x0, 0, x1 - x0, image_size.height);
  }
}

bool Initialization::tryStereoFirstKeyframe(
  const std::vector<visual_slam::map::MapPoint> & stereo_map_points,
  const std::vector<cv::KeyPoint> & keypoints_left, const cv::Mat & descriptors_left,
  visual_slam::map::IMapStore & map_db, size_t keyframe_id, double stamp_sec,
  const Eigen::Isometry3d & first_keyframe_pose,
  std::vector<visual_slam::map::MapPoint> & accepted_points_out)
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

  std::vector<visual_slam::map::MapPoint> accepted_points =
    util::initialization::filterDepthOutliers(
    stereo_map_points, init_min_depth_m_, init_max_depth_m_, init_median_span_ratio_);
  if (accepted_points.size() < static_cast<size_t>(min_initial_map_points_))
  {
    last_stage_ = "not_enough_initial_map_points";
    return false;
  }

  map_db.addKeyframe(
    visual_slam::map::Keyframe(
      keyframe_id, stamp_sec, first_keyframe_pose, keypoints_left, descriptors_left));
  map_db.addMapPoints(accepted_points);
  initialized_ = true;
  last_stage_ = "initialized";
  accepted_points_out = std::move(accepted_points);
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

cv::Rect Initialization::overlapRoi() const
{
  return overlap_roi_;
}

Eigen::Isometry3d Initialization::rightCameraPoseInLeft() const
{
  return right_camera_pose_in_left_;
}

}
