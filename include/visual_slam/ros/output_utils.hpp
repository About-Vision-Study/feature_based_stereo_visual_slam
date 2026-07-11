#pragma once

#include <cmath>

#include <Eigen/Dense>
#include <opencv2/core.hpp>
#include <tf2/LinearMath/Matrix3x3.h>
#include <tf2/LinearMath/Quaternion.h>

#include "visual_slam/core/types.hpp"
#include "visual_slam/modules/camera/calibration_utils.hpp"

namespace visual_slam::util::ros_node
{

inline constexpr size_t kMaxProjectedPoints = 1200;
inline constexpr double kNearestFeatureGatePx = 8.0;
inline constexpr int kMaxDrawnPairs = 200;
inline constexpr int kProjectionLegendY = 50;

inline tf2::Quaternion cameraOpticalRotationInBase()
{
  tf2::Matrix3x3 rotation(0.0, 0.0, 1.0, -1.0, 0.0, 0.0, 0.0, -1.0, 0.0);
  tf2::Quaternion quaternion;
  rotation.getRotation(quaternion);
  quaternion.normalize();
  return quaternion;
}

inline Eigen::Vector3d mapToOptical(const Eigen::Vector3d & point_map_frame)
{
  return Eigen::Vector3d(
    -point_map_frame.y(), -point_map_frame.z(),
    point_map_frame.x());
}

inline bool projectMapPointToPixel(
  const map::MapPoint & point, const Eigen::Isometry3d & pose_world_to_camera,
  const cv::Mat & projection, const cv::Size & image_size, cv::Point2f & pixel)
{
  if (!util::calibration::validProjectionMatrix(projection) || image_size.empty()) {
    return false;
  }

  const Eigen::Vector3d point_camera_body =
    pose_world_to_camera * point.position;
  const Eigen::Vector3d point_camera_optical = mapToOptical(point_camera_body);
  if (!point_camera_optical.allFinite() || point_camera_optical.z() <= 1e-6) {
    return false;
  }

  const double fx = projection.at<double>(0, 0);
  const double fy = projection.at<double>(1, 1);
  const double cx = projection.at<double>(0, 2);
  const double cy = projection.at<double>(1, 2);
  const double u =
    fx * point_camera_optical.x() / point_camera_optical.z() + cx;
  const double v =
    fy * point_camera_optical.y() / point_camera_optical.z() + cy;
  if (!std::isfinite(u) || !std::isfinite(v) || u < 0.0 || v < 0.0 ||
    u >= image_size.width || v >= image_size.height)
  {
    return false;
  }

  pixel = cv::Point2f(static_cast<float>(u), static_cast<float>(v));
  return true;
}

}  // namespace visual_slam::util::ros_node
