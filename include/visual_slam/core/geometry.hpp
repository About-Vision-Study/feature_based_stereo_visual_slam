#pragma once

#include <algorithm>
#include <cmath>
#include <optional>
#include <vector>

#include <Eigen/Dense>
#include <opencv2/core.hpp>

namespace visual_slam
{

/** Rotation taking optical axes (x right, y down, z forward) to body axes (x forward, y left, z up). */
inline Eigen::Isometry3d opticalInBody()
{
  Eigen::Isometry3d pose = Eigen::Isometry3d::Identity();
  pose.linear() << 0.0, 0.0, 1.0, -1.0, 0.0, 0.0, 0.0, -1.0, 0.0;
  return pose;
}

inline Eigen::Vector3d bodyToOptical(const Eigen::Vector3d & point)
{
  return {-point.y(), -point.z(), point.x()};
}

inline Eigen::Vector3d opticalToBody(const Eigen::Vector3d & point)
{
  return {point.z(), -point.x(), -point.y()};
}

inline bool isFinite(const Eigen::Isometry3d & pose)
{
  return pose.matrix().allFinite();
}

inline double rotationAngleDeg(const Eigen::Matrix3d & rotation)
{
  return std::acos(std::clamp((rotation.trace() - 1.0) * 0.5, -1.0, 1.0)) * 180.0 / M_PI;
}

inline bool isValidProjection(const cv::Mat & projection)
{
  return projection.rows == 3 && projection.cols == 4 && projection.type() == CV_64F;
}

struct PinholeCamera
{
  double fx{0.0};
  double fy{0.0};
  double cx{0.0};
  double cy{0.0};

  bool valid() const
  {
    return std::isfinite(fx) && std::isfinite(fy) && fx > 1e-9 && fy > 1e-9;
  }

  cv::Mat matrix() const
  {
    return (cv::Mat_<double>(3, 3) << fx, 0.0, cx, 0.0, fy, cy, 0.0, 0.0, 1.0);
  }

  /** Pixel of a point given in the camera body frame; empty when it is behind the camera. */
  std::optional<Eigen::Vector2d> project(const Eigen::Vector3d & point_body) const
  {
    const Eigen::Vector3d point = bodyToOptical(point_body);
    if(!point.allFinite() || point.z() <= 1e-6)
    {
      return std::nullopt;
    }
    return Eigen::Vector2d(fx * point.x() / point.z() + cx, fy * point.y() / point.z() + cy);
  }

  /** Same as project(), but also empty when the pixel falls outside the image. */
  std::optional<cv::Point2f> projectInside(const Eigen::Vector3d & point_body, const cv::Size & image_size) const
  {
    const auto pixel = project(point_body);
    if(!pixel || pixel->x() < 0.0 || pixel->y() < 0.0 || pixel->x() >= image_size.width || pixel->y() >= image_size.height)
    {
      return std::nullopt;
    }
    return cv::Point2f(static_cast<float>(pixel->x()), static_cast<float>(pixel->y()));
  }
};

/** Rectified stereo pair described by its two 3x4 projection matrices. */
struct StereoCamera
{
  PinholeCamera left;
  double cx_right{0.0};
  double cy_right{0.0};
  /** fx * baseline. The camera frame is the left camera, so only the difference of the two translations matters. */
  double tx_delta{0.0};

  static StereoCamera fromProjections(const cv::Mat & P_left, const cv::Mat & P_right)
  {
    StereoCamera camera;
    if(!isValidProjection(P_left) || !isValidProjection(P_right))
    {
      return camera;
    }
    camera.left = {P_left.at<double>(0, 0), P_left.at<double>(1, 1), P_left.at<double>(0, 2), P_left.at<double>(1, 2)};
    camera.cx_right = P_right.at<double>(0, 2);
    camera.cy_right = P_right.at<double>(1, 2);
    camera.tx_delta = P_left.at<double>(0, 3) - P_right.at<double>(0, 3);
    return camera;
  }

  bool valid() const
  {
    return left.valid() && std::abs(tx_delta) > 1e-9;
  }

  /** Body-frame point from a left pixel and the matching right column; empty for non-positive depth. */
  std::optional<Eigen::Vector3d> triangulate(double u_left, double v_left, double u_right) const
  {
    const double disparity = (u_left - left.cx) - (u_right - cx_right);
    const double depth = tx_delta / disparity;
    if(std::abs(disparity) <= 1e-6 || !std::isfinite(depth) || depth <= 1e-6)
    {
      return std::nullopt;
    }
    return opticalToBody({(u_left - left.cx) * depth / left.fx, (v_left - left.cy) * depth / left.fy, depth});
  }

  /** (u_left, v_left, u_right) of a point given in the optical frame of the left camera (z must be positive). */
  Eigen::Vector3d projectOptical(const Eigen::Vector3d & point) const
  {
    const double u_centered = left.fx * point.x() / point.z();
    return {u_centered + left.cx, left.fy * point.y() / point.z() + left.cy, u_centered + cx_right - tx_delta / point.z()};
  }

  /** Derivative of projectOptical(). */
  Eigen::Matrix3d projectionJacobian(const Eigen::Vector3d & point) const
  {
    const double inv_z = 1.0 / point.z();
    const double x = left.fx * point.x() * inv_z * inv_z;
    const double y = left.fy * point.y() * inv_z * inv_z;
    Eigen::Matrix3d J;
    J << left.fx * inv_z, 0.0, -x, 0.0, left.fy * inv_z, -y, left.fx * inv_z, 0.0, -x + tx_delta * inv_z * inv_z;
    return J;
  }
};

/** Stereo pair mounted on the rig. The body frame of the rig is the one of the left camera of the first pair. */
struct RigCamera
{
  StereoCamera stereo;
  /** Optical frame of the left camera <- IMU. */
  Eigen::Isometry3d optical_from_imu{Eigen::Isometry3d::Identity()};
  /** Body frame of this left camera <- body frame of the rig. */
  Eigen::Isometry3d from_body{Eigen::Isometry3d::Identity()};
};

using CameraRig = std::vector<RigCamera>;

}  // namespace visual_slam
