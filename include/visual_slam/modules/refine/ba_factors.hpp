#pragma once

#include <cmath>
#include <cstdint>
#include <limits>
#include <vector>

#include <Eigen/Dense>
#include <gtsam/base/numericalDerivative.h>
#include <gtsam/geometry/Pose3.h>
#include <gtsam/nonlinear/NonlinearFactor.h>
#include <opencv2/core.hpp>
#include <rclcpp/logging.hpp>

#include "visual_slam/core/types.hpp"

namespace visual_slam::util::pose_optimization
{

inline constexpr double kProjectionGatePx = 50.0;
inline constexpr double kMaxDescriptorDistance = 70.0;
inline constexpr double kDescriptorRatio = 0.85;
inline constexpr int kProjectionDescriptorKnn = 8;
inline constexpr double kGtsamReprojectionSigmaPx = 2.0;
inline constexpr double kGtsamHuberK = 4.0;

struct ProjectionCandidate
{
  size_t map_point_index{0};
  int feature_index{-1};
  int descriptor_distance{0};
  int second_descriptor_distance{std::numeric_limits<int>::max()};
  double reprojection_distance_px{0.0};
  double score{0.0};
};

struct Point3dCandidate
{
  size_t map_point_index{0};
  size_t stereo_point_index{0};
  int descriptor_distance{0};
  int second_descriptor_distance{std::numeric_limits<int>::max()};
  double spatial_distance_m{0.0};
  double score{0.0};
};

inline rclcpp::Logger logger()
{
  return rclcpp::get_logger("visual_slam.pose_optimization");
}

inline Eigen::Matrix3d opticalToMapRotation()
{
  Eigen::Matrix3d rotation;
  rotation << 0.0, 0.0, 1.0, -1.0, 0.0, 0.0, 0.0, -1.0, 0.0;
  return rotation;
}

inline Eigen::Vector3d mapToOptical(const Eigen::Vector3d & point_map_frame)
{
  return opticalToMapRotation().transpose() * point_map_frame;
}

inline gtsam::Pose3 eigenIsometryToPose3(const Eigen::Isometry3d & transform)
{
  return gtsam::Pose3(
    gtsam::Rot3(transform.linear()),
    gtsam::Point3(transform.translation()));
}

inline Eigen::Isometry3d pose3ToEigenIsometry(const gtsam::Pose3 & pose)
{
  Eigen::Isometry3d transform = Eigen::Isometry3d::Identity();
  transform.linear() = pose.rotation().matrix();
  transform.translation() = pose.translation();
  return transform;
}

inline gtsam::Pose3
opticalCameraPoseInWorld(const Eigen::Isometry3d & pose_world_to_cam_body)
{
  Eigen::Isometry3d pose_optical_to_body = Eigen::Isometry3d::Identity();
  pose_optical_to_body.linear() = opticalToMapRotation();

  const Eigen::Isometry3d pose_cam_body_to_world =
    pose_world_to_cam_body.inverse();
  const Eigen::Isometry3d pose_optical_to_world =
    pose_cam_body_to_world * pose_optical_to_body;
  return eigenIsometryToPose3(pose_optical_to_world);
}

inline Eigen::Isometry3d worldToCameraBodyPoseFromOpticalPoseInWorld(
  const gtsam::Pose3 & pose_optical_to_world)
{
  Eigen::Isometry3d pose_optical_to_body = Eigen::Isometry3d::Identity();
  pose_optical_to_body.linear() = opticalToMapRotation();

  const Eigen::Isometry3d pose_cam_body_to_world =
    pose3ToEigenIsometry(pose_optical_to_world) *
    pose_optical_to_body.inverse();
  return pose_cam_body_to_world.inverse();
}

inline cv::Mat
mapPointDescriptorsMat(const std::vector<map::MapPoint> & map_points)
{
  cv::Mat descriptors(static_cast<int>(map_points.size()), 32, CV_8U);
  for (size_t row = 0; row < map_points.size(); ++row) {
    for (size_t col = 0; col < map_points[row].descriptor.size(); ++col) {
      descriptors.at<uint8_t>(static_cast<int>(row), static_cast<int>(col)) =
        map_points[row].descriptor[col];
    }
  }
  return descriptors;
}

class PointToPointFactor
  : public gtsam::NoiseModelFactor1<gtsam::Pose3>
{
public:
  PointToPointFactor(
    gtsam::Key pose_key,
    const Eigen::Vector3d & point_camera,
    const Eigen::Vector3d & point_world,
    const gtsam::SharedNoiseModel & noise_model)
  : gtsam::NoiseModelFactor1<gtsam::Pose3>(noise_model, pose_key),
    point_camera_(point_camera.x(), point_camera.y(), point_camera.z()),
    point_world_(point_world.x(), point_world.y(), point_world.z()) {}

  gtsam::Vector evaluateError(
    const gtsam::Pose3 & pose_camera_to_world,
#if GTSAM_VERSION_MAJOR == 4 && GTSAM_VERSION_MINOR < 3
    boost::optional<gtsam::Matrix &> H = boost::none) const override
#else
    gtsam::OptionalMatrixType H = nullptr) const override
#endif
  {
    const auto error_function = [this](const gtsam::Pose3 & pose) {
        const gtsam::Point3 predicted = pose.transformFrom(point_camera_);
        return gtsam::Vector3(
          predicted.x() - point_world_.x(),
          predicted.y() - point_world_.y(),
          predicted.z() - point_world_.z());
      };

    if (H) {
      *H = gtsam::numericalDerivative11<gtsam::Vector3, gtsam::Pose3>(
        error_function, pose_camera_to_world);
    }
    return error_function(pose_camera_to_world);
  }

private:
  gtsam::Point3 point_camera_;
  gtsam::Point3 point_world_;
};

class FixedLandmarkProjectionFactor
  : public gtsam::NoiseModelFactor1<gtsam::Pose3>
{
public:
  FixedLandmarkProjectionFactor(
    gtsam::Key pose_key,
    const Eigen::Vector3d & point_world,
    const cv::Point2f & measured, double fx,
    double fy, double cx, double cy,
    const gtsam::SharedNoiseModel & noise_model)
  : gtsam::NoiseModelFactor1<gtsam::Pose3>(noise_model, pose_key),
    point_world_(point_world.x(), point_world.y(), point_world.z()),
    measured_(static_cast<double>(measured.x),
      static_cast<double>(measured.y)),
    fx_(fx), fy_(fy), cx_(cx), cy_(cy) {}

  gtsam::Vector evaluateError(
    const gtsam::Pose3 & pose_optical_to_world,
#if GTSAM_VERSION_MAJOR == 4 && GTSAM_VERSION_MINOR < 3
    boost::optional<gtsam::Matrix &> H = boost::none) const override
#else
    gtsam::OptionalMatrixType H = nullptr) const override
#endif
  {
    const auto error_function = [this](const gtsam::Pose3 & pose) {
        return projectError(pose);
      };

    if (H) {
      *H = gtsam::numericalDerivative11<gtsam::Vector2, gtsam::Pose3>(
        error_function, pose_optical_to_world);
    }
    return error_function(pose_optical_to_world);
  }

private:
  gtsam::Vector2 projectError(const gtsam::Pose3 & pose_optical_to_world) const
  {
    const gtsam::Point3 point_cam =
      pose_optical_to_world.transformTo(point_world_);
    const double z = point_cam.z();
    if (z <= 1e-6 || !std::isfinite(point_cam.x()) ||
      !std::isfinite(point_cam.y()) || !std::isfinite(z))
    {
      return gtsam::Vector2(1.0e3, 1.0e3);
    }

    const gtsam::Vector2 projected(fx_ * point_cam.x() / z + cx_,
      fy_ * point_cam.y() / z + cy_);
    return projected - measured_;
  }

  gtsam::Point3 point_world_;
  gtsam::Vector2 measured_;
  double fx_;
  double fy_;
  double cx_;
  double cy_;
};

// NOTE: joint pose+landmark projection factors use GTSAM's built-in
// GenericProjectionFactor<Pose3, Point3, Cal3_S2> (analytic Jacobians);
// only the fixed-landmark variant above needs a custom implementation.

} // namespace visual_slam::util::pose_optimization
