#pragma once

/** Ceres building blocks with hand-written Evaluate() Jacobians (no AutoDiff). */

#include <array>

#include <Eigen/Dense>
#include <ceres/manifold.h>
#include <ceres/sized_cost_function.h>

#include "visual_slam/core/geometry.hpp"
#include "visual_slam/interfaces/vio_optimizer.hpp"

namespace visual_slam
{

/** Body-to-world pose parameter block: [qx qy qz qw tx ty tz]. */
using PoseBlock = std::array<double, 7>;

/** [velocity gyro_bias accel_bias]. */
using MotionBlock = std::array<double, 9>;

PoseBlock toPoseBlock(const Eigen::Isometry3d & pose);
Eigen::Isometry3d toIsometry(const PoseBlock & block);

/**
 * Pose update: q <- q * Exp(dtheta), t <- t + dt.
 * PlusJacobian is [I6; 0], so every pose cost writes d(residual)/d[dtheta dt] into its first 6 columns and zeros the 7th.
 */
class PoseManifold final : public ceres::Manifold
{
public:
  int AmbientSize() const override;
  int TangentSize() const override;
  bool Plus(const double * x, const double * delta, double * x_plus_delta) const override;
  bool PlusJacobian(const double * x, double * jacobian) const override;
  bool Minus(const double * y, const double * x, double * y_minus_x) const override;
  bool MinusJacobian(const double * x, double * jacobian) const override;
};

/** Direction of gravity (tangent size 2); its magnitude never changes. */
class GravityManifold final : public ceres::Manifold
{
public:
  int AmbientSize() const override;
  int TangentSize() const override;
  bool Plus(const double * x, const double * delta, double * x_plus_delta) const override;
  bool PlusJacobian(const double * x, double * jacobian) const override;
  bool Minus(const double * y, const double * x, double * y_minus_x) const override;
  bool MinusJacobian(const double * x, double * jacobian) const override;
};

/** r = residual + jacobian * (x - x0) over [pose_0 motion_0 pose_1 motion_1 ... gravity], see VioPrior. */
class VioPriorCost final : public ceres::CostFunction
{
public:
  explicit VioPriorCost(const VioPrior & prior);
  bool Evaluate(double const * const * parameters, double * residuals, double ** jacobians) const override;

private:
  VioPrior prior_;
};

/**
 * Preintegrated IMU between two frames, over pose_i, motion_i, pose_j, motion_j and gravity.
 * Whitened [rotation, velocity, position, gyro bias walk, accel bias walk].
 */
class ImuCost final : public ceres::SizedCostFunction<15, 7, 9, 7, 9, 3>
{
public:
  ImuCost(const ImuPreintegration & imu, const ImuNoise & noise);
  bool Evaluate(double const * const * parameters, double * residuals, double ** jacobians) const override;

private:
  ImuPreintegration imu_;
  Eigen::Matrix<double, 9, 9> sqrt_information_;
  double gyro_bias_weight_;
  double accel_bias_weight_;
};

/** r = (stereo_projection(T_optical_imu * T_world_imu^-1 * p_world) - pixel) / sigma; the right column only with a stereo match. */
class StereoReprojectionCost final : public ceres::SizedCostFunction<3, 7, 3>
{
public:
  StereoReprojectionCost(const Observation & observation, const StereoCamera & camera, const Eigen::Isometry3d & optical_from_imu);
  bool Evaluate(double const * const * parameters, double * residuals, double ** jacobians) const override;

private:
  Eigen::Vector3d pixel_;
  Eigen::Vector3d weight_;
  StereoCamera camera_;
  Eigen::Isometry3d optical_from_imu_;
};

/** r = [Log(R_ij^T * R_i^T * R_j) / sigma_rot ; (R_i^T * (t_j - t_i) - t_ij) / sigma_trans]. */
class RelativePoseCost final : public ceres::SizedCostFunction<6, 7, 7>
{
public:
  RelativePoseCost(const Eigen::Isometry3d & relative_pose, double sigma_rad, double sigma_m);
  bool Evaluate(double const * const * parameters, double * residuals, double ** jacobians) const override;

private:
  Eigen::Quaterniond rotation_;
  Eigen::Vector3d translation_;
  double rotation_weight_;
  double translation_weight_;
};

}  // namespace visual_slam
