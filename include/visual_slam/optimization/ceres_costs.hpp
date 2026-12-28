#pragma once

/** Ceres building blocks with hand-written Evaluate() Jacobians (no AutoDiff). */

#include <array>

#include <Eigen/Dense>
#include <ceres/manifold.h>
#include <ceres/sized_cost_function.h>

#include "visual_slam/core/geometry.hpp"

namespace visual_slam
{

/** Camera-to-world pose parameter block: [qx qy qz qw tx ty tz]. */
using PoseBlock = std::array<double, 7>;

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

/** r = (R * p_camera + t - p_world) / sigma. */
class PointAlignmentCost final : public ceres::SizedCostFunction<3, 7>
{
public:
  PointAlignmentCost(const Eigen::Vector3d & point_camera, const Eigen::Vector3d & point_world, double sigma_m);
  bool Evaluate(double const * const * parameters, double * residuals, double ** jacobians) const override;

private:
  Eigen::Vector3d point_camera_;
  Eigen::Vector3d point_world_;
  double weight_;
};

/** r = (pinhole(R^T * (p_world - t)) - pixel) / sigma, with the pose in optical axes. */
class ReprojectionCost final : public ceres::SizedCostFunction<2, 7, 3>
{
public:
  ReprojectionCost(const Eigen::Vector2d & pixel, const PinholeCamera & camera, double sigma_px);
  bool Evaluate(double const * const * parameters, double * residuals, double ** jacobians) const override;

private:
  Eigen::Vector2d pixel_;
  PinholeCamera camera_;
  double weight_;
};

/** r = (p - p_prior) / sigma. */
class PointPriorCost final : public ceres::SizedCostFunction<3, 3>
{
public:
  PointPriorCost(const Eigen::Vector3d & prior, double sigma_m);
  bool Evaluate(double const * const * parameters, double * residuals, double ** jacobians) const override;

private:
  Eigen::Vector3d prior_;
  double weight_;
};

/** r = Log(R_prior^T * R) / sigma. */
class RotationPriorCost final : public ceres::SizedCostFunction<3, 7>
{
public:
  RotationPriorCost(const Eigen::Matrix3d & prior, double sigma_rad);
  bool Evaluate(double const * const * parameters, double * residuals, double ** jacobians) const override;

private:
  Eigen::Quaterniond prior_;
  double weight_;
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
