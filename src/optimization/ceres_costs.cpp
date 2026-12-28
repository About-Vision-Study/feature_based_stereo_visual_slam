#include "visual_slam/optimization/ceres_costs.hpp"

#include <algorithm>
#include <cmath>

namespace visual_slam
{

namespace
{

using PoseJacobian2 = Eigen::Matrix<double, 2, 7, Eigen::RowMajor>;
using PoseJacobian3 = Eigen::Matrix<double, 3, 7, Eigen::RowMajor>;
using PoseJacobian6 = Eigen::Matrix<double, 6, 7, Eigen::RowMajor>;
using Matrix23 = Eigen::Matrix<double, 2, 3, Eigen::RowMajor>;
using Matrix33 = Eigen::Matrix<double, 3, 3, Eigen::RowMajor>;

Eigen::Map<const Eigen::Quaterniond> rotationOf(const double * pose)
{
  return Eigen::Map<const Eigen::Quaterniond>(pose);
}

Eigen::Map<const Eigen::Vector3d> translationOf(const double * pose)
{
  return Eigen::Map<const Eigen::Vector3d>(pose + 4);
}

Eigen::Matrix3d skew(const Eigen::Vector3d & v)
{
  Eigen::Matrix3d m;
  m << 0.0, -v.z(), v.y(), v.z(), 0.0, -v.x(), -v.y(), v.x(), 0.0;
  return m;
}

Eigen::Quaterniond expMap(const Eigen::Vector3d & theta)
{
  const double angle = theta.norm();
  const double half_sinc = angle < 1e-8 ? 0.5 : std::sin(0.5 * angle) / angle;
  const Eigen::Vector3d imaginary = half_sinc * theta;
  return Eigen::Quaterniond(std::cos(0.5 * angle), imaginary.x(), imaginary.y(), imaginary.z());
}

Eigen::Vector3d logMap(const Eigen::Quaterniond & q)
{
  const Eigen::AngleAxisd angle_axis(q);
  return angle_axis.angle() * angle_axis.axis();
}

/** d Log(R * Exp(delta)) / d delta at phi = Log(R). */
Eigen::Matrix3d rightJacobianInverse(const Eigen::Vector3d & phi)
{
  const double angle = phi.norm();
  const double coefficient = angle < 1e-4 ? 1.0 / 12.0 : 1.0 / (angle * angle) - 1.0 / (2.0 * angle * std::tan(0.5 * angle));
  const Eigen::Matrix3d phi_hat = skew(phi);
  return Eigen::Matrix3d::Identity() + 0.5 * phi_hat + coefficient * phi_hat * phi_hat;
}

}  // namespace

PoseBlock toPoseBlock(const Eigen::Isometry3d & pose)
{
  PoseBlock block;
  Eigen::Map<Eigen::Quaterniond>(block.data()) = Eigen::Quaterniond(pose.linear()).normalized();
  Eigen::Map<Eigen::Vector3d>(block.data() + 4) = pose.translation();
  return block;
}

Eigen::Isometry3d toIsometry(const PoseBlock & block)
{
  Eigen::Isometry3d pose = Eigen::Isometry3d::Identity();
  pose.linear() = rotationOf(block.data()).normalized().toRotationMatrix();
  pose.translation() = translationOf(block.data());
  return pose;
}

int PoseManifold::AmbientSize() const
{
  return 7;
}

int PoseManifold::TangentSize() const
{
  return 6;
}

bool PoseManifold::Plus(const double * x, const double * delta, double * x_plus_delta) const
{
  Eigen::Map<Eigen::Quaterniond>(x_plus_delta).coeffs() = (rotationOf(x) * expMap(Eigen::Map<const Eigen::Vector3d>(delta))).normalized().coeffs();
  Eigen::Map<Eigen::Vector3d>(x_plus_delta + 4) = translationOf(x) + Eigen::Map<const Eigen::Vector3d>(delta + 3);
  return true;
}

bool PoseManifold::PlusJacobian(const double *, double * jacobian) const
{
  Eigen::Map<Eigen::Matrix<double, 7, 6, Eigen::RowMajor>>(jacobian).setIdentity();
  return true;
}

bool PoseManifold::Minus(const double * y, const double * x, double * y_minus_x) const
{
  Eigen::Map<Eigen::Matrix<double, 6, 1>> delta(y_minus_x);
  delta << logMap(rotationOf(x).conjugate() * rotationOf(y)), translationOf(y) - translationOf(x);
  return true;
}

bool PoseManifold::MinusJacobian(const double *, double * jacobian) const
{
  Eigen::Map<Eigen::Matrix<double, 6, 7, Eigen::RowMajor>>(jacobian).setIdentity();
  return true;
}

PointAlignmentCost::PointAlignmentCost(const Eigen::Vector3d & point_camera, const Eigen::Vector3d & point_world, double sigma_m)
: point_camera_(point_camera),
  point_world_(point_world),
  weight_(1.0 / sigma_m)
{}

bool PointAlignmentCost::Evaluate(double const * const * parameters, double * residuals, double ** jacobians) const
{
  const Eigen::Matrix3d R = rotationOf(parameters[0]).toRotationMatrix();
  Eigen::Map<Eigen::Vector3d> r(residuals);
  r = weight_ * (R * point_camera_ + translationOf(parameters[0]) - point_world_);

  if(jacobians != nullptr && jacobians[0] != nullptr)
  {
    Eigen::Map<PoseJacobian3> J(jacobians[0]);
    J.leftCols<3>() = -weight_ * R * skew(point_camera_);
    J.middleCols<3>(3) = weight_ * Eigen::Matrix3d::Identity();
    J.col(6).setZero();
  }
  return true;
}

ReprojectionCost::ReprojectionCost(const Eigen::Vector2d & pixel, const PinholeCamera & camera, double sigma_px)
: pixel_(pixel),
  camera_(camera),
  weight_(1.0 / sigma_px)
{}

bool ReprojectionCost::Evaluate(double const * const * parameters, double * residuals, double ** jacobians) const
{
  const Eigen::Matrix3d R_transpose = rotationOf(parameters[0]).conjugate().toRotationMatrix();
  const Eigen::Vector3d p = R_transpose * (Eigen::Map<const Eigen::Vector3d>(parameters[1]) - translationOf(parameters[0]));
  Eigen::Map<Eigen::Vector2d> r(residuals);

  // Behind the camera: large residual with zero gradient, so the robust kernel mutes it instead of steering the solve.
  const bool in_front = p.z() > 1e-6;
  Matrix23 d_pixel_d_point = Matrix23::Zero();
  if(in_front)
  {
    const double inv_z = 1.0 / p.z();
    const double x = p.x() * inv_z;
    const double y = p.y() * inv_z;
    r = weight_ * (Eigen::Vector2d(camera_.fx * x + camera_.cx, camera_.fy * y + camera_.cy) - pixel_);
    d_pixel_d_point << camera_.fx * inv_z, 0.0, -camera_.fx * x * inv_z, 0.0, camera_.fy * inv_z, -camera_.fy * y * inv_z;
    d_pixel_d_point *= weight_;
  }
  else
  {
    r.setConstant(1.0e3 * weight_);
  }

  if(jacobians == nullptr)
  {
    return true;
  }
  if(jacobians[0] != nullptr)
  {
    Eigen::Map<PoseJacobian2> J(jacobians[0]);
    J.leftCols<3>() = d_pixel_d_point * skew(p);
    J.middleCols<3>(3) = -d_pixel_d_point * R_transpose;
    J.col(6).setZero();
  }
  if(jacobians[1] != nullptr)
  {
    Eigen::Map<Matrix23> J(jacobians[1]);
    J = d_pixel_d_point * R_transpose;
  }
  return true;
}

PointPriorCost::PointPriorCost(const Eigen::Vector3d & prior, double sigma_m)
: prior_(prior),
  weight_(1.0 / sigma_m)
{}

bool PointPriorCost::Evaluate(double const * const * parameters, double * residuals, double ** jacobians) const
{
  Eigen::Map<Eigen::Vector3d> r(residuals);
  r = weight_ * (Eigen::Map<const Eigen::Vector3d>(parameters[0]) - prior_);
  if(jacobians != nullptr && jacobians[0] != nullptr)
  {
    Eigen::Map<Matrix33> J(jacobians[0]);
    J = weight_ * Eigen::Matrix3d::Identity();
  }
  return true;
}

RotationPriorCost::RotationPriorCost(const Eigen::Matrix3d & prior, double sigma_rad)
: prior_(prior),
  weight_(1.0 / sigma_rad)
{}

bool RotationPriorCost::Evaluate(double const * const * parameters, double * residuals, double ** jacobians) const
{
  const Eigen::Vector3d phi = logMap(prior_.conjugate() * rotationOf(parameters[0]));
  Eigen::Map<Eigen::Vector3d> r(residuals);
  r = weight_ * phi;
  if(jacobians != nullptr && jacobians[0] != nullptr)
  {
    Eigen::Map<PoseJacobian3> J(jacobians[0]);
    J.setZero();
    J.leftCols<3>() = weight_ * rightJacobianInverse(phi);
  }
  return true;
}

RelativePoseCost::RelativePoseCost(const Eigen::Isometry3d & relative_pose, double sigma_rad, double sigma_m)
: rotation_(relative_pose.linear()),
  translation_(relative_pose.translation()),
  rotation_weight_(1.0 / sigma_rad),
  translation_weight_(1.0 / sigma_m)
{}

bool RelativePoseCost::Evaluate(double const * const * parameters, double * residuals, double ** jacobians) const
{
  const auto q_i = rotationOf(parameters[0]);
  const auto q_j = rotationOf(parameters[1]);
  const Eigen::Quaterniond q_ij = q_i.conjugate() * q_j;
  const Eigen::Matrix3d R_i_transpose = q_i.conjugate().toRotationMatrix();
  const Eigen::Vector3d t_ij = R_i_transpose * (translationOf(parameters[1]) - translationOf(parameters[0]));
  const Eigen::Vector3d phi = logMap(rotation_.conjugate() * q_ij);

  Eigen::Map<Eigen::Matrix<double, 6, 1>> r(residuals);
  r.head<3>() = rotation_weight_ * phi;
  r.tail<3>() = translation_weight_ * (t_ij - translation_);

  if(jacobians == nullptr)
  {
    return true;
  }
  const Eigen::Matrix3d J_log = rotation_weight_ * rightJacobianInverse(phi);
  if(jacobians[0] != nullptr)
  {
    Eigen::Map<PoseJacobian6> J(jacobians[0]);
    J.setZero();
    J.block<3, 3>(0, 0) = -J_log * q_ij.conjugate().toRotationMatrix();
    J.block<3, 3>(3, 0) = translation_weight_ * skew(t_ij);
    J.block<3, 3>(3, 3) = -translation_weight_ * R_i_transpose;
  }
  if(jacobians[1] != nullptr)
  {
    Eigen::Map<PoseJacobian6> J(jacobians[1]);
    J.setZero();
    J.block<3, 3>(0, 0) = J_log;
    J.block<3, 3>(3, 3) = translation_weight_ * R_i_transpose;
  }
  return true;
}

}  // namespace visual_slam
