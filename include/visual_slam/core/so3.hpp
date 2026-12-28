#pragma once

#include <cmath>

#include <Eigen/Dense>

namespace visual_slam
{

inline Eigen::Matrix3d skew(const Eigen::Vector3d & v)
{
  Eigen::Matrix3d m;
  m << 0.0, -v.z(), v.y(), v.z(), 0.0, -v.x(), -v.y(), v.x(), 0.0;
  return m;
}

inline Eigen::Quaterniond expMap(const Eigen::Vector3d & theta)
{
  const double angle = theta.norm();
  const double half_sinc = angle < 1e-8 ? 0.5 : std::sin(0.5 * angle) / angle;
  const Eigen::Vector3d imaginary = half_sinc * theta;
  return Eigen::Quaterniond(std::cos(0.5 * angle), imaginary.x(), imaginary.y(), imaginary.z());
}

inline Eigen::Vector3d logMap(const Eigen::Quaterniond & q)
{
  const Eigen::AngleAxisd angle_axis(q);
  return angle_axis.angle() * angle_axis.axis();
}

/** Exp(phi + delta) = Exp(phi) * Exp(J * delta). */
inline Eigen::Matrix3d rightJacobian(const Eigen::Vector3d & phi)
{
  const double angle_sq = phi.squaredNorm();
  const double angle = std::sqrt(angle_sq);
  const bool small = angle < 1e-4;
  const double a = small ? 0.5 : (1.0 - std::cos(angle)) / angle_sq;
  const double b = small ? 1.0 / 6.0 : (angle - std::sin(angle)) / (angle_sq * angle);
  const Eigen::Matrix3d phi_hat = skew(phi);
  return Eigen::Matrix3d::Identity() - a * phi_hat + b * phi_hat * phi_hat;
}

/** d Log(R * Exp(delta)) / d delta at phi = Log(R). */
inline Eigen::Matrix3d rightJacobianInverse(const Eigen::Vector3d & phi)
{
  const double angle = phi.norm();
  const double coefficient = angle < 1e-4 ? 1.0 / 12.0 : 1.0 / (angle * angle) - 1.0 / (2.0 * angle * std::tan(0.5 * angle));
  const Eigen::Matrix3d phi_hat = skew(phi);
  return Eigen::Matrix3d::Identity() + 0.5 * phi_hat + coefficient * phi_hat * phi_hat;
}

/** Orthonormal basis of the plane perpendicular to gravity: the tangent space of its direction. */
inline Eigen::Matrix<double, 3, 2> gravityBasis(const Eigen::Vector3d & gravity)
{
  const Eigen::Vector3d direction = gravity.normalized();
  const Eigen::Vector3d helper = std::abs(direction.x()) < 0.7 ? Eigen::Vector3d::UnitX() : Eigen::Vector3d::UnitY();
  Eigen::Matrix<double, 3, 2> B;
  B.col(0) = direction.cross(helper).normalized();
  B.col(1) = direction.cross(B.col(0));
  return B;
}

}  // namespace visual_slam
