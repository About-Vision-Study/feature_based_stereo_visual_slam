#include "visual_slam/optimization/ceres_costs.hpp"

#include <algorithm>
#include <cmath>

#include "visual_slam/core/so3.hpp"

namespace visual_slam
{

namespace
{

using PoseJacobian3 = Eigen::Matrix<double, 3, 7, Eigen::RowMajor>;
using PoseJacobian6 = Eigen::Matrix<double, 6, 7, Eigen::RowMajor>;
using Matrix32 = Eigen::Matrix<double, 3, 2>;

template <int Rows, int Cols>
using RowMajorMap = Eigen::Map<Eigen::Matrix<double, Rows, Cols, Eigen::RowMajor>>;

Eigen::Map<const Eigen::Quaterniond> rotationOf(const double * pose)
{
  return Eigen::Map<const Eigen::Quaterniond>(pose);
}

Eigen::Map<const Eigen::Vector3d> translationOf(const double * pose)
{
  return Eigen::Map<const Eigen::Vector3d>(pose + 4);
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

int GravityManifold::AmbientSize() const
{
  return 3;
}

int GravityManifold::TangentSize() const
{
  return 2;
}

bool GravityManifold::Plus(const double * x, const double * delta, double * x_plus_delta) const
{
  const Eigen::Vector3d gravity = Eigen::Map<const Eigen::Vector3d>(x);
  const Eigen::Vector3d step = gravityBasis(gravity) * Eigen::Map<const Eigen::Vector2d>(delta);
  const double angle = step.norm();
  const double sinc = angle < 1e-8 ? 1.0 : std::sin(angle) / angle;
  const double magnitude = gravity.norm();
  Eigen::Map<Eigen::Vector3d> result(x_plus_delta);
  result = magnitude * (std::cos(angle) * gravity.normalized() + sinc * step).normalized();
  return true;
}

bool GravityManifold::PlusJacobian(const double * x, double * jacobian) const
{
  const Eigen::Vector3d gravity = Eigen::Map<const Eigen::Vector3d>(x);
  RowMajorMap<3, 2> J(jacobian);
  J = gravity.norm() * gravityBasis(gravity);
  return true;
}

bool GravityManifold::Minus(const double * y, const double * x, double * y_minus_x) const
{
  const Eigen::Vector3d gravity = Eigen::Map<const Eigen::Vector3d>(x);
  const Eigen::Vector3d target = Eigen::Map<const Eigen::Vector3d>(y).normalized();
  const Eigen::Vector2d tangent = gravityBasis(gravity).transpose() * target;
  const double sine = tangent.norm();
  const double angle = std::atan2(sine, gravity.normalized().dot(target));
  Eigen::Map<Eigen::Vector2d> delta(y_minus_x);
  delta = (sine < 1e-8 ? 1.0 : angle / sine) * tangent;
  return true;
}

bool GravityManifold::MinusJacobian(const double * x, double * jacobian) const
{
  const Eigen::Vector3d gravity = Eigen::Map<const Eigen::Vector3d>(x);
  RowMajorMap<2, 3> J(jacobian);
  J = gravityBasis(gravity).transpose() / gravity.norm();
  return true;
}

VioPriorCost::VioPriorCost(const VioPrior & prior)
: prior_(prior)
{
  set_num_residuals(static_cast<int>(prior_.residual.size()));
  for(size_t i = 0; i < prior_.states.size(); ++i)
  {
    mutable_parameter_block_sizes()->push_back(7);
    mutable_parameter_block_sizes()->push_back(9);
  }
  mutable_parameter_block_sizes()->push_back(3);
}

bool VioPriorCost::Evaluate(double const * const * parameters, double * residuals, double ** jacobians) const
{
  using DynamicMap = Eigen::Map<Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>>;
  const auto rows = prior_.residual.size();
  const auto gravity_column = prior_.jacobian.cols() - 2;
  Eigen::VectorXd error(prior_.jacobian.cols());
  for(size_t i = 0; i < prior_.states.size(); ++i)
  {
    const NavState & state = prior_.states[i];
    const auto column = static_cast<Eigen::Index>(15 * i);
    const double * pose = parameters[2 * i];
    const Eigen::Vector3d phi = logMap(Eigen::Quaterniond(state.pose.linear()).conjugate() * rotationOf(pose));
    const Eigen::Map<const Eigen::Matrix<double, 9, 1>> motion(parameters[2 * i + 1]);
    error.segment<15>(column) << phi, translationOf(pose) - state.pose.translation(), motion.head<3>() - state.velocity, motion.segment<3>(3) - state.gyro_bias,
        motion.tail<3>() - state.accel_bias;
    if(jacobians != nullptr && jacobians[2 * i] != nullptr)
    {
      DynamicMap J(jacobians[2 * i], rows, 7);
      J.leftCols<3>() = prior_.jacobian.middleCols<3>(column) * rightJacobianInverse(phi);
      J.middleCols<3>(3) = prior_.jacobian.middleCols<3>(column + 3);
      J.col(6).setZero();
    }
    if(jacobians != nullptr && jacobians[2 * i + 1] != nullptr)
    {
      DynamicMap J(jacobians[2 * i + 1], rows, 9);
      J = prior_.jacobian.middleCols<9>(column + 6);
    }
  }

  // Gravity error: angle along the tangent plane at the linearization point.
  const double * gravity_block = parameters[2 * prior_.states.size()];
  const Eigen::Vector3d gravity = Eigen::Map<const Eigen::Vector3d>(gravity_block);
  const Matrix32 B = gravityBasis(prior_.gravity);
  const Eigen::Vector3d prior_direction = prior_.gravity.normalized();
  const Eigen::Vector3d direction = gravity.normalized();
  const Eigen::Vector2d tangent = B.transpose() * direction;
  const double sine = tangent.norm();
  const double cosine = prior_direction.dot(direction);
  const double ratio = sine < 1e-6 ? 1.0 : std::atan2(sine, cosine) / sine;
  error.tail<2>() = ratio * tangent;
  if(jacobians != nullptr && jacobians[2 * prior_.states.size()] != nullptr)
  {
    Eigen::Matrix<double, 2, 3> d_error = ratio * B.transpose();
    if(sine >= 1e-6)
    {
      const Eigen::RowVector3d d_sine = tangent.transpose() * B.transpose() / sine;
      const Eigen::RowVector3d d_angle = cosine * d_sine - sine * prior_direction.transpose();
      d_error += tangent * (d_angle - ratio * d_sine) / sine;
    }
    DynamicMap J(jacobians[2 * prior_.states.size()], rows, 3);
    J = prior_.jacobian.middleCols<2>(gravity_column) * d_error * (Eigen::Matrix3d::Identity() - direction * direction.transpose()) / gravity.norm();
  }

  Eigen::Map<Eigen::VectorXd> r(residuals, rows);
  r = prior_.residual + prior_.jacobian * error;
  return true;
}

ImuCost::ImuCost(const ImuPreintegration & imu, const ImuNoise & noise)
: imu_(imu),
  sqrt_information_(Eigen::Matrix<double, 9, 9>(imu.covariance.llt().matrixL()).triangularView<Eigen::Lower>().solve(Eigen::Matrix<double, 9, 9>::Identity())),
  gyro_bias_weight_(1.0 / (noise.gyro_bias_rw * std::sqrt(imu.duration()))),
  accel_bias_weight_(1.0 / (noise.accel_bias_rw * std::sqrt(imu.duration())))
{}

bool ImuCost::Evaluate(double const * const * parameters, double * residuals, double ** jacobians) const
{
  const auto q_i = rotationOf(parameters[0]);
  const auto q_j = rotationOf(parameters[2]);
  const Eigen::Map<const Eigen::Matrix<double, 9, 1>> motion_i(parameters[1]);
  const Eigen::Map<const Eigen::Matrix<double, 9, 1>> motion_j(parameters[3]);
  const Eigen::Vector3d gravity = Eigen::Map<const Eigen::Vector3d>(parameters[4]);
  const double T = imu_.duration();

  const Eigen::Vector3d d_gyro_bias = motion_i.segment<3>(3) - imu_.gyro_bias;
  const Eigen::Vector3d d_accel_bias = motion_i.tail<3>() - imu_.accel_bias;
  const Eigen::Matrix3d R_i_transpose = q_i.conjugate().toRotationMatrix();
  const Eigen::Vector3d bias_rotation = imu_.dR_dbg * d_gyro_bias;
  const Eigen::Vector3d phi = logMap((imu_.dR * expMap(bias_rotation)).conjugate() * (q_i.conjugate() * q_j));
  const Eigen::Vector3d dv = R_i_transpose * (motion_j.head<3>() - motion_i.head<3>() - gravity * T);
  const Eigen::Vector3d dp = R_i_transpose * (translationOf(parameters[2]) - translationOf(parameters[0]) - motion_i.head<3>() * T - 0.5 * gravity * T * T);

  Eigen::Matrix<double, 9, 1> error;
  error << phi, dv - imu_.dv - imu_.dv_dbg * d_gyro_bias - imu_.dv_dba * d_accel_bias, dp - imu_.dp - imu_.dp_dbg * d_gyro_bias - imu_.dp_dba * d_accel_bias;
  Eigen::Map<Eigen::Matrix<double, 15, 1>> r(residuals);
  r.head<9>() = sqrt_information_ * error;
  r.segment<3>(9) = gyro_bias_weight_ * (motion_j.segment<3>(3) - motion_i.segment<3>(3));
  r.tail<3>() = accel_bias_weight_ * (motion_j.tail<3>() - motion_i.tail<3>());

  if(jacobians == nullptr)
  {
    return true;
  }
  const Eigen::Matrix3d J_log = rightJacobianInverse(phi);
  if(jacobians[0] != nullptr)
  {
    Eigen::Matrix<double, 9, 6> d = Eigen::Matrix<double, 9, 6>::Zero();
    d.block<3, 3>(0, 0) = -J_log * (q_j.conjugate() * q_i).toRotationMatrix();
    d.block<3, 3>(3, 0) = skew(dv);
    d.block<3, 3>(6, 0) = skew(dp);
    d.block<3, 3>(6, 3) = -R_i_transpose;
    RowMajorMap<15, 7> J(jacobians[0]);
    J.setZero();
    J.topLeftCorner<9, 6>() = sqrt_information_ * d;
  }
  if(jacobians[1] != nullptr)
  {
    Eigen::Matrix<double, 9, 9> d = Eigen::Matrix<double, 9, 9>::Zero();
    d.block<3, 3>(0, 3) = -J_log * expMap(phi).conjugate().toRotationMatrix() * rightJacobian(bias_rotation) * imu_.dR_dbg;
    d.block<3, 3>(3, 0) = -R_i_transpose;
    d.block<3, 3>(3, 3) = -imu_.dv_dbg;
    d.block<3, 3>(3, 6) = -imu_.dv_dba;
    d.block<3, 3>(6, 0) = -R_i_transpose * T;
    d.block<3, 3>(6, 3) = -imu_.dp_dbg;
    d.block<3, 3>(6, 6) = -imu_.dp_dba;
    RowMajorMap<15, 9> J(jacobians[1]);
    J.setZero();
    J.topRows<9>() = sqrt_information_ * d;
    J.block<3, 3>(9, 3) = -gyro_bias_weight_ * Eigen::Matrix3d::Identity();
    J.block<3, 3>(12, 6) = -accel_bias_weight_ * Eigen::Matrix3d::Identity();
  }
  if(jacobians[2] != nullptr)
  {
    Eigen::Matrix<double, 9, 6> d = Eigen::Matrix<double, 9, 6>::Zero();
    d.block<3, 3>(0, 0) = J_log;
    d.block<3, 3>(6, 3) = R_i_transpose;
    RowMajorMap<15, 7> J(jacobians[2]);
    J.setZero();
    J.topLeftCorner<9, 6>() = sqrt_information_ * d;
  }
  if(jacobians[3] != nullptr)
  {
    RowMajorMap<15, 9> J(jacobians[3]);
    J.setZero();
    J.topLeftCorner<9, 3>() = sqrt_information_.middleCols<3>(3) * R_i_transpose;
    J.block<3, 3>(9, 3) = gyro_bias_weight_ * Eigen::Matrix3d::Identity();
    J.block<3, 3>(12, 6) = accel_bias_weight_ * Eigen::Matrix3d::Identity();
  }
  if(jacobians[4] != nullptr)
  {
    RowMajorMap<15, 3> J(jacobians[4]);
    J.setZero();
    J.topRows<9>() = -(sqrt_information_.middleCols<3>(3) * T + sqrt_information_.rightCols<3>() * 0.5 * T * T) * R_i_transpose;
  }
  return true;
}

StereoReprojectionCost::StereoReprojectionCost(const Observation & observation, const StereoCamera & camera, const Eigen::Isometry3d & optical_from_imu)
: pixel_(observation.pixel),
  weight_(Eigen::Vector3d::Constant(1.0 / observation.sigma_px)),
  camera_(camera),
  optical_from_imu_(optical_from_imu)
{
  if(!std::isfinite(pixel_.z()))
  {
    pixel_.z() = 0.0;
    weight_.z() = 0.0;
  }
}

bool StereoReprojectionCost::Evaluate(double const * const * parameters, double * residuals, double ** jacobians) const
{
  const Eigen::Matrix3d R_transpose = rotationOf(parameters[0]).conjugate().toRotationMatrix();
  const Eigen::Vector3d point_imu = R_transpose * (Eigen::Map<const Eigen::Vector3d>(parameters[1]) - translationOf(parameters[0]));
  const Eigen::Vector3d point = optical_from_imu_ * point_imu;
  Eigen::Map<Eigen::Vector3d> r(residuals);

  // Behind the camera: large residual with zero gradient, so the robust kernel mutes it instead of steering the solve.
  Eigen::Matrix3d d_point_imu = Eigen::Matrix3d::Zero();
  if(point.z() > 1e-3)
  {
    r = weight_.cwiseProduct(camera_.projectOptical(point) - pixel_);
    d_point_imu = weight_.asDiagonal() * camera_.projectionJacobian(point) * optical_from_imu_.linear();
  }
  else
  {
    r.setConstant(1.0e3);
  }

  if(jacobians != nullptr && jacobians[0] != nullptr)
  {
    Eigen::Map<PoseJacobian3> J(jacobians[0]);
    J.leftCols<3>() = d_point_imu * skew(point_imu);
    J.middleCols<3>(3) = -d_point_imu * R_transpose;
    J.col(6).setZero();
  }
  if(jacobians != nullptr && jacobians[1] != nullptr)
  {
    RowMajorMap<3, 3> J(jacobians[1]);
    J = d_point_imu * R_transpose;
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
