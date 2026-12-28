#include "visual_slam/frontend/motion_model.hpp"

#include <cmath>

#include "visual_slam/core/geometry.hpp"

namespace visual_slam
{

namespace
{

double yawOf(const Eigen::Isometry3d & pose)
{
  return std::atan2(pose.linear()(1, 0), pose.linear()(0, 0));
}

std::optional<Eigen::Isometry3d> invertIfFinite(const Eigen::Isometry3d & pose)
{
  return isFinite(pose) ? std::make_optional(pose.inverse()) : std::nullopt;
}

}  // namespace

std::optional<Eigen::Isometry3d> predictConstantVelocity(const Eigen::Isometry3d & previous, const Eigen::Isometry3d & current, const MotionLimits & limits)
{
  if(!isFinite(previous) || !isFinite(current))
  {
    return std::nullopt;
  }
  const Eigen::Isometry3d previous_in_world = previous.inverse();
  const Eigen::Isometry3d current_in_world = current.inverse();
  const Eigen::Vector2d step = (current_in_world.translation() - previous_in_world.translation()).head<2>();
  const double yaw = yawOf(current_in_world);
  const double yaw_step = std::remainder(yaw - yawOf(previous_in_world), 2.0 * M_PI);
  if(step.norm() > limits.max_translation_m || std::abs(yaw_step) * 180.0 / M_PI > limits.max_rotation_deg)
  {
    return std::nullopt;
  }

  const Eigen::Vector2d forward(std::cos(yaw), std::sin(yaw));
  const double distance = step.dot(forward) < 0.0 ? -step.norm() : step.norm();
  Eigen::Vector2d predicted_step = distance * forward;
  if(std::abs(yaw_step) > 1e-7)
  {
    // Arc of length `distance` over the turn `yaw_step`.
    const double radius = distance / yaw_step;
    predicted_step = radius * Eigen::Vector2d(std::sin(yaw + yaw_step) - std::sin(yaw), std::cos(yaw) - std::cos(yaw + yaw_step));
  }

  Eigen::Isometry3d predicted = current_in_world;
  predicted.translation().head<2>() += predicted_step;
  predicted.linear() = Eigen::AngleAxisd(yaw_step, Eigen::Vector3d::UnitZ()).toRotationMatrix() * current_in_world.linear();
  return invertIfFinite(predicted);
}

Eigen::Isometry3d blendPoses(const Eigen::Isometry3d & measured, const Eigen::Isometry3d & predicted, double alpha)
{
  const Eigen::Isometry3d measured_in_world = measured.inverse();
  const Eigen::Isometry3d predicted_in_world = predicted.inverse();
  Eigen::Isometry3d blended = Eigen::Isometry3d::Identity();
  blended.translation() = alpha * measured_in_world.translation() + (1.0 - alpha) * predicted_in_world.translation();
  blended.linear() =
      Eigen::Quaterniond(predicted_in_world.linear()).slerp(alpha, Eigen::Quaterniond(measured_in_world.linear())).normalized().toRotationMatrix();
  return invertIfFinite(blended).value_or(measured);
}

void ImuOrientationBuffer::add(double stamp_sec, const Eigen::Quaterniond & orientation)
{
  constexpr double kHistoryS = 60.0;
  if(!std::isfinite(stamp_sec) || !orientation.coeffs().allFinite() || orientation.norm() < 1e-6)
  {
    return;
  }
  std::lock_guard<std::mutex> lock(mutex_);
  if(!reference_)
  {
    reference_ = orientation.normalized();
  }
  samples_.emplace_back(stamp_sec, orientation.normalized());
  while(stamp_sec - samples_.front().first > kHistoryS)
  {
    samples_.pop_front();
  }
}

std::optional<Eigen::Quaterniond> ImuOrientationBuffer::at(double stamp_sec) const
{
  constexpr double kMaxOffsetS = 0.25;
  std::lock_guard<std::mutex> lock(mutex_);
  std::optional<Eigen::Quaterniond> nearest;
  double nearest_offset = kMaxOffsetS;
  for(const auto & [sample_stamp, orientation] : samples_)
  {
    const double offset = std::abs(sample_stamp - stamp_sec);
    if(offset <= nearest_offset)
    {
      nearest_offset = offset;
      nearest = orientation;
    }
  }
  return nearest;
}

std::optional<Eigen::Isometry3d> ImuOrientationBuffer::worldToCamAt(double stamp_sec) const
{
  const auto orientation = at(stamp_sec);
  if(!orientation)
  {
    return std::nullopt;
  }
  std::lock_guard<std::mutex> lock(mutex_);
  return Eigen::Isometry3d((reference_->conjugate() * *orientation).conjugate());
}

std::optional<Eigen::Isometry3d> ImuOrientationBuffer::predict(double previous_stamp_sec, double stamp_sec, const std::optional<Eigen::Isometry3d> & previous,
                                                               const Eigen::Isometry3d & current, const MotionLimits & limits) const
{
  constexpr double kMaxGapS = 0.5;
  const double dt_s = stamp_sec - previous_stamp_sec;
  const auto previous_orientation = at(previous_stamp_sec);
  const auto orientation = at(stamp_sec);
  if(dt_s < 1e-3 || dt_s > kMaxGapS || !previous_orientation || !orientation || !isFinite(current))
  {
    return std::nullopt;
  }
  const Eigen::Matrix3d turn = (previous_orientation->conjugate() * *orientation).toRotationMatrix();
  if(rotationAngleDeg(turn) > limits.max_rotation_deg)
  {
    return std::nullopt;
  }

  const Eigen::Isometry3d current_in_world = current.inverse();
  Eigen::Vector3d step_body = Eigen::Vector3d::Zero();
  if(previous)
  {
    step_body = current * previous->inverse().translation() * -1.0;
    if(!step_body.allFinite() || step_body.norm() > limits.max_translation_m)
    {
      step_body.setZero();
    }
  }
  Eigen::Isometry3d predicted = Eigen::Isometry3d::Identity();
  predicted.linear() = current_in_world.linear() * turn;
  predicted.translation() = current_in_world.translation() + predicted.linear() * step_body;
  return invertIfFinite(predicted);
}

}  // namespace visual_slam
