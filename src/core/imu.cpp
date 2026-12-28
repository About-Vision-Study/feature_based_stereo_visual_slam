#include "visual_slam/core/imu.hpp"

#include <algorithm>
#include <limits>

#include "visual_slam/core/so3.hpp"

namespace visual_slam
{

ImuPreintegration::ImuPreintegration(const std::vector<ImuSample> & samples, const Eigen::Vector3d & gyro_bias, const Eigen::Vector3d & accel_bias,
                                     const ImuNoise & noise)
: gyro_bias(gyro_bias),
  accel_bias(accel_bias)
{
  for(size_t i = 1; i < samples.size(); ++i)
  {
    integrate(samples[i - 1], samples[i], noise);
  }
}

void ImuPreintegration::integrate(const ImuSample & from, const ImuSample & to, const ImuNoise & noise)
{
  const double dt = to.stamp_sec - from.stamp_sec;
  if(dt <= 0.0)
  {
    return;
  }
  const Eigen::Vector3d theta = (0.5 * (from.gyro + to.gyro) - gyro_bias) * dt;
  const Eigen::Vector3d accel = 0.5 * (from.accel + to.accel) - accel_bias;
  const Eigen::Quaterniond half_step = expMap(0.5 * theta);
  const Eigen::Quaterniond step = expMap(theta);

  // The specific force is rotated with the attitude at the middle of the step.
  const Eigen::Matrix3d R_mid = (dR * half_step).toRotationMatrix();
  const Eigen::Matrix3d half_transpose = half_step.conjugate().toRotationMatrix();
  const Eigen::Matrix3d step_transpose = step.conjugate().toRotationMatrix();
  const Eigen::Matrix3d accel_by_rotation = -R_mid * skew(accel);
  const Eigen::Matrix3d step_by_gyro = rightJacobian(theta) * dt;

  Matrix9 A = Matrix9::Identity();
  A.block<3, 3>(0, 0) = step_transpose;
  A.block<3, 3>(3, 0) = accel_by_rotation * half_transpose * dt;
  A.block<3, 3>(6, 0) = 0.5 * accel_by_rotation * half_transpose * dt * dt;
  A.block<3, 3>(6, 3) = Eigen::Matrix3d::Identity() * dt;
  Eigen::Matrix<double, 9, 6> B = Eigen::Matrix<double, 9, 6>::Zero();
  B.block<3, 3>(0, 0) = step_by_gyro;
  B.block<3, 3>(3, 3) = R_mid * dt;
  B.block<3, 3>(6, 3) = 0.5 * R_mid * dt * dt;
  Eigen::Matrix<double, 6, 1> variance;
  variance << Eigen::Vector3d::Constant(noise.gyro_noise * noise.gyro_noise / dt), Eigen::Vector3d::Constant(noise.accel_noise * noise.accel_noise / dt);
  covariance = A * covariance * A.transpose() + B * variance.asDiagonal() * B.transpose();

  const Eigen::Matrix3d accel_by_gyro_bias = accel_by_rotation * (half_transpose * dR_dbg - 0.5 * dt * rightJacobian(0.5 * theta));
  dp_dbg += dv_dbg * dt + 0.5 * accel_by_gyro_bias * dt * dt;
  dp_dba += dv_dba * dt - 0.5 * R_mid * dt * dt;
  dv_dbg += accel_by_gyro_bias * dt;
  dv_dba -= R_mid * dt;
  dR_dbg = step_transpose * dR_dbg - step_by_gyro;

  const Eigen::Vector3d accel_start = R_mid * accel;
  dp += dv * dt + 0.5 * accel_start * dt * dt;
  dv += accel_start * dt;
  dR = (dR * step).normalized();
  duration_ += dt;
}

NavState ImuPreintegration::predict(const NavState & from, const Eigen::Vector3d & gravity) const
{
  const Eigen::Vector3d d_gyro_bias = from.gyro_bias - gyro_bias;
  const Eigen::Vector3d d_accel_bias = from.accel_bias - accel_bias;
  const Eigen::Matrix3d R = from.pose.linear();
  const double T = duration_;

  NavState to = from;
  to.pose.linear() = (Eigen::Quaterniond(R) * dR * expMap(dR_dbg * d_gyro_bias)).normalized().toRotationMatrix();
  to.pose.translation() += from.velocity * T + 0.5 * gravity * T * T + R * (dp + dp_dbg * d_gyro_bias + dp_dba * d_accel_bias);
  to.velocity += gravity * T + R * (dv + dv_dbg * d_gyro_bias + dv_dba * d_accel_bias);
  return to;
}

double ImuPreintegration::duration() const
{
  return duration_;
}

void ImuBuffer::add(const ImuSample & sample)
{
  if(sample.stamp_sec > latestStamp() && sample.gyro.allFinite() && sample.accel.allFinite())
  {
    samples_.push_back(sample);
  }
}

bool ImuBuffer::covers(double from_sec, double to_sec) const
{
  return !samples_.empty() && samples_.front().stamp_sec <= from_sec && samples_.back().stamp_sec >= to_sec;
}

double ImuBuffer::latestStamp() const
{
  return samples_.empty() ? -std::numeric_limits<double>::infinity() : samples_.back().stamp_sec;
}

double ImuBuffer::earliestStamp() const
{
  return samples_.empty() ? std::numeric_limits<double>::infinity() : samples_.front().stamp_sec;
}

std::vector<ImuSample> ImuBuffer::between(double from_sec, double to_sec) const
{
  if(!covers(from_sec, to_sec) || from_sec > to_sec)
  {
    return {};
  }
  std::vector<ImuSample> result{interpolate(from_sec)};
  for(const auto & sample : samples_)
  {
    if(sample.stamp_sec > from_sec && sample.stamp_sec < to_sec)
    {
      result.push_back(sample);
    }
  }
  result.push_back(interpolate(to_sec));
  return result;
}

void ImuBuffer::dropBefore(double stamp_sec)
{
  while(samples_.size() > 1 && samples_[1].stamp_sec <= stamp_sec)
  {
    samples_.pop_front();
  }
}

ImuSample ImuBuffer::interpolate(double stamp_sec) const
{
  const auto after =
      std::lower_bound(samples_.begin(), samples_.end(), stamp_sec, [](const ImuSample & sample, double stamp) { return sample.stamp_sec < stamp; });
  if(after == samples_.begin())
  {
    return *after;
  }
  const auto before = std::prev(after);
  const double alpha = (stamp_sec - before->stamp_sec) / (after->stamp_sec - before->stamp_sec);
  return {stamp_sec, (1.0 - alpha) * before->gyro + alpha * after->gyro, (1.0 - alpha) * before->accel + alpha * after->accel};
}

}  // namespace visual_slam
