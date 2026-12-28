#pragma once

#include <deque>
#include <vector>

#include <Eigen/Dense>

namespace visual_slam
{

struct ImuSample
{
  double stamp_sec{0.0};
  /** rad/s. */
  Eigen::Vector3d gyro{Eigen::Vector3d::Zero()};
  /** Specific force, m/s^2. */
  Eigen::Vector3d accel{Eigen::Vector3d::Zero()};
};

/** Continuous-time noise densities. */
struct ImuNoise
{
  double gyro_noise{1.0e-3};
  double accel_noise{1.0e-2};
  double gyro_bias_rw{2.0e-5};
  double accel_bias_rw{3.0e-4};
};

/** Pose of the IMU in the world, velocity and biases. */
struct NavState
{
  Eigen::Isometry3d pose{Eigen::Isometry3d::Identity()};
  Eigen::Vector3d velocity{Eigen::Vector3d::Zero()};
  Eigen::Vector3d gyro_bias{Eigen::Vector3d::Zero()};
  Eigen::Vector3d accel_bias{Eigen::Vector3d::Zero()};

  bool finite() const
  {
    return pose.matrix().allFinite() && velocity.allFinite() && gyro_bias.allFinite() && accel_bias.allFinite();
  }
};

/** On-manifold preintegration of the IMU between two frames, with first-order bias correction. */
class ImuPreintegration
{
public:
  using Matrix9 = Eigen::Matrix<double, 9, 9>;

  ImuPreintegration() = default;
  /** `samples` are the readings from the first to the second frame, both ends included. */
  ImuPreintegration(const std::vector<ImuSample> & samples, const Eigen::Vector3d & gyro_bias, const Eigen::Vector3d & accel_bias, const ImuNoise & noise);

  NavState predict(const NavState & from, const Eigen::Vector3d & gravity) const;

  double duration() const;

  Eigen::Quaterniond dR{Eigen::Quaterniond::Identity()};
  Eigen::Vector3d dv{Eigen::Vector3d::Zero()};
  Eigen::Vector3d dp{Eigen::Vector3d::Zero()};
  /** Derivatives of dR, dv, dp by the biases. */
  Eigen::Matrix3d dR_dbg{Eigen::Matrix3d::Zero()};
  Eigen::Matrix3d dv_dbg{Eigen::Matrix3d::Zero()};
  Eigen::Matrix3d dv_dba{Eigen::Matrix3d::Zero()};
  Eigen::Matrix3d dp_dbg{Eigen::Matrix3d::Zero()};
  Eigen::Matrix3d dp_dba{Eigen::Matrix3d::Zero()};
  /** Of [dR dv dp]. */
  Matrix9 covariance{Matrix9::Zero()};
  /** Biases the samples were integrated with. */
  Eigen::Vector3d gyro_bias{Eigen::Vector3d::Zero()};
  Eigen::Vector3d accel_bias{Eigen::Vector3d::Zero()};

private:
  void integrate(const ImuSample & from, const ImuSample & to, const ImuNoise & noise);

  double duration_{0.0};
};

/** Time-ordered IMU samples. */
class ImuBuffer
{
public:
  /** Out-of-order samples are ignored. */
  void add(const ImuSample & sample);

  bool covers(double from_sec, double to_sec) const;
  /** -inf / +inf while empty. */
  double latestStamp() const;
  double earliestStamp() const;

  /** Samples between the stamps, with both ends interpolated; empty when not covered. */
  std::vector<ImuSample> between(double from_sec, double to_sec) const;

  void dropBefore(double stamp_sec);

private:
  ImuSample interpolate(double stamp_sec) const;

  std::deque<ImuSample> samples_;
};

}  // namespace visual_slam
