#pragma once

#include <deque>
#include <mutex>
#include <optional>
#include <utility>

#include <Eigen/Dense>

namespace visual_slam
{

/** Largest inter-frame motion the predictors will extrapolate. */
struct MotionLimits
{
  double max_translation_m{3.5};
  double max_rotation_deg{20.0};
};

/** Constant-turn-rate ground-plane prediction one frame ahead of the last two poses (all world -> camera). */
std::optional<Eigen::Isometry3d> predictConstantVelocity(const Eigen::Isometry3d & previous, const Eigen::Isometry3d & current, const MotionLimits & limits);

/** Blend of two world -> camera poses; alpha is the weight of `measured`. */
Eigen::Isometry3d blendPoses(const Eigen::Isometry3d & measured, const Eigen::Isometry3d & predicted, double alpha);

/** Thread-safe buffer of absolute IMU orientations. */
class ImuOrientationBuffer
{
public:
  void add(double stamp_sec, const Eigen::Quaterniond & orientation);

  /** Sample nearest to the stamp, empty when none is close enough. */
  std::optional<Eigen::Quaterniond> at(double stamp_sec) const;

  /** World -> camera rotation at the stamp, with the first sample as the world frame. */
  std::optional<Eigen::Isometry3d> worldToCamAt(double stamp_sec) const;

  /** Prediction using the IMU rotation between the two stamps and the body velocity of the last two poses. */
  std::optional<Eigen::Isometry3d> predict(double previous_stamp_sec, double stamp_sec, const std::optional<Eigen::Isometry3d> & previous,
                                           const Eigen::Isometry3d & current, const MotionLimits & limits) const;

private:
  mutable std::mutex mutex_;
  std::deque<std::pair<double, Eigen::Quaterniond>> samples_;
  std::optional<Eigen::Quaterniond> reference_;
};

}  // namespace visual_slam
