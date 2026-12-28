#pragma once

#include <vector>

#include "visual_slam/core/imu.hpp"
#include "visual_slam/core/types.hpp"

namespace visual_slam
{

/** One camera frame in the window. */
struct VioFrame
{
  size_t id{0};
  double stamp_sec{0.0};
  NavState state;
  /** From the previous frame of the window to this one; empty for the oldest frame. */
  ImuPreintegration imu;
};

/**
 * Everything already marginalized, as the linear residual r = residual + jacobian * (x - x0).
 * Columns: [rotation position velocity gyro_bias accel_bias] of every prior frame, then 2 for the gravity direction.
 */
struct VioPrior
{
  /** The prior covers the first frames of the window, at these linearization points. */
  std::vector<NavState> states;
  Eigen::Vector3d gravity{Eigen::Vector3d::Zero()};
  Eigen::MatrixXd jacobian;
  Eigen::VectorXd residual;
};

/** Sliding window: marginalization prior + IMU between consecutive frames + visual observations of the landmarks. */
struct VioWindow
{
  /** Oldest first. */
  std::vector<VioFrame> frames;
  /** Observations refer to frame ids of the window. */
  std::vector<MapPoint> landmarks;
  Eigen::Vector3d gravity{0.0, 0.0, -9.80665};
  VioPrior prior;
};

/** Joint estimation of poses, velocities, IMU biases, gravity direction and landmarks. */
class IVioOptimizer
{
public:
  virtual ~IVioOptimizer() = default;

  /** Refines the window in place; false leaves it untouched. */
  virtual bool solve(VioWindow & window) const = 0;

  /**
   * Removes the oldest frame and turns what it knew into the prior. Landmarks last seen by it go with it; the others stay and only lose
   * their observation in that frame.
   */
  virtual void marginalizeOldest(VioWindow & window) const = 0;
};

}  // namespace visual_slam
