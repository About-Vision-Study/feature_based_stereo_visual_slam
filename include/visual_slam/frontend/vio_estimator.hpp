#pragma once

#include <utility>
#include <vector>

#include "visual_slam/core/geometry.hpp"
#include "visual_slam/core/imu.hpp"
#include "visual_slam/interfaces/vio_optimizer.hpp"

namespace visual_slam
{

/** Owns the sliding window: IMU prediction of the current frame, visual update, and keyframe insertion with marginalization. */
class VioEstimator
{
public:
  struct Params
  {
    ImuNoise noise;
    double gravity_m_s2{9.80665};

    /** Keyframes kept in the window besides the current frame. */
    int window_size{8};

    // 1-sigma of the initial state. The world is defined by the first pose, so the tilt error of the initialization is a gravity error.
    double init_velocity_sigma{3.0};
    double init_gyro_bias_sigma{0.02};
    double init_accel_bias_sigma{0.2};
    double init_gravity_sigma{0.1};

    /** Squared whitened residual above which an observation is an outlier. */
    double outlier_chi2{11.34};
    int min_inliers{12};
    double min_inlier_ratio{0.3};
  };

  /** Landmark index in the window and its measurement in the current frame. */
  using Match = std::pair<size_t, Observation>;

  VioEstimator(const Params & params, const CameraRig & rig, const IVioOptimizer & optimizer);

  void addImu(const ImuSample & sample);

  /** Levels the world with the mean acceleration before the stamp; the camera starts at the origin looking along +x. */
  bool initialize(double stamp_sec);
  bool initialized() const;

  /** Starts a new current frame at the IMU prediction, replacing the last one unless it became a keyframe; false without IMU coverage. */
  bool predict(double stamp_sec);

  /** Solves the window with the matches; returns the inliers, or nothing (and the prediction stays) without a consensus. */
  std::vector<Match> update(const std::vector<Match> & matches);

  /** Keeps the current frame in the window, adds the landmarks it introduces and marginalizes the oldest keyframe of a full window. */
  void keepAsKeyframe(const std::vector<MapPoint> & new_landmarks);

  const VioWindow & window() const;
  /** Number of keyframes a full window holds. */
  int windowSize() const;
  /** Id of the current frame; the keyframes in the window have the ids they were kept with. */
  size_t currentId() const;
  /** Optimized pose (camera body -> VIO world) of a frame in the window. */
  Eigen::Isometry3d cameraToWorld(const VioFrame & frame) const;
  Eigen::Isometry3d worldToCamera() const;

private:
  ImuPreintegration preintegrate(const VioFrame & from, double to_sec) const;
  /** Drops outlier observations (all frames) and returns the matches that survived in the current frame. */
  std::vector<Match> removeOutliers(const std::vector<Match> & matches);
  void removeObservationsOfCurrent();

  Params params_;
  const CameraRig & rig_;
  const IVioOptimizer & optimizer_;
  /** Body of the rig (first left camera, x forward) <- IMU. */
  Eigen::Isometry3d body_from_imu_;

  ImuBuffer imu_;
  VioWindow window_;
  bool current_is_keyframe_{false};
};

}  // namespace visual_slam
