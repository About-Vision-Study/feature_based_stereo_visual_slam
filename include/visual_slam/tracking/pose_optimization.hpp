#pragma once

#include <utility>

#include <Eigen/Dense>
#include <memory>
#include <mutex>
#include <opencv2/core.hpp>
#include <sensor_msgs/msg/image.hpp>
#include <sensor_msgs/msg/imu.hpp>
#include <string>
#include <vector>

#include <gtsam/navigation/ImuFactor.h>
#include <gtsam/navigation/NavState.h>

#include "visual_slam/map/types.hpp"

namespace visual_slam::map
{
class GlobalMap;
}

namespace visual_slam::tracking
{

/**
 * Motion-only pose refinement (Huber), optional PnP seed, optional IMU preintegration for pose prediction.
 * Full BA is intentionally not run here (handled by map::Submap thread).
 */
class PoseOptimization
{
public:
  PoseOptimization(
    int min_feature_count, double fx, double fy, double cx, double cy, double gravity,
    bool use_imu_preintegration);

  void setCameraIntrinsics(double fx, double fy, double cx, double cy);

  void setUseImuPreintegration(bool enabled) { use_imu_ = enabled; }

  bool useImuPreintegration() const { return use_imu_; }

  void integrateImu(const sensor_msgs::msg::Imu & msg);

  /** Tracking after map exists: project map points, optional IMU prediction, motion-only BA (or PnP fallback). */
  visual_slam::map::Frame processLeftFrame(
    const sensor_msgs::msg::Image & left_msg, const std::vector<cv::KeyPoint> & keypoints_left,
    const cv::Mat & descriptors_left, const Eigen::Isometry3d & pose_prior, visual_slam::map::GlobalMap & map_db);

  /** Reserved hook for a future sliding-window / full BA in the tracking thread (currently unused). */
  bool runFullBundleAdjustmentStub(visual_slam::map::GlobalMap &) const { return false; }

  std::string lastTrackStage() const { return last_track_stage_; }

private:
  gtsam::Pose3 consumePosePrediction();

  bool trackByProjection(
    const std::vector<cv::KeyPoint> & keypoints, const cv::Mat & descriptors,
    const visual_slam::map::GlobalMap & map_db, std::vector<Eigen::Vector3d> & points_3d,
    std::vector<cv::Point2f> & points_2d) const;

  bool trySolvePnPRansac(
    const std::vector<Eigen::Vector3d> & points_3d, const std::vector<cv::Point2f> & points_2d,
    Eigen::Isometry3d & pose_world_to_cam) const;

  std::pair<Eigen::Isometry3d, bool> runMotionOnlyBA(
    const Eigen::Isometry3d & predicted_pose, const std::vector<Eigen::Vector3d> & points_3d,
    const std::vector<cv::Point2f> & points_2d) const;

  bool optimizePoseHuber(
    const std::vector<Eigen::Vector3d> & points_3d, const std::vector<cv::Point2f> & points_2d,
    Eigen::Isometry3d & pose) const;

  cv::Point2d projectPoint(const Eigen::Vector3d & point_world, const Eigen::Isometry3d & pose_world_to_cam) const;

  int min_feature_count_{120};
  double fx_{525.0};
  double fy_{525.0};
  double cx_{320.0};
  double cy_{240.0};
  bool use_imu_{false};
  size_t frame_id_{0};
  mutable std::mutex intrinsics_mutex_;
  mutable std::mutex imu_mutex_;
  mutable std::string last_track_stage_{"startup"};

  cv::BFMatcher matcher_{cv::NORM_HAMMING};

  std::shared_ptr<gtsam::PreintegratedImuMeasurements> preintegrated_imu_;
  gtsam::imuBias::ConstantBias current_bias_;
  double last_imu_time_{-1.0};
};

}  // namespace visual_slam::tracking
