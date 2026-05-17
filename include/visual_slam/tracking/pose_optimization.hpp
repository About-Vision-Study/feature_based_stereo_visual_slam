#pragma once

#include <utility>

#include <Eigen/Dense>
#include <memory>
#include <mutex>
#include <opencv2/core.hpp>
#include <opencv2/features2d.hpp>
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
 * Optional two-frame stereo VO: 3D from previous-frame stereo triangulation, 2D on current left image.
 * Full BA is intentionally not run here (handled by map::Submap thread).
 */
class PoseOptimization
{
public:
  PoseOptimization(
    int min_feature_count, double fx, double fy, double cx, double cy, double gravity,
    bool use_imu_preintegration, bool stereo_vo_enable, double stereo_vo_max_vertical_px,
    int stereo_vo_min_correspondences);

  void setCameraIntrinsics(double fx, double fy, double cx, double cy);

  void setUseImuPreintegration(bool enabled) { use_imu_ = enabled; }

  bool useImuPreintegration() const { return use_imu_; }

  void setStereoVisualOdometryParams(bool enable, double max_vertical_disparity_px, int min_correspondences);

  void integrateImu(const sensor_msgs::msg::Imu & msg);

  /** Tracking after map exists: project map points, optional IMU prediction, motion-only BA (or PnP fallback). */
  visual_slam::map::Frame processLeftFrame(
    const sensor_msgs::msg::Image & left_msg, const std::vector<cv::KeyPoint> & keypoints_left,
    const cv::Mat & descriptors_left, const Eigen::Isometry3d & pose_prior, visual_slam::map::GlobalMap & map_db);

  /**
   * Stereo VO + map fallback: ORB on both eyes, P_left/P_right for triangulation at t-1, temporal L–L match to t.
   * Call after map is initialized. Buffers one stereo frame for the next timestep.
   */
  visual_slam::map::Frame processStereoTrackingFrame(
    const sensor_msgs::msg::Image & left_msg, const std::vector<cv::KeyPoint> & keypoints_left,
    const cv::Mat & descriptors_left, const std::vector<cv::KeyPoint> & keypoints_right,
    const cv::Mat & descriptors_right, const cv::Mat & P_left_34, const cv::Mat & P_right_34,
    const Eigen::Isometry3d & pose_prior, visual_slam::map::GlobalMap & map_db);

  /** Reserved hook for a future sliding-window / full BA in the tracking thread (currently unused). */
  bool runFullBundleAdjustmentStub(visual_slam::map::GlobalMap &) const { return false; }

  std::string lastTrackStage() const { return last_track_stage_; }

  int lastCorrespondenceCount() const { return last_correspondence_count_; }

private:
  gtsam::Pose3 consumePosePrediction();

  void runPoseRefinementOnFrame(
    visual_slam::map::Frame & frame, const Eigen::Isometry3d & pose_prior,
    const std::vector<Eigen::Vector3d> & points_3d, const std::vector<cv::Point2f> & points_2d);

  bool tryStereoVoCorrespondences(
    const cv::Mat & P_left_34, const cv::Mat & P_right_34, const Eigen::Isometry3d & pose_world_to_cam_prev,
    const std::vector<cv::KeyPoint> & kpl_prev, const std::vector<cv::KeyPoint> & kpr_prev,
    const cv::Mat & desc_l_prev, const cv::Mat & desc_r_prev, const std::vector<cv::KeyPoint> & kpl_curr,
    const cv::Mat & desc_l_curr, std::vector<Eigen::Vector3d> & points_3d_world,
    std::vector<cv::Point2f> & points_2d_curr) const;

  void storeStereoVoPrevious(
    const std::vector<cv::KeyPoint> & kpl, const std::vector<cv::KeyPoint> & kpr, const cv::Mat & dl,
    const cv::Mat & dr);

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
  bool stereo_vo_enabled_{true};
  double stereo_vo_max_vertical_px_{3.0};
  int stereo_vo_min_correspondences_{20};
  bool stereo_vo_prev_ready_{false};
  std::vector<cv::KeyPoint> vo_kpl_prev_;
  std::vector<cv::KeyPoint> vo_kpr_prev_;
  cv::Mat vo_dl_prev_;
  cv::Mat vo_dr_prev_;

  size_t frame_id_{0};
  mutable std::mutex intrinsics_mutex_;
  mutable std::mutex imu_mutex_;
  mutable std::string last_track_stage_{"startup"};
  int last_correspondence_count_{0};

  cv::BFMatcher matcher_{cv::NORM_HAMMING};

  std::shared_ptr<gtsam::PreintegratedImuMeasurements> preintegrated_imu_;
  gtsam::imuBias::ConstantBias current_bias_;
  double last_imu_time_{-1.0};
};

}  // namespace visual_slam::tracking
