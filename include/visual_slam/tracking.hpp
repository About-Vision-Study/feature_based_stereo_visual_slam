#pragma once

#include <Eigen/Dense>
#include <memory>
#include <mutex>
#include <optional>
#include <opencv2/core.hpp>
#include <opencv2/features2d.hpp>
#include <sensor_msgs/msg/image.hpp>
#include <sensor_msgs/msg/imu.hpp>
#include <cstddef>
#include <string>
#include <vector>

#include "visual_slam/slam_types.hpp"

#include <std_msgs/msg/header.hpp>

#include <gtsam/navigation/ImuFactor.h>
#include <gtsam/navigation/NavState.h>

class Tracking
{
public:
  Tracking(
    int init_min_frames, int min_feature_count, double keyframe_distance_m, double fx, double fy, double cx,
    double cy, double gravity);

  void integrateImu(const sensor_msgs::msg::Imu & msg);

  Frame processImageFrame(
    const sensor_msgs::msg::Image & msg, const Eigen::Isometry3d & pose_prior, MapDatabase & map_db,
    bool emit_orb_debug_overlay);

  /** If the last frame produced a debug overlay, move it into \p out. Thread-safe consumer (tracking loop). */
  bool takeOrbDebugOverlay(sensor_msgs::msg::Image & out);

  void setCameraIntrinsics(double fx, double fy, double cx, double cy);

  bool isInitialized() const { return initialized_; }

  /** Short description of the last initialization attempt (until two-view succeeds). Only updated on the tracking thread. */
  std::string lastInitializationStage() const { return last_init_stage_; }

private:
  gtsam::Pose3 consumePosePrediction();

  bool extractOrbFeatures(
    const sensor_msgs::msg::Image & msg, std::vector<cv::KeyPoint> & keypoints, cv::Mat & descriptors,
    cv::Mat & grayscale_8u_out);
  void enqueueOrbDebugImage(
    const std_msgs::msg::Header & header, const cv::Mat & gray8_uc1, const std::vector<cv::KeyPoint> & keypoints);
  bool tryInitializeWithEpipolar(
    const Frame & frame, const std::vector<cv::KeyPoint> & keypoints, const cv::Mat & descriptors,
    MapDatabase & map_db);
  bool trackByProjection(
    const std::vector<cv::KeyPoint> & keypoints, const cv::Mat & descriptors, const MapDatabase & map_db,
    std::vector<Eigen::Vector3d> & points_3d, std::vector<cv::Point2f> & points_2d);
  Eigen::Isometry3d runMotionOnlyBA(
    const Eigen::Isometry3d & predicted_pose, const std::vector<Eigen::Vector3d> & points_3d,
    const std::vector<cv::Point2f> & points_2d) const;
  bool optimizePoseHuber(
    const std::vector<Eigen::Vector3d> & points_3d, const std::vector<cv::Point2f> & points_2d,
    Eigen::Isometry3d & pose) const;
  cv::Point2d projectPoint(const Eigen::Vector3d & point_world, const Eigen::Isometry3d & pose) const;
  bool shouldCreateKeyframe(const Frame & frame) const;

  int init_min_frames_{5};
  int min_feature_count_{120};
  double keyframe_distance_m_{1.0};
  double fx_{525.0};
  double fy_{525.0};
  double cx_{320.0};
  double cy_{240.0};
  bool initialized_{false};
  size_t frame_id_{0};
  size_t keyframe_id_{0};
  std::vector<Frame> initialization_frames_;
  std::vector<std::vector<cv::KeyPoint>> initialization_keypoints_;
  std::vector<cv::Mat> initialization_descriptors_;
  Eigen::Isometry3d last_keyframe_pose_{Eigen::Isometry3d::Identity()};
  cv::Ptr<cv::ORB> orb_;
  cv::BFMatcher matcher_{cv::NORM_HAMMING};
  mutable std::mutex intrinsics_mutex_;
  mutable std::string last_init_stage_{"startup"};

  std::shared_ptr<gtsam::PreintegratedImuMeasurements> preintegrated_imu_;
  gtsam::imuBias::ConstantBias current_bias_;
  mutable std::mutex imu_mutex_;
  double last_imu_time_{-1.0};

  mutable std::mutex orb_debug_mutex_;
  std::optional<sensor_msgs::msg::Image> pending_orb_overlay_;
};
