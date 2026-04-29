#pragma once

#include <Eigen/Dense>
#include <opencv2/core.hpp>
#include <opencv2/features2d.hpp>
#include <sensor_msgs/msg/image.hpp>
#include <cstddef>
#include <cstdint>
#include <vector>

#include "visual_slam/slam_types.hpp"

class Backend;

class Frontend
{
public:
  Frontend(
    int init_min_frames, int min_feature_count, double keyframe_distance_m, double fx, double fy, double cx,
    double cy);

  Frame processImageFrame(
    const sensor_msgs::msg::Image & msg, const Eigen::Isometry3d & pose_prior, Backend & backend,
    MapDatabase & map_db);

  bool isInitialized() const { return initialized_; }

private:
  bool extractOrbFeatures(
    const sensor_msgs::msg::Image & msg, std::vector<cv::KeyPoint> & keypoints, cv::Mat & descriptors);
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
};
