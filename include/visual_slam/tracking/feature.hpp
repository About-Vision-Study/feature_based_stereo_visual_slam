#pragma once

#include <mutex>
#include <optional>
#include <vector>

#include <Eigen/Dense>
#include <opencv2/core.hpp>
#include <opencv2/features2d.hpp>
#include <sensor_msgs/msg/image.hpp>
#include <std_msgs/msg/header.hpp>

#include "visual_slam/map/types.hpp"

namespace visual_slam::tracking
{

class Feature
{
public:
  explicit Feature(int min_feature_count);

  bool extract(const sensor_msgs::msg::Image & msg, std::vector<cv::KeyPoint> & keypoints, cv::Mat & descriptors,
    cv::Mat & grayscale_8u_out);

  std::vector<visual_slam::map::MapPoint> createStereoMapPoints(
    const cv::Mat & P_left_34, const cv::Mat & P_right_34,
    const std::vector<cv::KeyPoint> & keypoints_left, const cv::Mat & descriptors_left,
    const std::vector<cv::KeyPoint> & keypoints_right, const cv::Mat & descriptors_right,
    double max_vertical_disparity_px, size_t source_keyframe_id, size_t first_point_id) const;

  void enqueueStereoOrbDebugIfRequested(
    bool requested, const std_msgs::msg::Header & header, const cv::Mat & gray_left_8u,
    const std::vector<cv::KeyPoint> & keypoints_left, const cv::Mat & gray_right_8u,
    const std::vector<cv::KeyPoint> & keypoints_right, bool initialized);

  bool takeOrbDebugOverlay(sensor_msgs::msg::Image & out);

private:
  int min_feature_count_{120};
  cv::Ptr<cv::ORB> orb_;
  mutable std::mutex orb_debug_mutex_;
  std::optional<sensor_msgs::msg::Image> pending_orb_overlay_;
};

}
