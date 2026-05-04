#pragma once

#include <mutex>
#include <optional>
#include <vector>

#include <opencv2/core.hpp>
#include <opencv2/features2d.hpp>
#include <sensor_msgs/msg/image.hpp>
#include <std_msgs/msg/header.hpp>

namespace visual_slam::tracking
{

/** ORB feature extraction and optional debug overlay generation. */
class Feature
{
public:
  explicit Feature(int min_feature_count);

  bool extractLeft(const sensor_msgs::msg::Image & msg, std::vector<cv::KeyPoint> & keypoints, cv::Mat & descriptors,
    cv::Mat & grayscale_8u_out);

  bool extractStereo(
    const sensor_msgs::msg::Image & left_msg, const sensor_msgs::msg::Image & right_msg,
    std::vector<cv::KeyPoint> & keypoints_left, std::vector<cv::KeyPoint> & keypoints_right, cv::Mat & descriptors_left,
    cv::Mat & descriptors_right, cv::Mat & grayscale_left_8u_out, cv::Mat & grayscale_right_8u_out);

  /** Side-by-side BGR overlay: left | right (heights matched by resize after drawing keypoints). */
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

}  // namespace visual_slam::tracking
