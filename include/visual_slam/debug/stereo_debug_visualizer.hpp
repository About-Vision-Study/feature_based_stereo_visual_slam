#pragma once

#include <string>
#include <vector>

#include <opencv2/core.hpp>
#include <opencv2/features2d.hpp>
#include <rclcpp/rclcpp.hpp>
#include <sensor_msgs/msg/image.hpp>
#include <sensor_msgs/msg/point_cloud2.hpp>
#include <std_msgs/msg/header.hpp>

#include "visual_slam/map/types.hpp"

namespace visual_slam::debug
{

class StereoDebugVisualizer
{
public:
  StereoDebugVisualizer(
    rclcpp::Node & node, const std::string & image_topic, const std::string & map_points_topic,
    double max_vertical_disparity_px, int max_drawn_matches = 160);

  bool enabled() const;
  bool mapPointsEnabled() const;

  void publishOrbMatches(
    const std_msgs::msg::Header & header, const cv::Mat & left_gray_8u,
    const std::vector<cv::KeyPoint> & left_keypoints, const cv::Mat & left_descriptors,
    const cv::Mat & right_gray_8u, const std::vector<cv::KeyPoint> & right_keypoints,
    const cv::Mat & right_descriptors);

  sensor_msgs::msg::PointCloud2 mapPointsToPointCloud2(
    const std::string frame_id, const std_msgs::msg::Header & header, const std::vector<visual_slam::map::MapPoint> & map_points) const;

  void publishMapPoints(
   const std::string frame_id, const std_msgs::msg::Header & header, const std::vector<visual_slam::map::MapPoint> & map_points);

private:
  std::vector<cv::DMatch> matchStereoDescriptors(
    const std::vector<cv::KeyPoint> & left_keypoints, const cv::Mat & left_descriptors,
    const std::vector<cv::KeyPoint> & right_keypoints, const cv::Mat & right_descriptors) const;

  cv::Mat renderOverlay(
    const cv::Mat & left_gray_8u, const std::vector<cv::KeyPoint> & left_keypoints,
    const cv::Mat & right_gray_8u, const std::vector<cv::KeyPoint> & right_keypoints,
    const std::vector<cv::DMatch> & matches) const;

  rclcpp::Logger logger_;
  rclcpp::Clock::SharedPtr clock_;
  rclcpp::Publisher<sensor_msgs::msg::Image>::SharedPtr image_pub_;
  rclcpp::Publisher<sensor_msgs::msg::PointCloud2>::SharedPtr map_points_pub_;
  double max_vertical_disparity_px_{3.0};
  int max_drawn_matches_{160};
};

}  // namespace visual_slam::debug
