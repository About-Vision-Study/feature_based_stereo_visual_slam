#pragma once

#include <string>
#include <utility>
#include <vector>

#include <geometry_msgs/msg/pose_array.hpp>
#include <nav_msgs/msg/path.hpp>
#include <opencv2/core.hpp>
#include <opencv2/features2d.hpp>
#include <rclcpp/rclcpp.hpp>
#include <sensor_msgs/msg/image.hpp>
#include <sensor_msgs/msg/point_cloud2.hpp>
#include <std_msgs/msg/header.hpp>
#include <visualization_msgs/msg/marker_array.hpp>

#include "visual_slam/core/keyframe.hpp"
#include "visual_slam/core/types.hpp"

namespace visual_slam::debug
{

class StereoDebugVisualizer
{
public:
  StereoDebugVisualizer(
    rclcpp::Node & node, const std::string & image_topic, const std::string & map_points_topic,
    const std::string & global_map_points_topic, const std::string & keyframe_poses_topic,
    const std::string & graph_markers_topic,
    const std::string & covisibility_markers_topic,
    const std::string & dense_map_topic,
    const std::string & keyframe_path_topic,
    double max_vertical_disparity_px,
    int max_drawn_matches = 160);

  bool enabled() const;
  bool mapPointsEnabled() const;
  bool globalMapPointsEnabled() const;
  bool keyframePosesEnabled() const;
  bool graphMarkersEnabled() const;
  bool covisibilityMarkersEnabled() const;
  bool denseMapEnabled() const;
  bool keyframePathEnabled() const;

  void publishOrbMatches(
    const std_msgs::msg::Header & header, const cv::Mat & left_gray_8u,
    const std::vector<cv::KeyPoint> & left_keypoints, const cv::Mat & left_descriptors,
    const cv::Mat & right_gray_8u, const std::vector<cv::KeyPoint> & right_keypoints,
    const cv::Mat & right_descriptors);

  sensor_msgs::msg::PointCloud2 mapPointsToPointCloud2(
    const std::string frame_id, const std_msgs::msg::Header & header, const std::vector<visual_slam::map::MapPoint> & map_points) const;

  sensor_msgs::msg::PointCloud2 mapPointsToPointCloud2Rgb(
    const std::string & frame_id, const std_msgs::msg::Header & header,
    const std::vector<visual_slam::map::MapPoint> & map_points) const;

  void publishMapPoints(
   const std::string frame_id, const std_msgs::msg::Header & header, const std::vector<visual_slam::map::MapPoint> & map_points);

  void publishGlobalMapPoints(
    const std::string & frame_id, const std_msgs::msg::Header & header,
    const std::vector<visual_slam::map::MapPoint> & map_points);

  void publishKeyframePoses(
    const std::string & frame_id, const std_msgs::msg::Header & header,
    const std::vector<visual_slam::map::Keyframe> & keyframes);

  /**
   * Renders the pose graph as an RViz MarkerArray: a node marker at every
   * keyframe position, a yellow line marker for odometry edges, and a red
   * line marker for loop-closure edges.
   */
  void publishGraphMarkers(
    const std::string & frame_id, const std_msgs::msg::Header & header,
    const std::vector<visual_slam::map::Keyframe> & graph_keyframes,
    const std::vector<std::pair<size_t, size_t>> & edges,
    const std::vector<std::pair<size_t, size_t>> & loop_edges = {});

  /**
   * Covisibility graph on its own topic, weighted by shared map points. Edges
   * are split across three LINE_LIST markers by weight so line thickness (not
   * just colour) carries the weight — a LINE_LIST has one scale for all of
   * its segments, so a single marker cannot vary width.
   */
  void publishCovisibilityMarkers(
    const std::string & frame_id, const std_msgs::msg::Header & header,
    const std::vector<visual_slam::map::Keyframe> & keyframes,
    const std::vector<visual_slam::map::CovisibilityEdge> & covisibility_edges);

  /** Accumulated dense (SGBM) global map cloud, already in world frame. */
  void publishDenseMapPoints(
    const std::string & frame_id, const std_msgs::msg::Header & header,
    const std::vector<visual_slam::map::DenseVizPoint> & world_points);

  /**
   * Full optimized keyframe trajectory as a nav_msgs/Path (each pose stamped
   * with its keyframe time). Unlike the odometry path this reflects loop
   * closure / global optimization retro-corrections.
   */
  void publishKeyframePath(
    const std::string & frame_id, const std_msgs::msg::Header & header,
    const std::vector<visual_slam::map::Keyframe> & keyframes);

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
  rclcpp::Publisher<sensor_msgs::msg::PointCloud2>::SharedPtr global_map_points_pub_;
  rclcpp::Publisher<geometry_msgs::msg::PoseArray>::SharedPtr keyframe_poses_pub_;
  rclcpp::Publisher<visualization_msgs::msg::MarkerArray>::SharedPtr graph_markers_pub_;
  rclcpp::Publisher<visualization_msgs::msg::MarkerArray>::SharedPtr covisibility_markers_pub_;
  rclcpp::Publisher<sensor_msgs::msg::PointCloud2>::SharedPtr dense_map_pub_;
  rclcpp::Publisher<nav_msgs::msg::Path>::SharedPtr keyframe_path_pub_;
  double max_vertical_disparity_px_{3.0};
  int max_drawn_matches_{160};
};

}  // namespace visual_slam::debug
