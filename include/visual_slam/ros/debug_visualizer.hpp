#pragma once

#include <vector>

#include <geometry_msgs/msg/pose_array.hpp>
#include <nav_msgs/msg/path.hpp>
#include <rclcpp/rclcpp.hpp>
#include <sensor_msgs/msg/image.hpp>
#include <sensor_msgs/msg/point_cloud2.hpp>
#include <visualization_msgs/msg/marker_array.hpp>

#include "visual_slam/backend/submap.hpp"
#include "visual_slam/core/map_store.hpp"
#include "visual_slam/interfaces/pose_graph.hpp"

namespace visual_slam
{

/** RViz output of the debug mode. Overlays and covisibility are only rendered while someone subscribes. */
class DebugVisualizer
{
public:
  explicit DebugVisualizer(rclcpp::Node & node);

  /** Left | right panel with the stereo matches that produced depth. */
  void publishStereoOverlay(const StereoFrame & frame);

  /** Detected features against the active submap projected with the tracked pose. */
  void publishProjectionOverlay(const StereoFrame & frame, const Eigen::Isometry3d & world_to_cam, const PinholeCamera & camera, const MapStore & map);

  /** Point clouds, keyframe poses/path, pose graph and covisibility graph. */
  void publishMap(const std_msgs::msg::Header & header, const MapStore & map, const Submap & submap, const IPoseGraph & pose_graph);

  void publishDenseMap(const std_msgs::msg::Header & header, const std::vector<ColorPoint> & points);

private:
  void publishMapPoints(const std_msgs::msg::Header & header, const MapStore & map);
  void publishKeyframes(const std_msgs::msg::Header & header, const MapStore & map);
  void publishPoseGraph(const std_msgs::msg::Header & header, const MapStore & map, const IPoseGraph & pose_graph);
  void publishCovisibility(const std_msgs::msg::Header & header, const MapStore & map, const Submap & submap);

  rclcpp::Publisher<sensor_msgs::msg::Image>::SharedPtr stereo_overlay_pub_;
  rclcpp::Publisher<sensor_msgs::msg::Image>::SharedPtr projection_overlay_pub_;
  rclcpp::Publisher<sensor_msgs::msg::PointCloud2>::SharedPtr active_points_pub_;
  rclcpp::Publisher<sensor_msgs::msg::PointCloud2>::SharedPtr global_points_pub_;
  rclcpp::Publisher<sensor_msgs::msg::PointCloud2>::SharedPtr dense_points_pub_;
  rclcpp::Publisher<geometry_msgs::msg::PoseArray>::SharedPtr keyframe_poses_pub_;
  rclcpp::Publisher<nav_msgs::msg::Path>::SharedPtr keyframe_path_pub_;
  rclcpp::Publisher<visualization_msgs::msg::MarkerArray>::SharedPtr pose_graph_pub_;
  rclcpp::Publisher<visualization_msgs::msg::MarkerArray>::SharedPtr covisibility_pub_;
};

}  // namespace visual_slam
