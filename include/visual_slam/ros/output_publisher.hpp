#pragma once

#include <mutex>
#include <optional>
#include <utility>

#include <Eigen/Dense>
#include <nav_msgs/msg/odometry.hpp>
#include <nav_msgs/msg/path.hpp>
#include <rclcpp/rclcpp.hpp>
#include <std_msgs/msg/header.hpp>
#include <tf2_ros/static_transform_broadcaster.h>
#include <tf2_ros/transform_broadcaster.h>

namespace visual_slam
{

/** Tracking output that is always on: TF, odometry and the online path. */
class OutputPublisher
{
public:
  explicit OutputPublisher(rclcpp::Node & node);

  void publishPose(const std_msgs::msg::Header & header, const Eigen::Isometry3d & world_to_cam);

  /** Stamp (s) and position of the last published pose. */
  std::optional<std::pair<double, Eigen::Vector3d>> lastPosition() const;

private:
  rclcpp::Publisher<nav_msgs::msg::Odometry>::SharedPtr odometry_pub_;
  rclcpp::Publisher<nav_msgs::msg::Path>::SharedPtr path_pub_;
  tf2_ros::TransformBroadcaster tf_broadcaster_;
  tf2_ros::StaticTransformBroadcaster static_tf_broadcaster_;
  bool static_tf_published_{false};
  nav_msgs::msg::Path path_msg_;
  mutable std::mutex mutex_;
  std::optional<std::pair<double, Eigen::Vector3d>> last_position_;
};

}  // namespace visual_slam
