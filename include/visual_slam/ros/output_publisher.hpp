#pragma once

#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include <Eigen/Dense>
#include <nav_msgs/msg/odometry.hpp>
#include <nav_msgs/msg/path.hpp>
#include <opencv2/core.hpp>
#include <rclcpp/rclcpp.hpp>
#include <sensor_msgs/msg/image.hpp>
#include <std_msgs/msg/header.hpp>
#include <tf2_ros/static_transform_broadcaster.h>
#include <tf2_ros/transform_broadcaster.h>

#include "visual_slam/core/interfaces/local_refiner.hpp"
#include "visual_slam/core/interfaces/map_store.hpp"

namespace visual_slam
{

/**
 * All per-frame ROS output of the tracking thread: map->base_link TF, the
 * static base_link->cam0_link TF, nav_msgs odometry, and the optional
 * map-projection debug overlay image.
 */
class OutputPublisher
{
public:
  OutputPublisher(
    rclcpp::Node & node, const std::string & odometry_topic,
    const std::string & projection_debug_image_topic,
    map::IMapStore & map_db,
    const map::ILocalRefinerFactory & refiner_factory,
    const std::string & path_topic = "");

  void publishStaticTfIfNeeded(const std_msgs::msg::Header & header);

  /** map->base_link TF plus odometry for one tracked pose. */
  void publishPose(
    const std_msgs::msg::Header & header,
    const Eigen::Isometry3d & pose_world_to_cam);

  /**
   * Left-image overlay of detected features vs the projected active submap --
   * the same point set tracking associates against, so the overlay shows what
   * tracking actually had to work with rather than the whole global map.
   */
  void publishProjectionDebugImage(
    const std_msgs::msg::Header & header, const cv::Mat & left_gray_8u,
    const std::vector<cv::KeyPoint> & left_keypoints,
    const Eigen::Isometry3d & pose_world_to_cam, const cv::Mat & projection);

  /** Stamp (sec) and map-frame position of the last published pose. */
  std::optional<std::pair<double, Eigen::Vector3d>> lastPosition() const;

private:
  rclcpp::Logger logger_;
  map::IMapStore & map_db_;
  const map::ILocalRefinerFactory & refiner_factory_;
  rclcpp::Publisher<nav_msgs::msg::Odometry>::SharedPtr odometry_pub_;
  rclcpp::Publisher<nav_msgs::msg::Path>::SharedPtr path_pub_;
  rclcpp::Publisher<sensor_msgs::msg::Image>::SharedPtr projection_debug_image_pub_;
  std::unique_ptr<tf2_ros::TransformBroadcaster> tf_broadcaster_;
  std::unique_ptr<tf2_ros::StaticTransformBroadcaster> static_tf_broadcaster_;
  bool static_tf_published_{false};
  nav_msgs::msg::Path path_msg_;
  std::optional<std::pair<double, Eigen::Vector3d>> last_position_;
};

}  // namespace visual_slam
