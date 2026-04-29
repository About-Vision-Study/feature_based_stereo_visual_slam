#pragma once

#include <Eigen/Dense>

#include <geometry_msgs/msg/pose_with_covariance_stamped.hpp>
#include <nav_msgs/msg/odometry.hpp>
#include <rclcpp/rclcpp.hpp>
#include <sensor_msgs/msg/image.hpp>
#include <sensor_msgs/msg/imu.hpp>
#include <sensor_msgs/msg/nav_sat_fix.hpp>
#include <sensor_msgs/msg/point_cloud2.hpp>

#include "visual_slam/backend.hpp"
#include "visual_slam/frontend.hpp"
#include "visual_slam/paramserver.hpp"
#include "visual_slam/utils.hpp"

class RosNode : public rclcpp::Node, public Utils::Functions
{
public:
  explicit RosNode(const rclcpp::NodeOptions & options);

private:
  void lidarCallback(const sensor_msgs::msg::PointCloud2::SharedPtr msg);
  void cameraCallback(const sensor_msgs::msg::Image::SharedPtr msg);
  void fixCallback(const sensor_msgs::msg::NavSatFix::SharedPtr msg);
  void imuCallback(const sensor_msgs::msg::Imu::SharedPtr msg);
  void publishCurrentState(const rclcpp::Time & stamp);

  ParamServer param_;
  Frontend frontend_;
  Backend backend_;

  Eigen::Matrix4f current_pose_{Eigen::Matrix4f::Identity()};

  rclcpp::Subscription<sensor_msgs::msg::PointCloud2>::SharedPtr lidar_sub_;
  rclcpp::Subscription<sensor_msgs::msg::Image>::SharedPtr cam_sub_;
  rclcpp::Subscription<sensor_msgs::msg::NavSatFix>::SharedPtr fix_sub_;
  rclcpp::Subscription<sensor_msgs::msg::Imu>::SharedPtr imu_sub_;

  rclcpp::Publisher<nav_msgs::msg::Odometry>::SharedPtr odometry_pub_;
  rclcpp::Publisher<geometry_msgs::msg::PoseWithCovarianceStamped>::SharedPtr pose_pub_;
};
