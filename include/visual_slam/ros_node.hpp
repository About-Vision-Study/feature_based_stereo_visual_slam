#pragma once

#include <Eigen/Dense>
#include <geometry_msgs/msg/pose_with_covariance_stamped.hpp>
#include <nav_msgs/msg/odometry.hpp>
#include <rclcpp/rclcpp.hpp>
#include <sensor_msgs/msg/camera_info.hpp>
#include <sensor_msgs/msg/image.hpp>
#include <sensor_msgs/msg/imu.hpp>
#include <sensor_msgs/msg/point_cloud2.hpp>
#include <visualization_msgs/msg/marker_array.hpp>
#include <condition_variable>
#include <deque>
#include <mutex>
#include <string>
#include <thread>

#include "visual_slam/loop_closing.hpp"
#include "visual_slam/paramserver.hpp"
#include "visual_slam/slam_types.hpp"
#include "visual_slam/submapping.hpp"
#include "visual_slam/tracking.hpp"
#include "visual_slam/utils.hpp"

class RosNode : public rclcpp::Node, public Utils::Functions
{
public:
  explicit RosNode(const rclcpp::NodeOptions & options);
  ~RosNode() override;

private:
  void cameraCallback(const sensor_msgs::msg::Image::SharedPtr msg);
  void cameraInfoCallback(const sensor_msgs::msg::CameraInfo::SharedPtr msg);
  void imuCallback(const sensor_msgs::msg::Imu::SharedPtr msg);
  void trackingLoop();
  void submappingLoop();
  void loopClosingLoop();
  void publishCurrentState(const rclcpp::Time & stamp, const Eigen::Isometry3d & pose);
  void publishDebugMap(const rclcpp::Time & stamp);

  ParamServer param_;
  Tracking tracking_;
  Submapping submapping_;
  LoopClosing loop_closing_;
  MapDatabase map_db_;
  std::string map_save_root_;
  bool camera_intrinsics_logged_{false};

  std::deque<sensor_msgs::msg::Image::SharedPtr> image_queue_;
  std::mutex image_mutex_;
  std::condition_variable image_cv_;
  bool running_{true};

  std::thread tracking_thread_;
  std::thread submapping_thread_;
  std::thread loop_closing_thread_;

  rclcpp::Subscription<sensor_msgs::msg::Image>::SharedPtr cam_sub_;
  rclcpp::Subscription<sensor_msgs::msg::CameraInfo>::SharedPtr cam_info_sub_;
  rclcpp::Subscription<sensor_msgs::msg::Imu>::SharedPtr imu_sub_;

  rclcpp::Publisher<nav_msgs::msg::Odometry>::SharedPtr odometry_pub_;
  rclcpp::Publisher<geometry_msgs::msg::PoseWithCovarianceStamped>::SharedPtr pose_pub_;
  rclcpp::Publisher<sensor_msgs::msg::PointCloud2>::SharedPtr map_points_pub_;
  rclcpp::Publisher<sensor_msgs::msg::Image>::SharedPtr orb_debug_image_pub_;
  rclcpp::Publisher<visualization_msgs::msg::MarkerArray>::SharedPtr pose_graph_marker_pub_;
};
