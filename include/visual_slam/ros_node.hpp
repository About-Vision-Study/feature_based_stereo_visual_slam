#pragma once

#include <Eigen/Dense>
#include <geometry_msgs/msg/pose_with_covariance_stamped.hpp>
#include <message_filters/subscriber.h>
#include <message_filters/sync_policies/approximate_time.h>
#include <message_filters/synchronizer.h>
#include <nav_msgs/msg/odometry.hpp>
#include <opencv2/core.hpp>
#include <rclcpp/rclcpp.hpp>
#include <sensor_msgs/msg/camera_info.hpp>
#include <sensor_msgs/msg/image.hpp>
#include <sensor_msgs/msg/imu.hpp>
#include <sensor_msgs/msg/point_cloud2.hpp>
#include <visualization_msgs/msg/marker_array.hpp>
#include <memory>
#include <mutex>
#include <string>
#include <thread>

#include "visual_slam/map/global_map.hpp"
#include "visual_slam/map/keyframe.hpp"
#include "visual_slam/map/loop.hpp"
#include "visual_slam/map/submap.hpp"
#include "visual_slam/paramserver.hpp"
#include "visual_slam/tracking/feature.hpp"
#include "visual_slam/tracking/initialization.hpp"
#include "visual_slam/tracking/pose_optimization.hpp"
#include "visual_slam/utils.hpp"

class RosNode : public rclcpp::Node, public Utils::Functions
{
public:
  explicit RosNode(const rclcpp::NodeOptions & options);
  ~RosNode() override;

private:
  using StereoSyncPolicy =
    message_filters::sync_policies::ApproximateTime<sensor_msgs::msg::Image, sensor_msgs::msg::Image>;

  void leftCameraInfoCallback(const sensor_msgs::msg::CameraInfo::SharedPtr msg);
  void rightCameraInfoCallback(const sensor_msgs::msg::CameraInfo::SharedPtr msg);
  void imuCallback(const sensor_msgs::msg::Imu::SharedPtr msg);

  void stereoImageCallback(
    const sensor_msgs::msg::Image::ConstSharedPtr & left, const sensor_msgs::msg::Image::ConstSharedPtr & right);

  void submappingLoop();
  void loopClosingLoop();

  void publishCurrentState(const rclcpp::Time & stamp, const Eigen::Isometry3d & pose);
  void publishDebugMap(const rclcpp::Time & stamp);
  void tryRefreshStereoProjectionLocked();
  void applyLeftIntrinsicsFromCameraInfo(const sensor_msgs::msg::CameraInfo & msg);

  ParamServer param_;
  visual_slam::tracking::Feature feature_;
  visual_slam::tracking::Initialization initialization_;
  visual_slam::tracking::PoseOptimization pose_optimization_;
  visual_slam::map::Submap submap_;
  visual_slam::map::Loop loop_;
  visual_slam::map::GlobalMap map_db_;

  std::string map_save_root_;
  bool camera_intrinsics_logged_{false};

  Eigen::Isometry3d current_pose_{Eigen::Isometry3d::Identity()};
  Eigen::Isometry3d last_keyframe_pose_{Eigen::Isometry3d::Identity()};
  size_t keyframe_id_{0};
  size_t map_point_id_{0};

  bool running_{true};
  std::thread submapping_thread_;
  std::thread loop_closing_thread_;

  message_filters::Subscriber<sensor_msgs::msg::Image> left_image_sub_;
  message_filters::Subscriber<sensor_msgs::msg::Image> right_image_sub_;
  std::shared_ptr<message_filters::Synchronizer<StereoSyncPolicy>> stereo_sync_;

  rclcpp::Subscription<sensor_msgs::msg::CameraInfo>::SharedPtr left_cam_info_sub_;
  rclcpp::Subscription<sensor_msgs::msg::CameraInfo>::SharedPtr right_cam_info_sub_;
  rclcpp::Subscription<sensor_msgs::msg::Imu>::SharedPtr imu_sub_;

  sensor_msgs::msg::CameraInfo::SharedPtr last_left_cam_info_;
  sensor_msgs::msg::CameraInfo::SharedPtr last_right_cam_info_;
  std::mutex stereo_proj_mutex_;
  cv::Mat P_left_34_;
  cv::Mat P_right_34_;
  bool stereo_projection_ready_{false};
  bool stereo_projection_logged_{false};

  rclcpp::Publisher<nav_msgs::msg::Odometry>::SharedPtr odometry_pub_;
  rclcpp::Publisher<geometry_msgs::msg::PoseWithCovarianceStamped>::SharedPtr pose_pub_;
  rclcpp::Publisher<sensor_msgs::msg::PointCloud2>::SharedPtr map_points_pub_;
  rclcpp::Publisher<sensor_msgs::msg::Image>::SharedPtr orb_debug_image_pub_;
  rclcpp::Publisher<visualization_msgs::msg::MarkerArray>::SharedPtr pose_graph_marker_pub_;
};
