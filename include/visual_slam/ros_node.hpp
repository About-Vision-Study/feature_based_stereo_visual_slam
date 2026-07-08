#pragma once

#include <memory>
#include <mutex>
#include <optional>
#include <vector>

#include <Eigen/Dense>
#include <message_filters/subscriber.h>
#include <message_filters/sync_policies/approximate_time.h>
#include <message_filters/synchronizer.h>
#include <nav_msgs/msg/odometry.hpp>
#include <opencv2/core.hpp>
#include <rclcpp/rclcpp.hpp>
#include <sensor_msgs/msg/image.hpp>
#include <std_msgs/msg/header.hpp>
#include <tf2_ros/static_transform_broadcaster.h>
#include <tf2_ros/transform_broadcaster.h>

#include "visual_slam/debug/stereo_debug_visualizer.hpp"
#include "visual_slam/map/global_map.hpp"
#include "visual_slam/map/local_mapping.hpp"
#include "visual_slam/map/submap.hpp"
#include "visual_slam/paramserver.hpp"
#include "visual_slam/tracking/feature.hpp"
#include "visual_slam/tracking/initialization.hpp"
#include "visual_slam/tracking/pose_optimization.hpp"

struct CameraIntrinsicsManager
{
  cv::Mat rect_K_;
  cv::Mat rect_D_;
  cv::Mat rect_R_;
  cv::Mat rect_P_;
  cv::Mat rect_map1_;
  cv::Mat rect_map2_;
  cv::Size rect_cached_map_size_;
  cv::Size rect_output_size_;
  bool rectification_ready_{false};
};

class RosNode : public rclcpp::Node
{
public:
  explicit RosNode(const rclcpp::NodeOptions & options);
  ~RosNode() override;

private:
  using StereoSyncPolicy =
    message_filters::sync_policies::ApproximateTime<sensor_msgs::msg::Image,
      sensor_msgs::msg::Image>;

  void stereoImageCallback(
    const sensor_msgs::msg::Image::ConstSharedPtr & left,
    const sensor_msgs::msg::Image::ConstSharedPtr & right);

  bool rectifyImage(
    const sensor_msgs::msg::Image & src, bool left_camera,
    sensor_msgs::msg::Image & rectified);
  void publishStaticTfIfNeeded(const std_msgs::msg::Header & header);
  void publishPoseTf(
    const std_msgs::msg::Header & header,
    const Eigen::Isometry3d & pose_world_to_cam);
  void publishOdometry(
    const std_msgs::msg::Header & header,
    const Eigen::Isometry3d & pose_world_to_cam);
  void publishProjectionDebugImage(
    const std_msgs::msg::Header & header, const cv::Mat & left_gray_8u,
    const std::vector<cv::KeyPoint> & left_keypoints, const Eigen::Isometry3d & pose_world_to_cam);
  bool isInitialized() const;

  ParamServer param_;
  visual_slam::map::Submap::Params submap_params_;
  visual_slam::map::LocalMapping::Params local_mapping_params_;
  visual_slam::tracking::Feature feature_;
  visual_slam::tracking::Initialization initialization_;
  visual_slam::tracking::PoseOptimization pose_optimization_;
  visual_slam::debug::StereoDebugVisualizer stereo_debug_visualizer_;

  message_filters::Subscriber<sensor_msgs::msg::Image> left_image_sub_;
  message_filters::Subscriber<sensor_msgs::msg::Image> right_image_sub_;
  std::shared_ptr<message_filters::Synchronizer<StereoSyncPolicy>> stereo_sync_;
  rclcpp::Publisher<nav_msgs::msg::Odometry>::SharedPtr odometry_pub_;
  rclcpp::Publisher<sensor_msgs::msg::Image>::SharedPtr projection_debug_image_pub_;
  std::unique_ptr<tf2_ros::TransformBroadcaster> tf_broadcaster_;
  std::unique_ptr<tf2_ros::StaticTransformBroadcaster> static_tf_broadcaster_;

  CameraIntrinsicsManager left_camera_manager_;
  CameraIntrinsicsManager right_camera_manager_;
  visual_slam::map::GlobalMap map_db_;
  std::unique_ptr<visual_slam::map::LocalMapping> local_mapping_;

  bool rectification_logged_{false};
  bool stereo_geometry_logged_{false};
  size_t next_keyframe_id_{0};
  Eigen::Isometry3d current_pose_{Eigen::Isometry3d::Identity()};
  std::optional<Eigen::Isometry3d> previous_tracking_pose_;
  std::optional<Eigen::Isometry3d> last_selected_keyframe_pose_;
  bool static_tf_published_{false};
  bool initial_keyframe_pending_{false};

  mutable std::mutex initialization_mutex_;
};
