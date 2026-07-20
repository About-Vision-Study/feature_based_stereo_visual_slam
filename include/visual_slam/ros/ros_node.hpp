#pragma once

#include <memory>
#include <mutex>

#include <message_filters/subscriber.h>
#include <message_filters/sync_policies/approximate_time.h>
#include <message_filters/synchronizer.h>
#include <rclcpp/rclcpp.hpp>
#include <sensor_msgs/msg/image.hpp>
#include <sensor_msgs/msg/imu.hpp>

#include "visual_slam/modules/camera/stereo_rectifier.hpp"
#include "visual_slam/modules/refine/pose_optimization.hpp"
#include "visual_slam/pipeline/initialization.hpp"
#include "visual_slam/pipeline/local_mapping.hpp"
#include "visual_slam/pipeline/tracking_frontend.hpp"
#include "visual_slam/ros/assembly.hpp"
#include "visual_slam/ros/debug/stereo_debug_visualizer.hpp"
#include "visual_slam/ros/gps_ground_truth.hpp"
#include "visual_slam/ros/output_publisher.hpp"
#include "visual_slam/ros/params/node_params.hpp"
#include "visual_slam/ros/params/pose_optimization_params.hpp"
#include "visual_slam/ros/params/stereo_params.hpp"

/**
 * ROS wiring only: parameters, stereo subscription/sync, and handing each
 * synchronized pair to the components that do the work —
 * StereoRectifier (calibration/rectification), TrackingFrontend (per-frame
 * pipeline), LocalMapping (keyframe thread), OutputPublisher (odom/TF/debug).
 * Concrete module implementations come from assembleSlamComponents().
 */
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

  // Parameter bundles and the swap-point module set are members so the
  // pipeline components below can be constructed from them in declaration
  // order.
  visual_slam::params::NodeParams node_params_;
  visual_slam::params::StereoParams stereo_params_;
  visual_slam::params::PoseOptimizationParams pose_optimization_params_;
  visual_slam::SlamComponents components_;

  visual_slam::camera::StereoRectifier rectifier_;
  visual_slam::tracking::Initialization initialization_;
  visual_slam::tracking::PoseOptimization pose_optimization_;
  visual_slam::debug::StereoDebugVisualizer stereo_debug_visualizer_;

  /** Guards Initialization state shared between the tracking (callback)
   *  thread and the LocalMapping thread. */
  mutable std::mutex initialization_mutex_;
  std::unique_ptr<visual_slam::map::LocalMapping> local_mapping_;
  std::unique_ptr<visual_slam::tracking::TrackingFrontend> frontend_;
  std::unique_ptr<visual_slam::OutputPublisher> output_publisher_;
  std::unique_ptr<visual_slam::GpsGroundTruth> gps_ground_truth_;

  rclcpp::Subscription<sensor_msgs::msg::Imu>::SharedPtr imu_sub_;
  message_filters::Subscriber<sensor_msgs::msg::Image> left_image_sub_;
  message_filters::Subscriber<sensor_msgs::msg::Image> right_image_sub_;
  std::shared_ptr<message_filters::Synchronizer<StereoSyncPolicy>> stereo_sync_;
};
