#pragma once

#include <memory>
#include <mutex>

#include <message_filters/subscriber.h>
#include <message_filters/sync_policies/approximate_time.h>
#include <message_filters/synchronizer.h>
#include <rclcpp/rclcpp.hpp>
#include <sensor_msgs/msg/image.hpp>
#include <sensor_msgs/msg/imu.hpp>

#include "visual_slam/backend/dense_stereo_mapper.hpp"
#include "visual_slam/backend/local_mapping.hpp"
#include "visual_slam/backend/submap.hpp"
#include "visual_slam/core/map_store.hpp"
#include "visual_slam/frontend/feature_extractor.hpp"
#include "visual_slam/frontend/initialization.hpp"
#include "visual_slam/frontend/pose_optimization.hpp"
#include "visual_slam/frontend/stereo_rectifier.hpp"
#include "visual_slam/frontend/stereo_triangulator.hpp"
#include "visual_slam/frontend/tracking_frontend.hpp"
#include "visual_slam/ros/gps_ground_truth.hpp"
#include "visual_slam/ros/output_publisher.hpp"
#include "visual_slam/ros/params.hpp"
#include "visual_slam/ros/stereo_debug_visualizer.hpp"

/**
 * ROS wiring only: parameters, stereo subscription/sync, and handing each
 * synchronized pair to the components that do the work —
 * StereoRectifier (calibration/rectification), TrackingFrontend (per-frame
 * pipeline), LocalMapping (keyframe thread), OutputPublisher (odom/TF/debug).
 *
 * The frontend swap points (feature extractor, stereo triangulator) are
 * chosen in makeFeatureExtractor()/makeStereoTriangulator() in ros_node.cpp;
 * swapping a module means changing one line there.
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

  visual_slam::params::NodeParams node_params_;
  visual_slam::params::StereoParams stereo_params_;

  // Frontend swap points (interface member, concrete type chosen in
  // ros_node.cpp).
  std::unique_ptr<visual_slam::tracking::IFeatureExtractor> feature_extractor_;
  std::unique_ptr<visual_slam::tracking::IStereoTriangulator> stereo_triangulator_;

  visual_slam::tracking::DenseStereoMapper dense_stereo_mapper_;
  visual_slam::map::MapStore map_store_;
  visual_slam::map::Submap submap_;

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
