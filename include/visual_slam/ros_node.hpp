#pragma once

#include <memory>
#include <mutex>

#include <message_filters/subscriber.h>
#include <message_filters/sync_policies/approximate_time.h>
#include <message_filters/synchronizer.h>
#include <rclcpp/rclcpp.hpp>
#include <sensor_msgs/msg/image.hpp>

#include "visual_slam/camera/stereo_rectifier.hpp"
#include "visual_slam/debug/stereo_debug_visualizer.hpp"
#include "visual_slam/map/global_map.hpp"
#include "visual_slam/map/local_mapping.hpp"
#include "visual_slam/output_publisher.hpp"
#include "visual_slam/paramserver.hpp"
#include "visual_slam/tracking/feature.hpp"
#include "visual_slam/tracking/initialization.hpp"
#include "visual_slam/tracking/pose_optimization.hpp"
#include "visual_slam/tracking/tracking_frontend.hpp"

/**
 * ROS wiring only: parameters, stereo subscription/sync, and handing each
 * synchronized pair to the components that do the work —
 * StereoRectifier (calibration/rectification), TrackingFrontend (per-frame
 * pipeline), LocalMapping (keyframe thread), OutputPublisher (odom/TF/debug).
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

  ParamServer param_;
  visual_slam::camera::StereoRectifier rectifier_;
  visual_slam::tracking::Feature feature_;
  visual_slam::tracking::Initialization initialization_;
  visual_slam::tracking::PoseOptimization pose_optimization_;
  visual_slam::debug::StereoDebugVisualizer stereo_debug_visualizer_;
  visual_slam::map::GlobalMap map_db_;

  /** Guards Initialization state shared between the tracking (callback)
   *  thread and the LocalMapping thread. */
  mutable std::mutex initialization_mutex_;
  std::unique_ptr<visual_slam::map::LocalMapping> local_mapping_;
  std::unique_ptr<visual_slam::tracking::TrackingFrontend> frontend_;
  std::unique_ptr<visual_slam::OutputPublisher> output_publisher_;

  message_filters::Subscriber<sensor_msgs::msg::Image> left_image_sub_;
  message_filters::Subscriber<sensor_msgs::msg::Image> right_image_sub_;
  std::shared_ptr<message_filters::Synchronizer<StereoSyncPolicy>> stereo_sync_;
};
