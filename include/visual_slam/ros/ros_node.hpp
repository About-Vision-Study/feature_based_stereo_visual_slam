#pragma once

#include <memory>

#include <message_filters/subscriber.h>
#include <message_filters/sync_policies/approximate_time.h>
#include <message_filters/synchronizer.h>
#include <rclcpp/rclcpp.hpp>
#include <sensor_msgs/msg/image.hpp>
#include <sensor_msgs/msg/imu.hpp>

#include "visual_slam/ros/debug_visualizer.hpp"
#include "visual_slam/ros/gps_ground_truth.hpp"
#include "visual_slam/ros/output_publisher.hpp"
#include "visual_slam/ros/params.hpp"

namespace visual_slam
{

/** Composition root and ROS wiring: picks the concrete modules, synchronizes the stereo pair, publishes results. */
class RosNode : public rclcpp::Node
{
public:
  explicit RosNode(const rclcpp::NodeOptions & options);
  ~RosNode() override;

private:
  using Image = sensor_msgs::msg::Image;
  using StereoSyncPolicy = message_filters::sync_policies::ApproximateTime<Image, Image>;

  void subscribe();
  void stereoCallback(const Image::ConstSharedPtr & left, const Image::ConstSharedPtr & right);
  /** Runs on the mapping thread after each accepted keyframe. */
  void onKeyframe(const KeyframeJob & job);

  const NodeParams params_;

  // Swappable modules, held by interface; their concrete types are chosen in the constructor.
  std::unique_ptr<IFeatureExtractor> feature_extractor_;
  std::unique_ptr<IStereoTriangulator> stereo_triangulator_;
  std::unique_ptr<IPoseSolver> pose_solver_;
  std::unique_ptr<IBundleAdjuster> bundle_adjuster_;
  std::unique_ptr<IPoseGraph> pose_graph_;
  std::unique_ptr<ILoopDetector> loop_detector_;

  MapStore map_;
  StereoRectifier rectifier_;
  Submap submap_;
  LocalBundleAdjustment local_ba_;
  DenseMap dense_map_;
  size_t keyframes_since_dense_publish_{0};
  LocalMapping local_mapping_;
  PoseTracker pose_tracker_;
  TrackingFrontend frontend_;

  OutputPublisher output_publisher_;
  std::unique_ptr<DebugVisualizer> visualizer_;
  std::unique_ptr<GpsGroundTruth> gps_ground_truth_;

  rclcpp::Subscription<sensor_msgs::msg::Imu>::SharedPtr imu_sub_;
  message_filters::Subscriber<Image> left_image_sub_;
  message_filters::Subscriber<Image> right_image_sub_;
  std::unique_ptr<message_filters::Synchronizer<StereoSyncPolicy>> stereo_sync_;
};

}  // namespace visual_slam
