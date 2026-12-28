#pragma once

#include <condition_variable>
#include <deque>
#include <limits>
#include <memory>
#include <mutex>
#include <optional>
#include <utility>
#include <vector>

#include <message_filters/subscriber.h>
#include <message_filters/sync_policies/approximate_time.h>
#include <message_filters/synchronizer.h>
#include <rclcpp/rclcpp.hpp>
#include <sensor_msgs/msg/image.hpp>
#include <sensor_msgs/msg/imu.hpp>

#include "visual_slam/core/worker.hpp"
#include "visual_slam/ros/debug_visualizer.hpp"
#include "visual_slam/ros/gps_ground_truth.hpp"
#include "visual_slam/ros/output_publisher.hpp"
#include "visual_slam/ros/params.hpp"

namespace visual_slam
{

/**
 * Composition root and ROS wiring: picks the concrete modules, synchronizes the images, publishes results.
 * Callbacks only queue data; extraction, tracking, mapping and the overlays each have their own thread, so a frame is extracted while the
 * one before it is tracked.
 */
class RosNode : public rclcpp::Node
{
public:
  explicit RosNode(const rclcpp::NodeOptions & options);
  ~RosNode() override;

private:
  using Image = sensor_msgs::msg::Image;
  using StereoSyncPolicy = message_filters::sync_policies::ApproximateTime<Image, Image>;
  using FramePtr = std::shared_ptr<const StereoFrame>;

  struct StereoImages
  {
    Image::ConstSharedPtr left;
    Image::ConstSharedPtr right;
  };
  /** Images of one point in time, one entry per stereo pair. */
  using RigImages = std::vector<StereoImages>;

  struct StereoInput
  {
    message_filters::Subscriber<Image> left;
    message_filters::Subscriber<Image> right;
    std::unique_ptr<message_filters::Synchronizer<StereoSyncPolicy>> sync;
  };

  struct Overlay
  {
    FramePtr frame;
    std::optional<Eigen::Isometry3d> pose;
  };

  static std::vector<StereoRectifier> makeRectifiers(const NodeParams & params, const rclcpp::Logger & logger);
  static CameraRig makeRig(const NodeParams & params, const std::vector<StereoRectifier> & rectifiers);

  void subscribe();
  void onImu(const sensor_msgs::msg::Imu & msg);
  /** Collects the pairs taken at the same time and hands complete sets to the extraction thread. */
  void onStereoPair(size_t view, const Image::ConstSharedPtr & left, const Image::ConstSharedPtr & right);

  /** Extraction thread. */
  void extract(const RigImages & images);
  /** Tracking thread. */
  void track(const FramePtr & frame);
  /** Passes the queued IMU samples to the estimator as soon as they reach the stamp; false when the node stops first. */
  bool waitForImu(double stamp_sec);
  /** Mapping thread, after each keyframe. */
  void onKeyframe(const KeyframeJob & job, bool caught_up);

  const NodeParams params_;

  // Swappable modules, held by interface; their concrete types are chosen in the constructor.
  std::unique_ptr<IFeatureExtractor> feature_extractor_;
  std::unique_ptr<IStereoTriangulator> stereo_triangulator_;
  std::unique_ptr<IPoseGraph> pose_graph_;
  std::unique_ptr<ILoopDetector> loop_detector_;

  MapStore map_;
  std::vector<StereoRectifier> rectifiers_;
  const CameraRig rig_;
  std::unique_ptr<IVioOptimizer> vio_optimizer_;
  DenseMap dense_map_;
  size_t keyframes_since_dense_publish_{0};
  LocalMapping local_mapping_;
  VioEstimator vio_estimator_;
  TrackingFrontend frontend_;

  OutputPublisher output_publisher_;
  std::unique_ptr<DebugVisualizer> visualizer_;
  std::unique_ptr<GpsGroundTruth> gps_ground_truth_;

  std::mutex imu_mutex_;
  std::condition_variable imu_arrived_;
  std::vector<ImuSample> imu_queue_;
  double latest_imu_sec_{-std::numeric_limits<double>::infinity()};
  bool stopping_{false};

  std::deque<std::pair<double, RigImages>> incomplete_;
  rclcpp::Subscription<sensor_msgs::msg::Imu>::SharedPtr imu_sub_;
  std::vector<std::unique_ptr<StereoInput>> stereo_inputs_;

  std::unique_ptr<Worker<Overlay>> overlay_worker_;
  std::unique_ptr<Worker<FramePtr>> tracking_worker_;
  std::unique_ptr<Worker<RigImages>> extraction_worker_;
};

}  // namespace visual_slam
