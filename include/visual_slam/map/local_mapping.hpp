#pragma once

#include <condition_variable>
#include <deque>
#include <functional>
#include <mutex>
#include <thread>
#include <vector>

#include <Eigen/Dense>
#include <opencv2/core.hpp>
#include <opencv2/features2d.hpp>
#include <rclcpp/rclcpp.hpp>
#include <std_msgs/msg/header.hpp>

#include "visual_slam/debug/stereo_debug_visualizer.hpp"
#include "visual_slam/map/global_map.hpp"
#include "visual_slam/map/submap.hpp"
#include "visual_slam/tracking/feature.hpp"
#include "visual_slam/tracking/initialization.hpp"
#include "visual_slam/tracking/pose_optimization.hpp"

namespace visual_slam::map
{

class LocalMapping
{
public:
  struct Params
  {
    Submap::Params submap;
    bool ba_enabled{true};
    int max_pending_keyframes{1};
    double stereo_max_vertical_disparity_px{3.0};
    int stereo_max_descriptor_distance{80};
    bool stereo_cross_check{true};
    double stereo_min_depth_m{0.3};
    double stereo_max_depth_m{100.0};
    double stereo_median_span_ratio{10.0};
    double merge_distance_m{0.20};
    int merge_max_descriptor_distance{32};
  };

  struct KeyframeJob
  {
    bool initial{false};
    size_t keyframe_id{0};
    double stamp_sec{0.0};
    Eigen::Isometry3d pose_world_to_cam{Eigen::Isometry3d::Identity()};
    std_msgs::msg::Header header;
    cv::Mat P_left_34;
    cv::Mat P_right_34;
    cv::Mat left_color_bgr8;
    std::vector<cv::KeyPoint> keypoints_left;
    std::vector<cv::KeyPoint> keypoints_right;
    cv::Mat descriptors_left;
    cv::Mat descriptors_right;
  };

  LocalMapping(
    rclcpp::Node & node, const Params & params,
    GlobalMap & map_db,
    visual_slam::tracking::Feature & feature,
    visual_slam::tracking::Initialization & initialization,
    visual_slam::tracking::PoseOptimization & pose_optimization,
    visual_slam::debug::StereoDebugVisualizer & debug_visualizer,
    std::mutex & initialization_mutex,
    std::function<void()> initial_keyframe_processed_cb);
  ~LocalMapping();

  LocalMapping(const LocalMapping &) = delete;
  LocalMapping & operator=(const LocalMapping &) = delete;

  void start();
  void requestFinish();
  void insertKeyframe(KeyframeJob job);
  size_t pendingKeyframes() const;

private:
  void run();
  void processNewKeyframe(const KeyframeJob & job);
  void publishLocalMapDebug(const std_msgs::msg::Header & header);

  rclcpp::Node & node_;
  rclcpp::Logger logger_;
  rclcpp::Clock::SharedPtr clock_;
  Params params_;
  GlobalMap & map_db_;
  visual_slam::tracking::Feature & feature_;
  visual_slam::tracking::Initialization & initialization_;
  visual_slam::tracking::PoseOptimization & pose_optimization_;
  visual_slam::debug::StereoDebugVisualizer & debug_visualizer_;
  std::mutex & initialization_mutex_;
  std::function<void()> initial_keyframe_processed_cb_;

  mutable std::mutex queue_mutex_;
  std::condition_variable queue_cv_;
  std::deque<KeyframeJob> keyframe_queue_;
  std::thread local_mapping_thread_;
  bool finish_requested_{false};
  size_t next_map_point_id_{0};
  size_t dropped_keyframes_{0};
};

}  // namespace visual_slam::map
