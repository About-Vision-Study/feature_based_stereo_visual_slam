#pragma once

#include <condition_variable>
#include <deque>
#include <functional>
#include <mutex>
#include <thread>
#include <unordered_set>
#include <vector>

#include <Eigen/Dense>
#include <opencv2/core.hpp>
#include <opencv2/features2d.hpp>
#include <rclcpp/rclcpp.hpp>
#include <std_msgs/msg/header.hpp>

#include "visual_slam/ros/debug/stereo_debug_visualizer.hpp"
#include "visual_slam/modules/loop/loop_detector.hpp"
#include "visual_slam/modules/refine/global_graph.hpp"
#include "visual_slam/core/interfaces/map_store.hpp"
#include "visual_slam/modules/refine/submap.hpp"
#include "visual_slam/core/interfaces/stereo_triangulator.hpp"
#include "visual_slam/modules/features/dense_stereo_mapper.hpp"
#include "visual_slam/pipeline/initialization.hpp"
#include "visual_slam/modules/refine/pose_optimization.hpp"

namespace visual_slam::map
{

class LocalMapping
{
public:
  struct Params
  {
    Submap::Params submap;
    GlobalGraph::Params global_graph;
    LoopDetector::Params loop_closure;
    bool ba_enabled{true};
    int max_pending_keyframes{1};
    double stereo_max_vertical_disparity_px{3.0};
    int stereo_max_descriptor_distance{80};
    bool stereo_cross_check{true};
    double stereo_min_depth_m{0.3};
    double stereo_max_depth_m{100.0};
    double stereo_median_span_ratio{10.0};
    double stereo_disparity_sigma_px{1.0};
    double stereo_max_depth_uncertainty_ratio{0.0};
    double merge_distance_m{0.20};
    int merge_max_descriptor_distance{32};
    // Dense per-keyframe SGBM clouds for the debug global map (visualization
    // only; never fed into estimation). Stored in keyframe-local frame and
    // re-transformed with the latest optimized poses on every publish.
    bool dense_map_enabled{true};
    int dense_map_max_points_per_keyframe{3000};
    double dense_map_min_depth_m{0.5};
    double dense_map_max_depth_m{25.0};
    int dense_map_publish_every_n_keyframes{3};
    // Voxel edge length used both for per-keyframe downsampling and for
    // cross-keyframe dedup at publish time; the density knob of the dense map.
    double dense_map_voxel_size_m{0.15};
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
    cv::Mat left_gray_8u;
    cv::Mat right_gray_8u;
    std::vector<cv::KeyPoint> keypoints_left;
    std::vector<cv::KeyPoint> keypoints_right;
    cv::Mat descriptors_left;
    cv::Mat descriptors_right;
  };

  LocalMapping(
    rclcpp::Node & node, const Params & params,
    IMapStore & map_db,
    visual_slam::tracking::IStereoTriangulator & triangulator,
    visual_slam::tracking::DenseStereoMapper & dense_mapper,
    visual_slam::tracking::Initialization & initialization,
    visual_slam::tracking::PoseOptimization & pose_optimization,
    const ILocalRefinerFactory & refiner_factory,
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
  void storeDenseKeyframeCloud(const KeyframeJob & job);
  void publishDenseGlobalMap(const std_msgs::msg::Header & header);

  rclcpp::Node & node_;
  rclcpp::Logger logger_;
  rclcpp::Clock::SharedPtr clock_;
  Params params_;
  IMapStore & map_db_;
  visual_slam::tracking::IStereoTriangulator & triangulator_;
  visual_slam::tracking::DenseStereoMapper & dense_mapper_;
  visual_slam::tracking::Initialization & initialization_;
  visual_slam::tracking::PoseOptimization & pose_optimization_;
  const ILocalRefinerFactory & refiner_factory_;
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
  GlobalGraph global_graph_;
  LoopDetector loop_detector_;
  /** Per-keyframe dense clouds in keyframe-local frame (visualization only). */
  std::vector<std::pair<size_t, std::vector<DenseVizPoint>>> dense_keyframe_clouds_;
  size_t keyframes_since_dense_publish_{0};
};

}  // namespace visual_slam::map
