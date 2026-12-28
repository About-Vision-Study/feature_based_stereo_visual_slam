#pragma once

#include <atomic>
#include <condition_variable>
#include <deque>
#include <functional>
#include <memory>
#include <mutex>
#include <thread>
#include <vector>

#include <rclcpp/logger.hpp>

#include "visual_slam/backend/local_bundle_adjustment.hpp"
#include "visual_slam/backend/submap.hpp"
#include "visual_slam/core/map_store.hpp"
#include "visual_slam/interfaces/loop_detector.hpp"
#include "visual_slam/interfaces/pose_graph.hpp"

namespace visual_slam
{

struct KeyframeJob
{
  size_t keyframe_id{0};
  Eigen::Isometry3d world_to_cam{Eigen::Isometry3d::Identity()};
  std::shared_ptr<const StereoFrame> frame;
};

/** Mapping thread: turns queued keyframes into map points, runs local BA and closes loops. */
class LocalMapping
{
public:
  struct Params
  {
    int max_pending_keyframes{8};
    size_t min_initial_map_points{10};
    double min_depth_m{0.3};
    double max_depth_m{60.0};
    /** New points must lie within median depth / ratio .. median depth * ratio; <= 1 disables. */
    double median_span_ratio{6.0};
    /** Largest accepted sigma_z / z for a 1 px disparity error; <= 0 disables. */
    double max_depth_uncertainty_ratio{0.10};
  };

  /** Called on the mapping thread after every accepted keyframe. */
  using KeyframeCallback = std::function<void(const KeyframeJob &)>;

  LocalMapping(const Params & params, const StereoCamera & camera, MapStore & map, const Submap & submap, const LocalBundleAdjustment & local_ba,
               IPoseGraph & pose_graph, ILoopDetector & loop_detector, KeyframeCallback on_keyframe, rclcpp::Logger logger);
  ~LocalMapping();

  LocalMapping(const LocalMapping &) = delete;
  LocalMapping & operator=(const LocalMapping &) = delete;

  void start();
  /** Drains the queue and joins the thread. */
  void stop();
  void insertKeyframe(KeyframeJob job);

  bool initialized() const;
  /** True when the map is still empty and no attempt is in flight. */
  bool readyForInitialKeyframe() const;

private:
  void run();
  bool initializeMap(const KeyframeJob & job);
  bool processKeyframe(const KeyframeJob & job);
  void closeLoop(Keyframe keyframe);

  /** World-frame map points from the frame's stereo points, restricted to `eligible` features (empty = all). */
  std::vector<MapPoint> createMapPoints(const KeyframeJob & job, const std::vector<bool> & eligible);

  Params params_;
  const StereoCamera & camera_;
  MapStore & map_;
  const Submap & submap_;
  const LocalBundleAdjustment & local_ba_;
  IPoseGraph & pose_graph_;
  ILoopDetector & loop_detector_;
  KeyframeCallback on_keyframe_;
  rclcpp::Logger logger_;

  std::mutex queue_mutex_;
  std::condition_variable queue_cv_;
  std::deque<KeyframeJob> queue_;
  bool stop_requested_{false};
  std::thread thread_;

  std::atomic<bool> initialized_{false};
  /** Jobs queued or being processed. */
  std::atomic<int> jobs_in_flight_{0};
  size_t next_map_point_id_{0};
  size_t dropped_keyframes_{0};
};

}  // namespace visual_slam
