#pragma once

#include <condition_variable>
#include <deque>
#include <functional>
#include <memory>
#include <mutex>
#include <optional>
#include <thread>
#include <vector>

#include <rclcpp/logger.hpp>

#include "visual_slam/core/map_store.hpp"
#include "visual_slam/interfaces/loop_detector.hpp"
#include "visual_slam/interfaces/pose_graph.hpp"

namespace visual_slam
{

struct KeyframeJob
{
  size_t keyframe_id{0};
  std::shared_ptr<const StereoFrame> frame;
  /** Camera body to VIO world; that world drifts, but is never corrected. */
  Eigen::Isometry3d vio_pose{Eigen::Isometry3d::Identity()};
  /** VIO edge: this camera body in the previous keyframe's, both as the window estimated them together. */
  Eigen::Isometry3d previous_to_current{Eigen::Isometry3d::Identity()};
  /** Vision was lost at some point since the previous keyframe. */
  bool imu_only{false};
  /** Landmarks seen by this keyframe and an earlier one, with positions in this camera body frame. */
  std::vector<MapPoint> landmarks;
  /** Keyframes in the VIO window. */
  std::vector<size_t> window_ids;
};

/** Mapping thread: adds the keyframes of the VIO to the map and the pose graph, and closes loops. */
class LocalMapping
{
public:
  /** Called on the mapping thread after every keyframe; caught_up: no other one is waiting. */
  using KeyframeCallback = std::function<void(const KeyframeJob &, bool caught_up)>;

  LocalMapping(const CameraRig & rig, MapStore & map, IPoseGraph & pose_graph, ILoopDetector & loop_detector, KeyframeCallback on_keyframe,
               rclcpp::Logger logger);
  ~LocalMapping();

  LocalMapping(const LocalMapping &) = delete;
  LocalMapping & operator=(const LocalMapping &) = delete;

  void start();
  /** Drains the queue and joins the thread. */
  void stop();
  void insertKeyframe(KeyframeJob job);

  /** VIO world -> map, as of the newest processed keyframe. */
  Eigen::Isometry3d mapFromVio() const;

private:
  void run();
  size_t pendingKeyframes() const;
  void processKeyframe(const KeyframeJob & job);
  void closeLoop(const Keyframe & keyframe);

  const CameraRig & rig_;
  MapStore & map_;
  IPoseGraph & pose_graph_;
  ILoopDetector & loop_detector_;
  KeyframeCallback on_keyframe_;
  rclcpp::Logger logger_;

  mutable std::mutex mutex_;
  std::condition_variable queue_cv_;
  std::deque<KeyframeJob> queue_;
  Eigen::Isometry3d map_from_vio_{Eigen::Isometry3d::Identity()};
  bool stop_requested_{false};
  std::thread thread_;
};

}  // namespace visual_slam
