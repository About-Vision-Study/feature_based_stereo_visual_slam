#pragma once

#include <mutex>
#include <optional>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#include <opencv2/core.hpp>

#include "visual_slam/core/keyframe.hpp"
#include "visual_slam/core/types.hpp"

namespace visual_slam::map
{

/**
 * Mutex-guarded in-memory store for keyframes and landmarks — the shared
 * state between the tracking (callback) thread and the LocalMapping thread.
 * Safe to call from both threads concurrently.
 */
class MapStore
{
public:
  void addKeyframe(const Keyframe & kf);

  std::optional<Keyframe> latestKeyframe() const;

  /**
   * Current pose (cam-body-to-world) of one keyframe, or nullopt if unknown.
   * Cheap lookup for callers that only need the pose (e.g. the tracking
   * frontend re-anchoring after BA / loop-closure corrections).
   */
  std::optional<Eigen::Isometry3d> keyframePose(size_t keyframe_id) const;

  std::vector<Keyframe> allKeyframes() const;

  /**
   * Publish the covisibility window LocalMapping computed on the last
   * keyframe insertion. Single source of truth for "the active submap":
   * tracking, existing-point matching, and debug publishing all read this
   * instead of re-running the covisibility scan (and possibly disagreeing
   * about hysteresis).
   */
  void setActiveWindow(const std::vector<size_t> & keyframe_ids);

  std::unordered_set<size_t> activeWindowIds() const;

  /** Window keyframes in stored order (empty until the first insertion). */
  std::vector<Keyframe> activeWindowKeyframes() const;

  /**
   * Map points observed by at least one active-window keyframe — the point
   * set per-frame tracking associates against. Before the first insertion
   * stores a window (startup) every point is returned.
   */
  std::vector<MapPoint> activeMapPoints() const;

  /**
   * Descriptor matrix of one keyframe (empty Mat if unknown). May return a
   * shallow cv::Mat header: keyframe descriptors are immutable after
   * insertion, so sharing the buffer across threads is safe and avoids
   * copying the whole Keyframe (keypoints, BoW words) per lookup.
   */
  cv::Mat keyframeDescriptors(size_t keyframe_id) const;

  void addMapPoints(const std::vector<MapPoint> & points);

  void replaceMapPoints(const std::vector<MapPoint> & points);

  void setMapPoints(const std::vector<MapPoint> & points);

  std::vector<MapPoint> allMapPoints() const;

  void updateKeyframePoses(const std::vector<Keyframe> & keyframes);

private:
  mutable std::mutex mutex_;
  std::vector<Keyframe> keyframes_;
  std::vector<size_t> active_window_ids_;
  std::vector<MapPoint> map_points_;
  std::unordered_map<size_t, size_t> keyframe_index_by_id_;
  std::unordered_map<size_t, size_t> map_point_index_by_id_;
};

} // namespace visual_slam::map
