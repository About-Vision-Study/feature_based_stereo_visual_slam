#pragma once

#include <mutex>
#include <optional>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#include "visual_slam/map/keyframe.hpp"
#include "visual_slam/map/types.hpp"

namespace visual_slam::map
{

/** Thread-safe store for keyframes and landmarks. */
class GlobalMap
{
public:
  void addKeyframe(const Keyframe & kf);

  std::optional<Keyframe> latestKeyframe() const;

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
   * Descriptor matrix of one keyframe (empty Mat if unknown). Returns a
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
