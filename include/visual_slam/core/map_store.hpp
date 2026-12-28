#pragma once

#include <mutex>
#include <optional>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#include "visual_slam/core/types.hpp"

namespace visual_slam
{

/** Keyframe id with its camera-to-world pose. */
using KeyframePose = std::pair<size_t, Eigen::Isometry3d>;

/** Mutex-guarded keyframes and landmarks. */
class MapStore
{
public:
  void addKeyframe(const Keyframe & keyframe);

  size_t keyframeCount() const;
  std::vector<Keyframe> allKeyframes() const;
  /** All keyframe poses in insertion order. */
  std::vector<KeyframePose> keyframePoses() const;
  std::optional<Eigen::Isometry3d> keyframePose(size_t keyframe_id) const;
  std::optional<KeyframePose> latestKeyframePose() const;

  /** Keyframes of the VIO window (debug output only). */
  void setActiveWindow(const std::vector<size_t> & keyframe_ids);
  std::unordered_set<size_t> activeWindowIds() const;

  /** Adds points; a known id gets the new position and descriptor and keeps its older observations. */
  void mergeMapPoints(const std::vector<MapPoint> & points);

  size_t mapPointCount() const;
  std::vector<MapPoint> allMapPoints() const;
  /** Descriptors of all points, one row per point. */
  cv::Mat mapPointDescriptors() const;
  /** Keyframes observing the point in this row of mapPointDescriptors(); rows never change their point. */
  std::vector<size_t> observersOf(size_t row) const;
  /** Points observed by one keyframe. */
  std::vector<MapPoint> mapPointsOf(size_t keyframe_id) const;
  /** Points observed by the active window. */
  std::vector<MapPoint> activeMapPoints() const;

  /** Applies per-keyframe world-frame deltas to the keyframes and to the points they created. */
  void applyCorrections(const std::unordered_map<size_t, Eigen::Isometry3d> & world_deltas);

private:
  mutable std::mutex mutex_;
  std::vector<Keyframe> keyframes_;
  std::vector<MapPoint> map_points_;
  std::unordered_set<size_t> active_window_ids_;
  std::unordered_map<size_t, size_t> keyframe_index_by_id_;
  std::unordered_map<size_t, size_t> map_point_index_by_id_;
  std::unordered_map<size_t, std::vector<size_t>> map_point_indices_by_keyframe_;
};

bool observedByAny(const MapPoint & point, const std::unordered_set<size_t> & keyframe_ids);

}  // namespace visual_slam
