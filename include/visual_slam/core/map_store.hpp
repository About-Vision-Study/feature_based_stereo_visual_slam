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

/** Mutex-guarded keyframes and landmarks shared by the tracking and mapping threads. */
class MapStore
{
public:
  void addKeyframe(const Keyframe & keyframe);
  void updateKeyframePoses(const std::vector<KeyframePose> & poses);

  size_t keyframeCount() const;
  std::vector<Keyframe> allKeyframes() const;
  /** All keyframe poses in insertion order. */
  std::vector<KeyframePose> keyframePoses() const;
  std::optional<Eigen::Isometry3d> keyframePose(size_t keyframe_id) const;
  std::optional<KeyframePose> latestKeyframePose() const;
  std::shared_ptr<const Features> keyframeFeatures(size_t keyframe_id) const;

  /** The active submap window: the single source of truth for tracking, matching and debug output. */
  void setActiveWindow(const std::vector<size_t> & keyframe_ids);
  std::unordered_set<size_t> activeWindowIds() const;

  void addMapPoints(const std::vector<MapPoint> & points);
  /** Overwrites the points whose ids already exist. */
  void replaceMapPoints(const std::vector<MapPoint> & points);
  /** Replaces the whole point set. */
  void setMapPoints(std::vector<MapPoint> points);

  size_t mapPointCount() const;
  std::vector<MapPoint> allMapPoints() const;
  /** Points observed by the active window; every point before the first window is set. */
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
};

bool observedByAny(const MapPoint & point, const std::unordered_set<size_t> & keyframe_ids);

}  // namespace visual_slam
