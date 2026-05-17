#pragma once

#include <mutex>
#include <optional>
#include <vector>

#include "visual_slam/map/keyframe.hpp"
#include "visual_slam/map/types.hpp"

namespace visual_slam::map
{

/** Thread-safe store for keyframes, landmarks, and pose-graph edges (global map). */
class GlobalMap
{
public:
  void addKeyframe(const Keyframe & kf);

  std::optional<Keyframe> latestKeyframe() const;

  std::vector<Keyframe> recentKeyframes(size_t window_size) const;

  std::vector<Keyframe> allKeyframes() const;

  void addMapPoints(const std::vector<MapPoint> & points);

  std::vector<MapPoint> allMapPoints() const;

  void updateKeyframePoses(const std::vector<Keyframe> & keyframes);

  void addPoseGraphEdge(const PoseGraphEdge & edge);

  std::vector<PoseGraphEdge> poseGraphEdges() const;

  bool hasPoseGraphEdge(size_t from, size_t to, bool loop_only = false) const;

private:
  mutable std::mutex mutex_;
  std::vector<Keyframe> keyframes_;
  std::vector<MapPoint> map_points_;
  std::vector<PoseGraphEdge> edges_;
};

}  // namespace visual_slam::map
