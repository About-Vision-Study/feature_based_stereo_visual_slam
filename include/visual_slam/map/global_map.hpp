#pragma once

#include <mutex>
#include <optional>
#include <unordered_map>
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

  std::vector<Keyframe> recentKeyframes(size_t window_size) const;

  std::vector<Keyframe> allKeyframes() const;

  void addMapPoints(const std::vector<MapPoint> & points);

  void replaceMapPoints(const std::vector<MapPoint> & points);

  void setMapPoints(const std::vector<MapPoint> & points);

  std::vector<MapPoint> allMapPoints() const;

  void updateKeyframePoses(const std::vector<Keyframe> & keyframes);

private:
  mutable std::mutex mutex_;
  std::vector<Keyframe> keyframes_;
  std::vector<MapPoint> map_points_;
  std::unordered_map<size_t, size_t> keyframe_index_by_id_;
  std::unordered_map<size_t, size_t> map_point_index_by_id_;
};

} // namespace visual_slam::map
