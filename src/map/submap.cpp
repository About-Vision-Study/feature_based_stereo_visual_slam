#include "visual_slam/map/submap.hpp"

#include <unordered_set>

#include "visual_slam/map/global_map.hpp"

namespace visual_slam::map
{

Submap::Submap(int window_size) : window_size_(window_size) {}

void Submap::runFullBundleAdjustment(GlobalMap & map_db) const
{
  auto submap_keyframes = map_db.recentKeyframes(static_cast<size_t>(window_size_));
  if (submap_keyframes.size() < 2) {
    return;
  }

  for (size_t i = 1; i < submap_keyframes.size(); ++i) {
    const Eigen::Vector3d prev = submap_keyframes[i - 1].pose.translation();
    const Eigen::Vector3d curr = submap_keyframes[i].pose.translation();
    submap_keyframes[i].pose.translation() = 0.7 * curr + 0.3 * prev;
  }

  map_db.updateKeyframePoses(submap_keyframes);
}

std::vector<MapPoint> Submap::activeMapPoints(const GlobalMap & map_db) const
{
  const auto keyframes = map_db.recentKeyframes(static_cast<size_t>(window_size_));
  const auto all_points = map_db.allMapPoints();
  if (keyframes.empty()) {
    return all_points;
  }

  std::unordered_set<size_t> active_keyframe_ids;
  active_keyframe_ids.reserve(keyframes.size());
  for (const auto & keyframe : keyframes) {
    active_keyframe_ids.insert(keyframe.id);
  }

  std::vector<MapPoint> active_points;
  active_points.reserve(all_points.size());
  for (const auto & point : all_points) {
    if (active_keyframe_ids.find(point.source_keyframe_id) != active_keyframe_ids.end()) {
      active_points.push_back(point);
    }
  }
  return active_points.empty() ? all_points : active_points;
}

}  // namespace visual_slam::map
