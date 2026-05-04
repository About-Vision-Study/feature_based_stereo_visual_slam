#include "visual_slam/map/submap.hpp"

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

}  // namespace visual_slam::map
