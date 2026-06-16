#include "visual_slam/map/global_map.hpp"

namespace visual_slam::map
{

void GlobalMap::addKeyframe(const Keyframe & kf)
{
  std::lock_guard<std::mutex> lock(mutex_);
  keyframes_.push_back(kf);
}

std::optional<Keyframe> GlobalMap::latestKeyframe() const
{
  std::lock_guard<std::mutex> lock(mutex_);
  if (keyframes_.empty()) {
    return std::nullopt;
  }
  return keyframes_.back();
}

std::vector<Keyframe> GlobalMap::recentKeyframes(size_t window_size) const
{
  std::lock_guard<std::mutex> lock(mutex_);
  if (keyframes_.empty()) {
    return {};
  }
  const size_t begin =
    keyframes_.size() > window_size ? keyframes_.size() - window_size : 0;
  return std::vector<Keyframe>(
    keyframes_.begin() + static_cast<long>(begin),
    keyframes_.end());
}

std::vector<Keyframe> GlobalMap::allKeyframes() const
{
  std::lock_guard<std::mutex> lock(mutex_);
  return keyframes_;
}

void GlobalMap::addMapPoints(const std::vector<MapPoint> & points)
{
  std::lock_guard<std::mutex> lock(mutex_);
  map_points_.insert(map_points_.end(), points.begin(), points.end());
}

void GlobalMap::replaceMapPoints(const std::vector<MapPoint> & points)
{
  std::lock_guard<std::mutex> lock(mutex_);
  for (const auto & updated : points) {
    for (auto & existing : map_points_) {
      if (existing.id == updated.id) {
        existing = updated;
        break;
      }
    }
  }
}

void GlobalMap::setMapPoints(const std::vector<MapPoint> & points)
{
  std::lock_guard<std::mutex> lock(mutex_);
  map_points_ = points;
}

std::vector<MapPoint> GlobalMap::allMapPoints() const
{
  std::lock_guard<std::mutex> lock(mutex_);
  return map_points_;
}

void GlobalMap::updateKeyframePoses(const std::vector<Keyframe> & keyframes)
{
  std::lock_guard<std::mutex> lock(mutex_);
  for (const auto & updated : keyframes) {
    for (auto & existing : keyframes_) {
      if (existing.id == updated.id) {
        existing.pose = updated.pose;
        break;
      }
    }
  }
}

} // namespace visual_slam::map
