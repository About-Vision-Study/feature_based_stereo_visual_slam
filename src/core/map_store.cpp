#include "visual_slam/core/map_store.hpp"

#include <algorithm>

namespace visual_slam::map
{

void MapStore::addKeyframe(const Keyframe & kf)
{
  std::lock_guard<std::mutex> lock(mutex_);
  keyframe_index_by_id_[kf.id] = keyframes_.size();
  keyframes_.push_back(kf);
}

std::optional<Keyframe> MapStore::latestKeyframe() const
{
  std::lock_guard<std::mutex> lock(mutex_);
  if (keyframes_.empty()) {
    return std::nullopt;
  }
  return keyframes_.back();
}

std::optional<Eigen::Isometry3d> MapStore::keyframePose(size_t keyframe_id) const
{
  std::lock_guard<std::mutex> lock(mutex_);
  const auto index_it = keyframe_index_by_id_.find(keyframe_id);
  if (index_it == keyframe_index_by_id_.end()) {
    return std::nullopt;
  }
  return keyframes_[index_it->second].pose;
}

std::vector<Keyframe> MapStore::allKeyframes() const
{
  std::lock_guard<std::mutex> lock(mutex_);
  return keyframes_;
}

void MapStore::setActiveWindow(const std::vector<size_t> & keyframe_ids)
{
  std::lock_guard<std::mutex> lock(mutex_);
  active_window_ids_ = keyframe_ids;
}

std::unordered_set<size_t> MapStore::activeWindowIds() const
{
  std::lock_guard<std::mutex> lock(mutex_);
  return std::unordered_set<size_t>(
    active_window_ids_.begin(), active_window_ids_.end());
}

std::vector<Keyframe> MapStore::activeWindowKeyframes() const
{
  std::lock_guard<std::mutex> lock(mutex_);
  std::vector<Keyframe> window;
  window.reserve(active_window_ids_.size());
  for (const size_t keyframe_id : active_window_ids_) {
    const auto index_it = keyframe_index_by_id_.find(keyframe_id);
    if (index_it != keyframe_index_by_id_.end()) {
      window.push_back(keyframes_[index_it->second]);
    }
  }
  return window;
}

cv::Mat MapStore::keyframeDescriptors(size_t keyframe_id) const
{
  std::lock_guard<std::mutex> lock(mutex_);
  const auto index_it = keyframe_index_by_id_.find(keyframe_id);
  if (index_it == keyframe_index_by_id_.end()) {
    return {};
  }
  return keyframes_[index_it->second].descriptors;
}

void MapStore::addMapPoints(const std::vector<MapPoint> & points)
{
  std::lock_guard<std::mutex> lock(mutex_);
  for (const auto & point : points) {
    map_point_index_by_id_[point.id] = map_points_.size();
    map_points_.push_back(point);
  }
}

void MapStore::replaceMapPoints(const std::vector<MapPoint> & points)
{
  std::lock_guard<std::mutex> lock(mutex_);
  for (const auto & updated : points) {
    const auto index_it = map_point_index_by_id_.find(updated.id);
    if (index_it != map_point_index_by_id_.end()) {
      map_points_[index_it->second] = updated;
    }
  }
}

void MapStore::setMapPoints(const std::vector<MapPoint> & points)
{
  std::lock_guard<std::mutex> lock(mutex_);
  map_points_ = points;
  map_point_index_by_id_.clear();
  map_point_index_by_id_.reserve(map_points_.size());
  for (size_t i = 0; i < map_points_.size(); ++i) {
    map_point_index_by_id_[map_points_[i].id] = i;
  }
}

std::vector<MapPoint> MapStore::allMapPoints() const
{
  std::lock_guard<std::mutex> lock(mutex_);
  return map_points_;
}

std::vector<MapPoint> MapStore::activeMapPoints() const
{
  std::lock_guard<std::mutex> lock(mutex_);
  // Startup fallback: until LocalMapping stores the first window, the map
  // holds at most the initial keyframe's points, so "everything" is correct.
  if (active_window_ids_.empty()) {
    return map_points_;
  }

  const std::unordered_set<size_t> window_ids(
    active_window_ids_.begin(), active_window_ids_.end());
  std::vector<MapPoint> active_points;
  active_points.reserve(map_points_.size());
  for (const auto & point : map_points_) {
    const bool observed_in_window = std::any_of(
      point.observations.begin(), point.observations.end(),
      [&window_ids](const Observation & observation) {
        return window_ids.count(observation.keyframe_id) > 0;
      });
    if (observed_in_window) {
      active_points.push_back(point);
    }
  }
  return active_points;
}

void MapStore::updateKeyframePoses(const std::vector<Keyframe> & keyframes)
{
  std::lock_guard<std::mutex> lock(mutex_);
  for (const auto & updated : keyframes) {
    const auto index_it = keyframe_index_by_id_.find(updated.id);
    if (index_it != keyframe_index_by_id_.end()) {
      keyframes_[index_it->second].pose = updated.pose;
    }
  }
}

} // namespace visual_slam::map
