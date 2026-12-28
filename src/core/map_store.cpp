#include "visual_slam/core/map_store.hpp"

#include <algorithm>

namespace visual_slam
{

bool observedByAny(const MapPoint & point, const std::unordered_set<size_t> & keyframe_ids)
{
  return std::any_of(point.observations.begin(), point.observations.end(),
                     [&](const Observation & observation) { return keyframe_ids.count(observation.keyframe_id) > 0; });
}

void MapStore::addKeyframe(const Keyframe & keyframe)
{
  std::lock_guard<std::mutex> lock(mutex_);
  keyframe_index_by_id_[keyframe.id] = keyframes_.size();
  keyframes_.push_back(keyframe);
}

void MapStore::updateKeyframePoses(const std::vector<KeyframePose> & poses)
{
  std::lock_guard<std::mutex> lock(mutex_);
  for(const auto & [id, pose] : poses)
  {
    const auto it = keyframe_index_by_id_.find(id);
    if(it != keyframe_index_by_id_.end())
    {
      keyframes_[it->second].pose = pose;
    }
  }
}

size_t MapStore::keyframeCount() const
{
  std::lock_guard<std::mutex> lock(mutex_);
  return keyframes_.size();
}

std::vector<Keyframe> MapStore::allKeyframes() const
{
  std::lock_guard<std::mutex> lock(mutex_);
  return keyframes_;
}

std::vector<KeyframePose> MapStore::keyframePoses() const
{
  std::lock_guard<std::mutex> lock(mutex_);
  std::vector<KeyframePose> poses;
  poses.reserve(keyframes_.size());
  for(const auto & keyframe : keyframes_)
  {
    poses.emplace_back(keyframe.id, keyframe.pose);
  }
  return poses;
}

std::optional<Eigen::Isometry3d> MapStore::keyframePose(size_t keyframe_id) const
{
  std::lock_guard<std::mutex> lock(mutex_);
  const auto it = keyframe_index_by_id_.find(keyframe_id);
  if(it == keyframe_index_by_id_.end())
  {
    return std::nullopt;
  }
  return keyframes_[it->second].pose;
}

std::optional<KeyframePose> MapStore::latestKeyframePose() const
{
  std::lock_guard<std::mutex> lock(mutex_);
  if(keyframes_.empty())
  {
    return std::nullopt;
  }
  return KeyframePose(keyframes_.back().id, keyframes_.back().pose);
}

std::shared_ptr<const Features> MapStore::keyframeFeatures(size_t keyframe_id) const
{
  std::lock_guard<std::mutex> lock(mutex_);
  const auto it = keyframe_index_by_id_.find(keyframe_id);
  if(it == keyframe_index_by_id_.end())
  {
    return nullptr;
  }
  return keyframes_[it->second].features;
}

void MapStore::setActiveWindow(const std::vector<size_t> & keyframe_ids)
{
  std::lock_guard<std::mutex> lock(mutex_);
  active_window_ids_ = {keyframe_ids.begin(), keyframe_ids.end()};
}

std::unordered_set<size_t> MapStore::activeWindowIds() const
{
  std::lock_guard<std::mutex> lock(mutex_);
  return active_window_ids_;
}

void MapStore::addMapPoints(const std::vector<MapPoint> & points)
{
  std::lock_guard<std::mutex> lock(mutex_);
  for(const auto & point : points)
  {
    map_point_index_by_id_[point.id] = map_points_.size();
    map_points_.push_back(point);
  }
}

void MapStore::replaceMapPoints(const std::vector<MapPoint> & points)
{
  std::lock_guard<std::mutex> lock(mutex_);
  for(const auto & point : points)
  {
    const auto it = map_point_index_by_id_.find(point.id);
    if(it != map_point_index_by_id_.end())
    {
      map_points_[it->second] = point;
    }
  }
}

void MapStore::setMapPoints(std::vector<MapPoint> points)
{
  std::lock_guard<std::mutex> lock(mutex_);
  map_points_ = std::move(points);
  map_point_index_by_id_.clear();
  for(size_t i = 0; i < map_points_.size(); ++i)
  {
    map_point_index_by_id_[map_points_[i].id] = i;
  }
}

size_t MapStore::mapPointCount() const
{
  std::lock_guard<std::mutex> lock(mutex_);
  return map_points_.size();
}

std::vector<MapPoint> MapStore::allMapPoints() const
{
  std::lock_guard<std::mutex> lock(mutex_);
  return map_points_;
}

std::vector<MapPoint> MapStore::activeMapPoints() const
{
  std::lock_guard<std::mutex> lock(mutex_);
  if(active_window_ids_.empty())
  {
    return map_points_;
  }
  std::vector<MapPoint> points;
  std::copy_if(map_points_.begin(), map_points_.end(), std::back_inserter(points),
               [this](const MapPoint & point) { return observedByAny(point, active_window_ids_); });
  return points;
}

void MapStore::applyCorrections(const std::unordered_map<size_t, Eigen::Isometry3d> & world_deltas)
{
  std::lock_guard<std::mutex> lock(mutex_);
  for(auto & keyframe : keyframes_)
  {
    const auto it = world_deltas.find(keyframe.id);
    if(it != world_deltas.end())
    {
      keyframe.pose = it->second * keyframe.pose;
    }
  }
  for(auto & point : map_points_)
  {
    const auto it = world_deltas.find(point.source_keyframe_id);
    if(it != world_deltas.end())
    {
      point.position = it->second * point.position;
    }
  }
}

}  // namespace visual_slam
