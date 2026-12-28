#include "visual_slam/core/map_store.hpp"

#include <algorithm>
#include <iterator>

#include "visual_slam/core/matching.hpp"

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

void MapStore::mergeMapPoints(const std::vector<MapPoint> & points)
{
  std::lock_guard<std::mutex> lock(mutex_);
  for(const auto & point : points)
  {
    const auto [it, is_new] = map_point_index_by_id_.emplace(point.id, map_points_.size());
    if(is_new)
    {
      map_points_.push_back(point);
      for(const auto & observation : point.observations)
      {
        map_point_indices_by_keyframe_[observation.keyframe_id].push_back(it->second);
      }
      continue;
    }
    MapPoint & known = map_points_[it->second];
    known.position = point.position;
    known.descriptor = point.descriptor;
    for(const auto & observation : point.observations)
    {
      if(!observedByAny(known, {observation.keyframe_id}))
      {
        known.observations.push_back(observation);
        map_point_indices_by_keyframe_[observation.keyframe_id].push_back(it->second);
      }
    }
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

cv::Mat MapStore::mapPointDescriptors() const
{
  std::lock_guard<std::mutex> lock(mutex_);
  std::vector<const Descriptor *> descriptors;
  std::transform(map_points_.begin(), map_points_.end(), std::back_inserter(descriptors), [](const MapPoint & point) { return &point.descriptor; });
  return descriptorsToMat(descriptors);
}

std::vector<size_t> MapStore::observersOf(size_t row) const
{
  std::lock_guard<std::mutex> lock(mutex_);
  std::vector<size_t> keyframe_ids;
  for(const auto & observation : map_points_.at(row).observations)
  {
    keyframe_ids.push_back(observation.keyframe_id);
  }
  return keyframe_ids;
}

std::vector<MapPoint> MapStore::mapPointsOf(size_t keyframe_id) const
{
  std::lock_guard<std::mutex> lock(mutex_);
  std::vector<MapPoint> points;
  const auto it = map_point_indices_by_keyframe_.find(keyframe_id);
  if(it != map_point_indices_by_keyframe_.end())
  {
    std::transform(it->second.begin(), it->second.end(), std::back_inserter(points), [this](size_t index) { return map_points_[index]; });
  }
  return points;
}

std::vector<MapPoint> MapStore::activeMapPoints() const
{
  std::lock_guard<std::mutex> lock(mutex_);
  std::unordered_set<size_t> indices;
  for(const size_t id : active_window_ids_)
  {
    const auto it = map_point_indices_by_keyframe_.find(id);
    if(it != map_point_indices_by_keyframe_.end())
    {
      indices.insert(it->second.begin(), it->second.end());
    }
  }
  std::vector<MapPoint> points;
  std::transform(indices.begin(), indices.end(), std::back_inserter(points), [this](size_t index) { return map_points_[index]; });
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
