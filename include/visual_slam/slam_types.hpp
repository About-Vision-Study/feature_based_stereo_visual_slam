#pragma once

#include <deque>
#include <array>
#include <mutex>
#include <optional>
#include <utility>
#include <vector>

#include <Eigen/Dense>
#include <gtsam/geometry/Pose3.h>

struct Frame
{
  size_t id{0};
  double stamp_sec{0.0};
  Eigen::Isometry3d pose{Eigen::Isometry3d::Identity()};
  int feature_count{0};
};

struct Keyframe
{
  size_t id{0};
  double stamp_sec{0.0};
  Eigen::Isometry3d pose{Eigen::Isometry3d::Identity()};
};

struct MapPoint
{
  size_t id{0};
  Eigen::Vector3d position{Eigen::Vector3d::Zero()};
  int observation_count{0};
  std::array<uint8_t, 32> descriptor{};
};

struct PoseGraphEdge
{
  size_t from{0};
  size_t to{0};
  gtsam::Pose3 relative_pose;
  bool is_loop{false};
};

class MapDatabase
{
public:
  void addKeyframe(const Keyframe & kf)
  {
    std::lock_guard<std::mutex> lock(mutex_);
    keyframes_.push_back(kf);
  }

  std::optional<Keyframe> latestKeyframe() const
  {
    std::lock_guard<std::mutex> lock(mutex_);
    if (keyframes_.empty()) {
      return std::nullopt;
    }
    return keyframes_.back();
  }

  std::vector<Keyframe> recentKeyframes(size_t window_size) const
  {
    std::lock_guard<std::mutex> lock(mutex_);
    if (keyframes_.empty()) {
      return {};
    }
    const size_t begin = keyframes_.size() > window_size ? keyframes_.size() - window_size : 0;
    return std::vector<Keyframe>(keyframes_.begin() + static_cast<long>(begin), keyframes_.end());
  }

  std::vector<Keyframe> allKeyframes() const
  {
    std::lock_guard<std::mutex> lock(mutex_);
    return keyframes_;
  }

  void addMapPoints(const std::vector<MapPoint> & points)
  {
    std::lock_guard<std::mutex> lock(mutex_);
    map_points_.insert(map_points_.end(), points.begin(), points.end());
  }

  std::vector<MapPoint> allMapPoints() const
  {
    std::lock_guard<std::mutex> lock(mutex_);
    return map_points_;
  }

  void updateKeyframePoses(const std::vector<Keyframe> & keyframes)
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

  void addPoseGraphEdge(const PoseGraphEdge & edge)
  {
    std::lock_guard<std::mutex> lock(mutex_);
    edges_.push_back(edge);
  }

  std::vector<PoseGraphEdge> poseGraphEdges() const
  {
    std::lock_guard<std::mutex> lock(mutex_);
    return edges_;
  }

private:
  mutable std::mutex mutex_;
  std::vector<Keyframe> keyframes_;
  std::vector<MapPoint> map_points_;
  std::vector<PoseGraphEdge> edges_;
};
