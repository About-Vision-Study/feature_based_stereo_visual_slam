#pragma once

#include <mutex>
#include <optional>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#include "visual_slam/core/interfaces/map_store.hpp"
#include "visual_slam/core/keyframe.hpp"
#include "visual_slam/core/types.hpp"

namespace visual_slam::map
{

/** Mutex-guarded in-memory IMapStore implementation. */
class InMemoryMapStore : public IMapStore
{
public:
  void addKeyframe(const Keyframe & kf) override;

  std::optional<Keyframe> latestKeyframe() const override;

  std::optional<Eigen::Isometry3d> keyframePose(size_t keyframe_id) const override;

  std::vector<Keyframe> allKeyframes() const override;

  void setActiveWindow(const std::vector<size_t> & keyframe_ids) override;

  std::unordered_set<size_t> activeWindowIds() const override;

  std::vector<Keyframe> activeWindowKeyframes() const override;

  cv::Mat keyframeDescriptors(size_t keyframe_id) const override;

  void addMapPoints(const std::vector<MapPoint> & points) override;

  void replaceMapPoints(const std::vector<MapPoint> & points) override;

  void setMapPoints(const std::vector<MapPoint> & points) override;

  std::vector<MapPoint> allMapPoints() const override;

  void updateKeyframePoses(const std::vector<Keyframe> & keyframes) override;

private:
  mutable std::mutex mutex_;
  std::vector<Keyframe> keyframes_;
  std::vector<size_t> active_window_ids_;
  std::vector<MapPoint> map_points_;
  std::unordered_map<size_t, size_t> keyframe_index_by_id_;
  std::unordered_map<size_t, size_t> map_point_index_by_id_;
};

} // namespace visual_slam::map
