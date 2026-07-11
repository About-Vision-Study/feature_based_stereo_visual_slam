#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <unordered_map>
#include <vector>

#include <opencv2/core.hpp>
#include <rclcpp/logging.hpp>

#include "visual_slam/core/keyframe.hpp"
#include "visual_slam/core/types.hpp"

namespace visual_slam::util::submap
{

struct BundleAdjustmentObservation
{
  size_t keyframe_index{0};
  size_t map_point_index{0};
  cv::Point2f pixel;
};

inline rclcpp::Logger logger()
{
  return rclcpp::get_logger("visual_slam.submap");
}

inline std::vector<BundleAdjustmentObservation>
buildObservations(
  const std::vector<map::Keyframe> & keyframes,
  const std::vector<map::MapPoint> & map_points)
{
  std::vector<BundleAdjustmentObservation> observations;
  if (map_points.empty()) {
    return observations;
  }

  std::unordered_map<size_t, size_t> keyframe_indices;
  keyframe_indices.reserve(keyframes.size());
  for (size_t keyframe_index = 0; keyframe_index < keyframes.size();
    ++keyframe_index)
  {
    keyframe_indices.emplace(keyframes[keyframe_index].id, keyframe_index);
  }

  for (size_t map_point_index = 0; map_point_index < map_points.size();
    ++map_point_index)
  {
    for (const auto & observation : map_points[map_point_index].observations) {
      const auto keyframe_it = keyframe_indices.find(observation.keyframe_id);
      if (keyframe_it == keyframe_indices.end()) {
        continue;
      }
      observations.push_back(
        BundleAdjustmentObservation{
          keyframe_it->second, map_point_index, observation.pixel});
    }
  }
  return observations;
}

/**
 * Uniform-cell spatial index over a frame's keypoints. Lets map-point
 * projection search restrict descriptor matching to keypoints near the
 * projected pixel instead of brute-forcing the whole frame.
 */
class PixelGrid
{
public:
  explicit PixelGrid(
    const std::vector<cv::KeyPoint> & keypoints,
    float cell_size_px = 30.0F)
  : cell_size_px_(std::max(1.0F, cell_size_px))
  {
    cells_.reserve(keypoints.size());
    for (size_t i = 0; i < keypoints.size(); ++i) {
      cells_[cellKey(keypoints[i].pt)].push_back(i);
    }
  }

  std::vector<size_t> queryRadius(const cv::Point2f & center, float radius) const
  {
    std::vector<size_t> candidates;
    const int min_cx = cellIndex(center.x - radius);
    const int max_cx = cellIndex(center.x + radius);
    const int min_cy = cellIndex(center.y - radius);
    const int max_cy = cellIndex(center.y + radius);
    for (int cy = min_cy; cy <= max_cy; ++cy) {
      for (int cx = min_cx; cx <= max_cx; ++cx) {
        const auto it = cells_.find(cellKeyFromIndices(cx, cy));
        if (it == cells_.end()) {
          continue;
        }
        candidates.insert(candidates.end(), it->second.begin(), it->second.end());
      }
    }
    return candidates;
  }

private:
  int cellIndex(float value) const
  {
    return static_cast<int>(std::floor(value / cell_size_px_));
  }

  static int64_t cellKeyFromIndices(int cx, int cy)
  {
    return (static_cast<int64_t>(cx) << 32) ^ static_cast<uint32_t>(cy);
  }

  int64_t cellKey(const cv::Point2f & pt) const
  {
    return cellKeyFromIndices(cellIndex(pt.x), cellIndex(pt.y));
  }

  float cell_size_px_;
  std::unordered_map<int64_t, std::vector<size_t>> cells_;
};

} // namespace visual_slam::util::submap
