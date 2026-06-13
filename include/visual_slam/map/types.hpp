#pragma once

#include <array>
#include <cstddef>

#include <Eigen/Dense>

namespace visual_slam::map
{

struct Frame
{
  size_t id{0};
  double stamp_sec{0.0};
  Eigen::Isometry3d pose{Eigen::Isometry3d::Identity()};
  int feature_count{0};
};

struct MapPoint
{
  size_t id{0};
  size_t source_keyframe_id{0};
  Eigen::Vector3d position{Eigen::Vector3d::Zero()};
  int observation_count{0};
  std::array<uint8_t, 32> descriptor{};
  uint8_t r{255};
  uint8_t g{255};
  uint8_t b{255};
};

}  // namespace visual_slam::map
