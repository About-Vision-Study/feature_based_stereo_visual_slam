#pragma once

#include <array>
#include <cstddef>

#include <Eigen/Dense>
#include <gtsam/geometry/Pose3.h>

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
};

struct PoseGraphEdge
{
  size_t from{0};
  size_t to{0};
  gtsam::Pose3 relative_pose;
  bool is_loop{false};
};

}  // namespace visual_slam::map
