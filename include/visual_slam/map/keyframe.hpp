#pragma once

#include <Eigen/Dense>

namespace visual_slam::map
{

/** Map element plus simple distance-based keyframe selection. */
class Keyframe
{
public:
  size_t id{0};
  double stamp_sec{0.0};
  Eigen::Isometry3d pose{Eigen::Isometry3d::Identity()};

  Keyframe() = default;
  Keyframe(size_t id_in, double stamp_sec_in, Eigen::Isometry3d pose_in);

  static bool shouldCreateSuccessor(
    const Eigen::Isometry3d & current_pose, const Eigen::Isometry3d & last_keyframe_pose, double distance_m);
};

}  // namespace visual_slam::map
