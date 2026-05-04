#include "visual_slam/map/keyframe.hpp"

namespace visual_slam::map
{

Keyframe::Keyframe(size_t id_in, double stamp_sec_in, Eigen::Isometry3d pose_in)
: id(id_in), stamp_sec(stamp_sec_in), pose(std::move(pose_in))
{
}

bool Keyframe::shouldCreateSuccessor(
  const Eigen::Isometry3d & current_pose, const Eigen::Isometry3d & last_keyframe_pose, double distance_m)
{
  return (current_pose.translation() - last_keyframe_pose.translation()).norm() >= distance_m;
}

}  // namespace visual_slam::map
