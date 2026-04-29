#include "visual_slam/frontend.hpp"

#include "visual_slam/backend.hpp"

Eigen::Matrix4f Frontend::processLidarFrame(
  const sensor_msgs::msg::PointCloud2 & msg, const Eigen::Matrix4f & current_pose, Backend & backend)
{
  (void)msg;
  return backend.getInitialGuessAndReset(current_pose);
}

Eigen::Matrix4f Frontend::processCameraFrame(
  const sensor_msgs::msg::Image & msg, const Eigen::Matrix4f & current_pose, Backend & backend)
{
  (void)msg;
  return backend.getInitialGuessAndReset(current_pose);
}
