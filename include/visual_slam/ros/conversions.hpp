#pragma once

#include <Eigen/Dense>
#include <geometry_msgs/msg/point.hpp>
#include <geometry_msgs/msg/pose.hpp>

namespace visual_slam
{

inline geometry_msgs::msg::Point toPointMsg(const Eigen::Vector3d & position)
{
  geometry_msgs::msg::Point msg;
  msg.x = position.x();
  msg.y = position.y();
  msg.z = position.z();
  return msg;
}

inline geometry_msgs::msg::Pose toPoseMsg(const Eigen::Isometry3d & pose)
{
  const Eigen::Quaterniond q = Eigen::Quaterniond(pose.linear()).normalized();
  geometry_msgs::msg::Pose msg;
  msg.position = toPointMsg(pose.translation());
  msg.orientation.x = q.x();
  msg.orientation.y = q.y();
  msg.orientation.z = q.z();
  msg.orientation.w = q.w();
  return msg;
}

}  // namespace visual_slam
