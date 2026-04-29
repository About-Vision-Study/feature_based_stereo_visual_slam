#pragma once

#include <Eigen/Dense>

#include <sensor_msgs/msg/image.hpp>
#include <sensor_msgs/msg/point_cloud2.hpp>

class Backend;

class Frontend
{
public:
  Frontend() = default;

  Eigen::Matrix4f processLidarFrame(
    const sensor_msgs::msg::PointCloud2 & msg, const Eigen::Matrix4f & current_pose, Backend & backend);

  Eigen::Matrix4f processCameraFrame(
    const sensor_msgs::msg::Image & msg, const Eigen::Matrix4f & current_pose, Backend & backend);
};
