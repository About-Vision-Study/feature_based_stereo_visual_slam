#pragma once

#include <string>

#include <opencv2/core.hpp>
#include <sensor_msgs/msg/image.hpp>

namespace visual_slam
{

/** Copies a ROS image into `encoding` (e.g. mono8, bgr8); empty Mat when it cannot be converted. */
cv::Mat convertImage(const sensor_msgs::msg::Image & msg, const std::string & encoding);

}  // namespace visual_slam
