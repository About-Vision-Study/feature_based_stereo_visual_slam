#pragma once

#include <string>

#include <rclcpp/rclcpp.hpp>

namespace visual_slam::params
{

/**
 * Declares (once) and reads one ROS parameter. Loaders for different modules
 * share raw parameter domains (e.g. tracking.stereo.*), so every read goes
 * through this guard to stay order-independent instead of assuming a single
 * central declaration point.
 */
template<typename T>
T declareAndGet(rclcpp::Node & node, const std::string & name, const T & default_value)
{
  if (!node.has_parameter(name)) {
    node.declare_parameter<T>(name, default_value);
  }
  T value = default_value;
  node.get_parameter(name, value);
  return value;
}

}  // namespace visual_slam::params
