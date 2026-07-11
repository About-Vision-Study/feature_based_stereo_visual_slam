#pragma once

#include <string>
#include <vector>

#include <rclcpp/rclcpp.hpp>

#include "visual_slam/modules/camera/stereo_rectifier.hpp"
#include "visual_slam/ros/params/declare_util.hpp"

namespace visual_slam::params
{

inline camera::StereoRectifier::Params loadRectifierParams(rclcpp::Node & node)
{
  const auto load_side =
    [&node](const std::string & prefix) {
      camera::StereoRectifier::CameraCalibration calibration;
      const std::vector<double> empty;
      calibration.raw_size =
        declareAndGet<std::vector<double>>(node, prefix + ".size", empty);
      calibration.rect_size =
        declareAndGet<std::vector<double>>(node, prefix + ".rect_size", empty);
      calibration.k = declareAndGet<std::vector<double>>(node, prefix + ".k", empty);
      calibration.d = declareAndGet<std::vector<double>>(node, prefix + ".d", empty);
      calibration.r = declareAndGet<std::vector<double>>(node, prefix + ".r", empty);
      calibration.p = declareAndGet<std::vector<double>>(node, prefix + ".p", empty);
      return calibration;
    };

  camera::StereoRectifier::Params p;
  p.enable = declareAndGet<bool>(node, "tracking.rectification.enable", false);
  p.left = load_side("tracking.rectification.left");
  p.right = load_side("tracking.rectification.right");
  return p;
}

}  // namespace visual_slam::params
