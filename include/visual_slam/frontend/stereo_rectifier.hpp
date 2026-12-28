#pragma once

#include <vector>

#include <opencv2/core.hpp>
#include <rclcpp/logger.hpp>

#include "visual_slam/core/geometry.hpp"

namespace visual_slam
{

/** Owns the stereo calibration and optionally undistorts/rectifies raw images. */
class StereoRectifier
{
public:
  struct CameraCalibration
  {
    std::vector<double> raw_size;
    std::vector<double> rect_size;
    std::vector<double> k;
    std::vector<double> d;
    std::vector<double> r;
    std::vector<double> p;
  };

  struct Params
  {
    bool enable{false};
    CameraCalibration left;
    CameraCalibration right;
  };

  StereoRectifier(const Params & params, rclcpp::Logger logger);

  /** Rectifies both images in place (no-op when disabled); false when the calibration is incomplete. */
  bool rectify(cv::Mat & left, cv::Mat & right);

  const StereoCamera & camera() const;

private:
  struct Side
  {
    cv::Mat K;
    cv::Mat D;
    cv::Mat R;
    cv::Mat P;
    cv::Size raw_size;
    cv::Size rect_size;
    cv::Mat map1;
    cv::Mat map2;

    bool complete() const;
  };

  static Side loadSide(const CameraCalibration & calibration);
  void rectifySide(Side & side, const char * name, cv::Mat & image) const;

  rclcpp::Logger logger_;
  bool enable_{false};
  Side left_;
  Side right_;
  StereoCamera camera_;
};

}  // namespace visual_slam
