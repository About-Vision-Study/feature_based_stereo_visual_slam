#pragma once

#include <string>
#include <vector>

#include <opencv2/core.hpp>
#include <rclcpp/logger.hpp>
#include <sensor_msgs/msg/image.hpp>

namespace visual_slam::camera
{

/**
 * Owns the stereo calibration and turns raw synchronized images into the
 * rectified pair the rest of the pipeline consumes. Also the single owner of
 * the rectified projection matrices (P_left / P_right).
 */
class StereoRectifier
{
public:
  /** Raw calibration arrays for one camera, as loaded from parameters. */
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

  /** Rectifies both images (pass-through copies when rectification is off). */
  bool rectifyPair(
    const sensor_msgs::msg::Image & left_raw,
    const sensor_msgs::msg::Image & right_raw,
    sensor_msgs::msg::Image & left_out, sensor_msgs::msg::Image & right_out);

  const cv::Mat & leftProjection() const {return left_.P;}
  const cv::Mat & rightProjection() const {return right_.P;}

  /** True once both 3x4 projection matrices are usable for stereo depth. */
  bool projectionsValid() const;

private:
  struct Side
  {
    cv::Mat K;
    cv::Mat D;
    cv::Mat R;
    cv::Mat P;
    cv::Mat map1;
    cv::Mat map2;
    cv::Size cached_map_size;
    cv::Size output_size;
    cv::Size expected_input_size;
    bool ready{false};
  };

  void loadSide(
    const CameraCalibration & calibration, bool require_full_calibration,
    Side & side);
  bool rectifyOne(
    const sensor_msgs::msg::Image & src, Side & side, const char * name,
    sensor_msgs::msg::Image & rectified);

  rclcpp::Logger logger_;
  bool enable_{false};
  bool rectification_logged_{false};
  Side left_;
  Side right_;
};

}  // namespace visual_slam::camera
