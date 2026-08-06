#pragma once

#include <array>
#include <cstdint>
#include <cstring>
#include <string>

#include <Eigen/Dense>
#include <cv_bridge/cv_bridge.h>
#include <opencv2/core.hpp>
#include <opencv2/imgproc.hpp>
#include <rclcpp/logging.hpp>
#include <sensor_msgs/image_encodings.hpp>
#include <sensor_msgs/msg/image.hpp>

namespace visual_slam::util::feature
{

struct StereoMapPointBinStats
{
  size_t matched{0};
  size_t rejected_descriptor{0};
  size_t rejected_vertical{0};
  size_t rejected_non_positive_disparity{0};
  size_t rejected_invalid_depth{0};
  size_t accepted{0};
};

inline rclcpp::Logger logger()
{
  return rclcpp::get_logger("visual_slam.feature");
}

inline bool imageToGray8(const sensor_msgs::msg::Image & msg, cv::Mat & gray)
{
  cv_bridge::CvImageConstPtr cv_ptr;
  try {
    cv_ptr = cv_bridge::toCvCopy(msg);
  } catch (const cv_bridge::Exception &) {
    return false;
  }

  const cv::Mat & image = cv_ptr->image;
  std::string encoding = cv_ptr->encoding;
  if (encoding.empty()) {
    encoding = msg.encoding;
  }

  if (image.empty()) {
    gray.release();
    return false;
  }

  if (sensor_msgs::image_encodings::isMono(encoding)) {
    if (image.depth() == CV_8U && image.channels() == 1) {
      gray = image;
    } else if (image.depth() == CV_16U && image.channels() == 1) {
      image.convertTo(gray, CV_8UC1, 1.0 / 256.0);
    } else {
      image.convertTo(gray, CV_8UC1);
    }
    return !gray.empty() && gray.type() == CV_8UC1;
  }

  if (encoding == sensor_msgs::image_encodings::BGR8 ||
    encoding == sensor_msgs::image_encodings::BGR16)
  {
    cv::cvtColor(image, gray, cv::COLOR_BGR2GRAY);
  } else if (encoding == sensor_msgs::image_encodings::RGB8 ||
    encoding == sensor_msgs::image_encodings::RGB16)
  {
    cv::cvtColor(image, gray, cv::COLOR_RGB2GRAY);
  } else if (encoding == sensor_msgs::image_encodings::BGRA8) {
    cv::cvtColor(image, gray, cv::COLOR_BGRA2GRAY);
  } else if (encoding == sensor_msgs::image_encodings::RGBA8) {
    cv::cvtColor(image, gray, cv::COLOR_RGBA2GRAY);
  } else if (image.channels() == 1) {
    image.convertTo(gray, CV_8UC1);
  } else if (image.channels() == 3) {
    cv::cvtColor(image, gray, cv::COLOR_BGR2GRAY);
  } else if (image.channels() == 4) {
    cv::cvtColor(image, gray, cv::COLOR_BGRA2GRAY);
  } else {
    gray.release();
    return false;
  }

  if (!gray.empty() && gray.depth() != CV_8U) {
    gray.convertTo(gray, CV_8UC1);
  }
  return !gray.empty() && gray.type() == CV_8UC1;
}

inline bool imageToBgr8(
  const sensor_msgs::msg::Image & msg,
  cv::Mat & color_bgr)
{
  try {
    const cv_bridge::CvImageConstPtr cv_ptr =
      cv_bridge::toCvCopy(msg, sensor_msgs::image_encodings::BGR8);
    if (cv_ptr->image.empty()) {
      color_bgr.release();
      return false;
    }
    color_bgr = cv_ptr->image;
    return color_bgr.type() == CV_8UC3;
  } catch (const cv_bridge::Exception &) {
    try {
      const cv_bridge::CvImageConstPtr cv_ptr = cv_bridge::toCvCopy(msg);
      if (!cv_ptr->image.empty() && cv_ptr->image.type() == CV_8UC3) {
        color_bgr = cv_ptr->image;
        return true;
      }
    } catch (const cv_bridge::Exception &) {
    }
  }

  color_bgr.release();
  return false;
}

inline bool validProjectionMatrix(const cv::Mat & projection)
{
  return !projection.empty() && projection.rows == 3 && projection.cols == 4 &&
         projection.type() == CV_64F;
}

inline Eigen::Vector3d cameraOpticalToMap(const Eigen::Vector3d & point_camera)
{
  return Eigen::Vector3d(
    point_camera.z(), -point_camera.x(),
    -point_camera.y());
}

inline std::array<uint8_t, 32> descriptorFromRow(
  const cv::Mat & descriptors,
  int row)
{
  std::array<uint8_t, 32> descriptor{};
  if (descriptors.empty() || descriptors.type() != CV_8U || row < 0 ||
    row >= descriptors.rows ||
    descriptors.cols < static_cast<int>(descriptor.size()))
  {
    return descriptor;
  }

  const cv::Mat row_mat = descriptors.row(row);
  if (row_mat.isContinuous()) {
    std::memcpy(descriptor.data(), row_mat.ptr<uint8_t>(0), descriptor.size());
  } else {
    for (size_t i = 0; i < descriptor.size(); ++i) {
      descriptor[i] = descriptors.at<uint8_t>(row, static_cast<int>(i));
    }
  }
  return descriptor;
}

} // namespace visual_slam::util::feature
