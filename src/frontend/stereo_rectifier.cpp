#include "visual_slam/frontend/stereo_rectifier.hpp"

#include <cv_bridge/cv_bridge.h>
#include <opencv2/calib3d.hpp>
#include <opencv2/imgproc.hpp>
#include <rclcpp/logging.hpp>


namespace visual_slam::util::calibration
{

inline bool validProjectionMatrix(const cv::Mat & projection)
{
  return !projection.empty() && projection.rows == 3 && projection.cols == 4 &&
         projection.type() == CV_64F;
}

inline bool matFromVector(
  const std::vector<double> & values, int rows,
  int columns, cv::Mat & output)
{
  if (values.size() != static_cast<size_t>(rows * columns)) {
    output.release();
    return false;
  }

  output.create(rows, columns, CV_64F);
  for (int i = 0; i < rows * columns; ++i) {
    output.at<double>(i / columns, i % columns) =
      values[static_cast<size_t>(i)];
  }
  return true;
}

inline bool distCoeffsFromVector(
  const std::vector<double> & values,
  cv::Mat & output)
{
  if (values.empty()) {
    output.release();
    return false;
  }

  output.create(1, static_cast<int>(values.size()), CV_64F);
  for (size_t i = 0; i < values.size(); ++i) {
    output.at<double>(0, static_cast<int>(i)) = values[i];
  }
  return true;
}

inline cv::Mat newCameraMatrixFromProjection(const cv::Mat & projection)
{
  return projection(cv::Rect(0, 0, 3, 3)).clone();
}

inline cv::Size sizeFromVector(const std::vector<double> & values)
{
  if (values.size() < 2) {
    return {};
  }
  return cv::Size(
    static_cast<int>(std::lround(values[0])),
    static_cast<int>(std::lround(values[1])));
}

}  // namespace visual_slam::util::calibration

namespace calibration_util = visual_slam::util::calibration;

namespace visual_slam::camera
{

StereoRectifier::StereoRectifier(const Params & params, rclcpp::Logger logger)
: logger_(std::move(logger)), enable_(params.enable)
{
  loadSide(params.left, enable_, left_);
  loadSide(params.right, enable_, right_);

  if (enable_) {
    if (left_.ready && right_.ready) {
      RCLCPP_INFO(logger_, "Image rectification before ORB extraction: ON");
    } else {
      RCLCPP_WARN(
        logger_,
        "tracking.rectification.enable=true but left/right "
        "calibration arrays are incomplete; using raw images.");
    }
  } else {
    RCLCPP_INFO(logger_, "Image rectification before ORB extraction: OFF");
    if (!left_.ready || !right_.ready) {
      RCLCPP_WARN(
        logger_,
        "tracking.rectification.enable=false but left/right "
        "projection matrices are incomplete; stereo depth disabled.");
    }
  }
}

void StereoRectifier::loadSide(
  const CameraCalibration & calibration, bool require_full_calibration,
  Side & side)
{
  const bool projection_ready =
    calibration_util::matFromVector(calibration.p, 3, 4, side.P);
  side.output_size = calibration_util::sizeFromVector(calibration.rect_size);
  side.expected_input_size = calibration_util::sizeFromVector(calibration.raw_size);

  if (require_full_calibration) {
    side.ready =
      calibration_util::matFromVector(calibration.k, 3, 3, side.K) &&
      calibration_util::distCoeffsFromVector(calibration.d, side.D) &&
      calibration_util::matFromVector(calibration.r, 3, 3, side.R) &&
      projection_ready;
  } else {
    side.ready = projection_ready;
  }
}

bool StereoRectifier::projectionsValid() const
{
  return calibration_util::validProjectionMatrix(left_.P) &&
         calibration_util::validProjectionMatrix(right_.P);
}

bool StereoRectifier::rectifyPair(
  const sensor_msgs::msg::Image & left_raw,
  const sensor_msgs::msg::Image & right_raw,
  sensor_msgs::msg::Image & left_out, sensor_msgs::msg::Image & right_out)
{
  return rectifyOne(left_raw, left_, "Left", left_out) &&
         rectifyOne(right_raw, right_, "Right", right_out);
}

bool StereoRectifier::rectifyOne(
  const sensor_msgs::msg::Image & src, Side & side, const char * name,
  sensor_msgs::msg::Image & rectified)
{
  if (!enable_) {
    rectified = src;
    return true;
  }

  if (!side.ready) {
    RCLCPP_WARN(
      logger_, "Rectification requested but %s calibration is not ready",
      name);
    return false;
  }

  cv_bridge::CvImageConstPtr src_cv;
  try {
    src_cv = cv_bridge::toCvCopy(src);
  } catch (const cv_bridge::Exception & e) {
    RCLCPP_WARN(logger_, "cv_bridge failed before rectification: %s", e.what());
    return false;
  }

  if (src_cv->image.empty()) {
    return false;
  }

  const cv::Size image_size(src_cv->image.cols, src_cv->image.rows);
  if (!side.expected_input_size.empty() &&
    image_size != side.expected_input_size)
  {
    RCLCPP_WARN(
      logger_, "%s image size is %dx%d, but calibration expects %dx%d",
      name, image_size.width, image_size.height,
      side.expected_input_size.width, side.expected_input_size.height);
  }

  cv::Size output_size = side.output_size;
  if (output_size.empty()) {
    output_size = image_size;
  }
  if (side.map1.empty() || side.map2.empty() ||
    side.cached_map_size != output_size)
  {
    cv::initUndistortRectifyMap(
      side.K, side.D, side.R,
      calibration_util::newCameraMatrixFromProjection(side.P),
      output_size, CV_16SC2, side.map1, side.map2);
    side.cached_map_size = output_size;
  }

  cv::Mat rectified_image;
  cv::remap(src_cv->image, rectified_image, side.map1, side.map2, cv::INTER_LINEAR);

  cv_bridge::CvImage out;
  out.header = src.header;
  out.encoding = src_cv->encoding;
  if (out.encoding.empty()) {
    out.encoding = src.encoding;
  }
  out.image = rectified_image;
  out.toImageMsg(rectified);

  if (!rectification_logged_) {
    RCLCPP_INFO(
      logger_,
      "First rectified image for ORB: raw=%dx%d rectified=%dx%d encoding=%s",
      image_size.width, image_size.height, output_size.width,
      output_size.height, out.encoding.c_str());
    rectification_logged_ = true;
  }
  return true;
}

}  // namespace visual_slam::camera
