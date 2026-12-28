#include "visual_slam/frontend/stereo_rectifier.hpp"

#include <cmath>
#include <utility>

#include <opencv2/calib3d.hpp>
#include <opencv2/imgproc.hpp>
#include <rclcpp/logging.hpp>

namespace visual_slam
{

namespace
{

cv::Mat toMat(const std::vector<double> & values, int rows, int cols)
{
  return !values.empty() && values.size() == static_cast<size_t>(rows * cols) ? cv::Mat(values, true).reshape(1, rows) : cv::Mat();
}

cv::Size toSize(const std::vector<double> & values)
{
  return values.size() < 2 ? cv::Size() : cv::Size(static_cast<int>(std::lround(values[0])), static_cast<int>(std::lround(values[1])));
}

}  // namespace

bool StereoRectifier::Side::complete() const
{
  return !K.empty() && !D.empty() && !R.empty() && !P.empty();
}

StereoRectifier::StereoRectifier(const Params & params, rclcpp::Logger logger)
: logger_(std::move(logger)),
  enable_(params.enable),
  left_(loadSide(params.left)),
  right_(loadSide(params.right)),
  camera_(StereoCamera::fromProjections(left_.P, right_.P))
{
  RCLCPP_INFO(logger_, "Image rectification: %s", enable_ ? "ON" : "OFF");
  if(enable_ && (!left_.complete() || !right_.complete()))
  {
    RCLCPP_WARN(logger_, "tracking.rectification.enable=true but the k/d/r/p calibration arrays are incomplete");
  }
  if(!camera_.valid())
  {
    RCLCPP_WARN(logger_, "tracking.rectification.{left,right}.p are missing or invalid; stereo depth is unavailable");
  }
}

StereoRectifier::Side StereoRectifier::loadSide(const CameraCalibration & calibration)
{
  Side side;
  side.K = toMat(calibration.k, 3, 3);
  side.D = toMat(calibration.d, 1, static_cast<int>(calibration.d.size()));
  side.R = toMat(calibration.r, 3, 3);
  side.P = toMat(calibration.p, 3, 4);
  side.raw_size = toSize(calibration.raw_size);
  side.rect_size = toSize(calibration.rect_size);
  return side;
}

bool StereoRectifier::rectify(cv::Mat & left, cv::Mat & right)
{
  if(!enable_)
  {
    return true;
  }
  if(!left_.complete() || !right_.complete())
  {
    return false;
  }
  rectifySide(left_, "left", left);
  rectifySide(right_, "right", right);
  return true;
}

void StereoRectifier::rectifySide(Side & side, const char * name, cv::Mat & image) const
{
  if(side.map1.empty())
  {
    if(!side.raw_size.empty() && image.size() != side.raw_size)
    {
      RCLCPP_WARN(logger_, "%s image is %dx%d but the calibration expects %dx%d", name, image.cols, image.rows, side.raw_size.width, side.raw_size.height);
    }
    const cv::Size output_size = side.rect_size.empty() ? image.size() : side.rect_size;
    cv::initUndistortRectifyMap(side.K, side.D, side.R, side.P.colRange(0, 3), output_size, CV_16SC2, side.map1, side.map2);
  }
  cv::Mat rectified;
  cv::remap(image, rectified, side.map1, side.map2, cv::INTER_LINEAR);
  image = rectified;
}

const StereoCamera & StereoRectifier::camera() const
{
  return camera_;
}

}  // namespace visual_slam
