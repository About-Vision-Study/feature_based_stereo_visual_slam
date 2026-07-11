#include "visual_slam/modules/features/dense_stereo_mapper.hpp"

#include <algorithm>
#include <cmath>

#include <opencv2/calib3d.hpp>
#include <rclcpp/logging.hpp>

#include "visual_slam/modules/features/feature_utils.hpp"

namespace visual_slam::tracking
{

std::vector<visual_slam::map::MapPoint> DenseStereoMapper::createDenseStereoMapPoints(
  const cv::Mat & P_left_34, const cv::Mat & P_right_34,
  const cv::Mat & left_gray_8u, const cv::Mat & right_gray_8u,
  double min_depth_m, double max_depth_m, size_t source_keyframe_id,
  size_t first_point_id,
  const cv::Mat & left_color_bgr8) const
{
  if (!util::feature::validProjectionMatrix(P_left_34) ||
    !util::feature::validProjectionMatrix(P_right_34) ||
    left_gray_8u.empty() || right_gray_8u.empty() ||
    left_gray_8u.type() != CV_8UC1 || right_gray_8u.type() != CV_8UC1 ||
    left_gray_8u.size() != right_gray_8u.size() || left_gray_8u.cols <= 16 ||
    min_depth_m <= 0.0 || max_depth_m <= min_depth_m)
  {
    return {};
  }

  const double fx = P_left_34.at<double>(0, 0);
  const double fy = P_left_34.at<double>(1, 1);
  const double cx = P_left_34.at<double>(0, 2);
  const double cy = P_left_34.at<double>(1, 2);
  const double cx_right = P_right_34.at<double>(0, 2);
  const double tx_left = P_left_34.at<double>(0, 3);
  const double ty_left = P_left_34.at<double>(1, 3);
  const double tx_delta = tx_left - P_right_34.at<double>(0, 3);
  if (fx <= 1e-9 || fy <= 1e-9 || std::abs(tx_delta) <= 1e-9) {
    return {};
  }

  constexpr int kBlockSize = 5;
  constexpr int kMaxDisparities = 256;
  const int available_disparities =
    std::max(16, ((left_gray_8u.cols - 1) / 16) * 16);
  const int num_disparities = std::min(kMaxDisparities, available_disparities);
  cv::Ptr<cv::StereoSGBM> matcher = cv::StereoSGBM::create(
    0, num_disparities, kBlockSize, 8 * kBlockSize * kBlockSize,
    32 * kBlockSize * kBlockSize, 1, 31, 10, 100, 2,
    cv::StereoSGBM::MODE_SGBM_3WAY);

  cv::Mat disparity_fixed;
  try {
    matcher->compute(left_gray_8u, right_gray_8u, disparity_fixed);
  } catch (const cv::Exception & error) {
    RCLCPP_WARN(
      util::feature::logger(), "Dense stereo matching failed: %s",
      error.what());
    return {};
  }

  std::vector<visual_slam::map::MapPoint> points;
  points.reserve(left_gray_8u.total() / 2);
  size_t point_id = first_point_id;
  const double principal_offset = cx - cx_right;
  for (int v = 0; v < disparity_fixed.rows; ++v) {
    const auto * disparity_row = disparity_fixed.ptr<int16_t>(v);
    for (int u = 0; u < disparity_fixed.cols; ++u) {
      const double disparity_px = static_cast<double>(disparity_row[u]) / 16.0;
      const double normalized_disparity = disparity_px - principal_offset;
      if (disparity_px <= 0.0 || std::abs(normalized_disparity) <= 1e-6) {
        continue;
      }

      const double depth_m = tx_delta / normalized_disparity;
      if (!std::isfinite(depth_m) || depth_m < min_depth_m ||
        depth_m > max_depth_m)
      {
        continue;
      }

      const Eigen::Vector3d point_cam(
        ((static_cast<double>(u) - cx) * depth_m - tx_left) / fx,
        ((static_cast<double>(v) - cy) * depth_m - ty_left) / fy, depth_m);
      visual_slam::map::MapPoint point;
      point.id = point_id++;
      point.source_keyframe_id = source_keyframe_id;
      point.position = util::feature::cameraOpticalToMap(point_cam);
      point.observation_count = 1;
      if (!left_color_bgr8.empty() && left_color_bgr8.type() == CV_8UC3 &&
        v < left_color_bgr8.rows && u < left_color_bgr8.cols)
      {
        const cv::Vec3b color = left_color_bgr8.at<cv::Vec3b>(v, u);
        point.b = color[0];
        point.g = color[1];
        point.r = color[2];
      }
      points.push_back(point);
    }
  }

  RCLCPP_INFO(
    util::feature::logger(),
    "Dense stereo map points: image=%dx%d valid=%zu "
    "disparity_range=%d depth=[%.2f, %.2f]",
    left_gray_8u.cols, left_gray_8u.rows, points.size(),
    num_disparities, min_depth_m, max_depth_m);
  return points;
}

} // namespace visual_slam::tracking
