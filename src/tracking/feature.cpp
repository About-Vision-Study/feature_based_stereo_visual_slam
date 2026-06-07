#include "visual_slam/tracking/feature.hpp"

#include <array>
#include <algorithm>
#include <cmath>
#include <cstring>
#include <string>

#include <cv_bridge/cv_bridge.h>
#include <opencv2/imgproc.hpp>
#include <rclcpp/logging.hpp>
#include <sensor_msgs/image_encodings.hpp>

namespace visual_slam::tracking
{

namespace
{
struct StereoMapPointBinStats
{
  size_t matched{0};
  size_t rejected_vertical{0};
  size_t rejected_non_positive_disparity{0};
  size_t rejected_invalid_depth{0};
  size_t accepted{0};
};

rclcpp::Logger featureLogger()
{
  return rclcpp::get_logger("visual_slam.feature");
}

bool imageToGray8(const sensor_msgs::msg::Image & msg, cv::Mat & gray)
{
  cv_bridge::CvImageConstPtr cv_ptr;
  try
  {
    cv_ptr = cv_bridge::toCvCopy(msg);
  }
  catch (const cv_bridge::Exception &)
  {
    return false;
  }

  const cv::Mat & image = cv_ptr->image;
  const std::string encoding = cv_ptr->encoding.empty() ? msg.encoding : cv_ptr->encoding;

  if (image.empty())
  {
    gray.release();
    return false;
  }

  if (sensor_msgs::image_encodings::isMono(encoding))
  {
    if (image.depth() == CV_8U && image.channels() == 1)
    {
      gray = image;
    }
    else if (image.depth() == CV_16U && image.channels() == 1)
    {
      image.convertTo(gray, CV_8UC1, 1.0 / 256.0);
    }
    else
    {
      image.convertTo(gray, CV_8UC1);
    }
    return !gray.empty() && gray.type() == CV_8UC1;
  }

  if (encoding == sensor_msgs::image_encodings::BGR8 || encoding == sensor_msgs::image_encodings::BGR16)
  {
    cv::cvtColor(image, gray, cv::COLOR_BGR2GRAY);
  }
  else if (encoding == sensor_msgs::image_encodings::RGB8 || encoding == sensor_msgs::image_encodings::RGB16)
  {
    cv::cvtColor(image, gray, cv::COLOR_RGB2GRAY);
  }
  else if (encoding == sensor_msgs::image_encodings::BGRA8)
  {
    cv::cvtColor(image, gray, cv::COLOR_BGRA2GRAY);
  }
  else if (encoding == sensor_msgs::image_encodings::RGBA8)
  {
    cv::cvtColor(image, gray, cv::COLOR_RGBA2GRAY);
  }
  else if (image.channels() == 1)
  {
    image.convertTo(gray, CV_8UC1);
  }
  else if (image.channels() == 3)
  {
    cv::cvtColor(image, gray, cv::COLOR_BGR2GRAY);
  }
  else if (image.channels() == 4)
  {
    cv::cvtColor(image, gray, cv::COLOR_BGRA2GRAY);
  }
  else
  {
    gray.release();
    return false;
  }

  if (!gray.empty() && gray.depth() != CV_8U)
  {
    gray.convertTo(gray, CV_8UC1);
  }
  return !gray.empty() && gray.type() == CV_8UC1;
}

bool validProjectionMatrix(const cv::Mat & P)
{
  return !P.empty() && P.rows == 3 && P.cols == 4 && P.type() == CV_64F;
}

Eigen::Vector3d cameraOpticalToMap(const Eigen::Vector3d & p_cam)
{
  return Eigen::Vector3d(p_cam.z(), -p_cam.x(), -p_cam.y());
}

std::array<uint8_t, 32> descriptorFromRow(const cv::Mat & descriptors, int row)
{
  std::array<uint8_t, 32> descriptor{};
  if (descriptors.empty() || descriptors.type() != CV_8U || row < 0 || row >= descriptors.rows || descriptors.cols < 32)
  {
    return descriptor;
  }

  const cv::Mat row_mat = descriptors.row(row);
  if (row_mat.isContinuous())
  {
    std::memcpy(descriptor.data(), row_mat.ptr<uint8_t>(0), descriptor.size());
  }
  else
  {
    for (size_t i = 0; i < descriptor.size(); ++i)
    {
      descriptor[i] = descriptors.at<uint8_t>(row, static_cast<int>(i));
    }
  }
  return descriptor;
}
}

Feature::Feature(int min_feature_count) : min_feature_count_(min_feature_count)
{
  orb_ = cv::ORB::create(std::max(1000, min_feature_count_ * 3));
}

bool Feature::extract(
  const sensor_msgs::msg::Image & msg, std::vector<cv::KeyPoint> & keypoints, cv::Mat & descriptors,
  cv::Mat & grayscale_8u_out)
{
  keypoints.clear();
  descriptors.release();
  grayscale_8u_out.release();

  cv::Mat gray;
  if (!imageToGray8(msg, gray))
  {
    return false;
  }

  grayscale_8u_out = gray;
  orb_->detectAndCompute(grayscale_8u_out, cv::noArray(), keypoints, descriptors);
  return !keypoints.empty() && !descriptors.empty();
}

std::vector<visual_slam::map::MapPoint> Feature::createStereoMapPoints(
  const cv::Mat & P_left_34, const cv::Mat & P_right_34,
  const std::vector<cv::KeyPoint> & keypoints_left, const cv::Mat & descriptors_left,
  const std::vector<cv::KeyPoint> & keypoints_right, const cv::Mat & descriptors_right,
  double max_vertical_disparity_px, size_t source_keyframe_id, size_t first_point_id) const
{
  if (
    !validProjectionMatrix(P_left_34) || !validProjectionMatrix(P_right_34) ||
    keypoints_left.empty() || keypoints_right.empty() || descriptors_left.empty() || descriptors_right.empty())
  {
    return {};
  }

  
  std::vector<cv::DMatch> raw_matches;
  cv::BFMatcher matcher(cv::NORM_HAMMING, true);
  matcher.match(descriptors_left, descriptors_right, raw_matches);
  std::sort(raw_matches.begin(), raw_matches.end(), [](const cv::DMatch & a, const cv::DMatch & b)
  {
    return a.distance < b.distance;
  });

  const double fx = P_left_34.at<double>(0, 0);
  const double fy = P_left_34.at<double>(1, 1);
  const double cx = P_left_34.at<double>(0, 2);
  const double cy = P_left_34.at<double>(1, 2);
  const double baseline_m = std::abs((P_left_34.at<double>(0, 3) - P_right_34.at<double>(0, 3)) / fx);
  if (fx <= 1e-9 || fy <= 1e-9 || baseline_m <= 1e-9)
  {
    return {};
  }

  std::array<StereoMapPointBinStats, 3> bin_stats;
  const auto binIndex = [&](float x) {
    const double image_width = std::max(1.0, 2.0 * cx);
    const int bin = static_cast<int>(std::floor(3.0 * static_cast<double>(x) / image_width));
    return static_cast<size_t>(std::clamp(bin, 0, 2));
  };

  std::vector<visual_slam::map::MapPoint> points;
  points.reserve(raw_matches.size());
  size_t point_id = first_point_id;
  for (const cv::DMatch & match : raw_matches)
  {
    // if (
    //   match.queryIdx < 0 || match.trainIdx < 0 ||
    //   match.queryIdx >= static_cast<int>(keypoints_left.size()) ||
    //   match.trainIdx >= static_cast<int>(keypoints_right.size()))
    // {
    //   continue;
    // }

    const cv::Point2f & left_pt = keypoints_left[static_cast<size_t>(match.queryIdx)].pt;
    const cv::Point2f & right_pt = keypoints_right[static_cast<size_t>(match.trainIdx)].pt;
    auto & stats = bin_stats[binIndex(left_pt.x)];
    ++stats.matched;
    if (std::abs(left_pt.y - right_pt.y) > max_vertical_disparity_px)
    {
      ++stats.rejected_vertical;
      continue;
    }

    const double disparity = static_cast<double>(left_pt.x - right_pt.x);
    if (disparity <= 1e-6)
    {
      ++stats.rejected_non_positive_disparity;
      continue;
    }

    const double depth_m = fx * baseline_m / disparity;
    if (!std::isfinite(depth_m))
    {
      ++stats.rejected_invalid_depth;
      continue;
    }

    visual_slam::map::MapPoint point;
    point.id = point_id++;
    point.source_keyframe_id = source_keyframe_id;
    const Eigen::Vector3d point_cam(
      (static_cast<double>(left_pt.x) - cx) * depth_m / fx,
      (static_cast<double>(left_pt.y) - cy) * depth_m / fy, depth_m);
    point.position = cameraOpticalToMap(point_cam);
    point.observation_count = 1;
    point.descriptor = descriptorFromRow(descriptors_left, match.queryIdx);
    points.push_back(point);
    ++stats.accepted;
  }

  RCLCPP_DEBUG(
    featureLogger(),
    "Stereo map points: raw_matches=%zu accepted=%zu baseline=%.4f fx=%.2f bins[left matched=%zu accept=%zu rej_v=%zu rej_disp=%zu rej_depth=%zu | mid matched=%zu accept=%zu rej_v=%zu rej_disp=%zu rej_depth=%zu | right matched=%zu accept=%zu rej_v=%zu rej_disp=%zu rej_depth=%zu]",
    raw_matches.size(), points.size(), baseline_m, fx,
    bin_stats[0].matched, bin_stats[0].accepted, bin_stats[0].rejected_vertical,
    bin_stats[0].rejected_non_positive_disparity, bin_stats[0].rejected_invalid_depth,
    bin_stats[1].matched, bin_stats[1].accepted, bin_stats[1].rejected_vertical,
    bin_stats[1].rejected_non_positive_disparity, bin_stats[1].rejected_invalid_depth,
    bin_stats[2].matched, bin_stats[2].accepted, bin_stats[2].rejected_vertical,
    bin_stats[2].rejected_non_positive_disparity, bin_stats[2].rejected_invalid_depth);

  return points;
}

void Feature::enqueueStereoOrbDebugIfRequested(
  bool requested, const std_msgs::msg::Header & header, const cv::Mat & gray_left_8u,
  const std::vector<cv::KeyPoint> & keypoints_left, const cv::Mat & gray_right_8u,
  const std::vector<cv::KeyPoint> & keypoints_right, bool initialized)
{
  (void)requested;
  (void)header;
  (void)gray_left_8u;
  (void)keypoints_left;
  (void)gray_right_8u;
  (void)keypoints_right;
  (void)initialized;
}

bool Feature::takeOrbDebugOverlay(sensor_msgs::msg::Image & out)
{
  (void)out;
  return false;
}

}
