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
  size_t rejected_descriptor{0};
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

Feature::Feature(int min_feature_count, const OrbParams & orb_params)
{
  const int n_features = orb_params.n_features > 0 ?
    orb_params.n_features :
    std::max(1000, min_feature_count * 3);
  const double scale_factor = orb_params.scale_factor > 1.0 ? orb_params.scale_factor : 1.2;
  const int n_levels = std::max(1, orb_params.n_levels);
  const int edge_threshold = std::max(0, orb_params.edge_threshold);
  const int first_level = std::max(0, orb_params.first_level);
  const int wta_k = orb_params.wta_k == 3 || orb_params.wta_k == 4 ? orb_params.wta_k : 2;
  const int score_type = orb_params.score_type == cv::ORB::FAST_SCORE ?
    cv::ORB::FAST_SCORE :
    cv::ORB::HARRIS_SCORE;
  const int patch_size = std::max(2, orb_params.patch_size);
  const int fast_threshold = std::max(0, orb_params.fast_threshold);

  orb_ = cv::ORB::create(
    n_features, static_cast<float>(scale_factor), n_levels, edge_threshold, first_level, wta_k,
    static_cast<cv::ORB::ScoreType>(score_type), patch_size, fast_threshold);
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
  double max_vertical_disparity_px, int max_descriptor_distance, bool cross_check,
  size_t source_keyframe_id, size_t first_point_id) const
{
  if (
    !validProjectionMatrix(P_left_34) || !validProjectionMatrix(P_right_34) ||
    keypoints_left.empty() || keypoints_right.empty() || descriptors_left.empty() || descriptors_right.empty())
  {
    return {};
  }

  
  std::vector<cv::DMatch> raw_matches;
  cv::BFMatcher matcher(cv::NORM_HAMMING, cross_check);
  constexpr float kStereoDescriptorRatio = 0.80F;
  if (cross_check)
  {
    matcher.match(descriptors_left, descriptors_right, raw_matches);
  }
  else
  {
    std::vector<std::vector<cv::DMatch>> knn_matches;
    matcher.knnMatch(descriptors_left, descriptors_right, knn_matches, 2);
    raw_matches.reserve(knn_matches.size());
    for (const auto & matches : knn_matches)
    {
      if (matches.empty())
      {
        continue;
      }
      if (matches.size() == 1 || matches[0].distance <= kStereoDescriptorRatio * matches[1].distance)
      {
        raw_matches.push_back(matches[0]);
      }
    }
  }
  std::sort(raw_matches.begin(), raw_matches.end(), [](const cv::DMatch & a, const cv::DMatch & b)
  {
    return a.distance < b.distance;
  });

  const double fx = P_left_34.at<double>(0, 0);
  const double fy = P_left_34.at<double>(1, 1);
  const double cx = P_left_34.at<double>(0, 2);
  const double cy = P_left_34.at<double>(1, 2);
  const double cx_right = P_right_34.at<double>(0, 2);
  const double cy_right = P_right_34.at<double>(1, 2);
  const double tx_left = P_left_34.at<double>(0, 3);
  const double ty_left = P_left_34.at<double>(1, 3);
  const double tx_delta = tx_left - P_right_34.at<double>(0, 3);
  const double baseline_m = std::abs(tx_delta / fx);
  if (fx <= 1e-9 || fy <= 1e-9 || std::abs(tx_delta) <= 1e-9)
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
    if (
      match.queryIdx < 0 || match.trainIdx < 0 ||
      match.queryIdx >= static_cast<int>(keypoints_left.size()) ||
      match.trainIdx >= static_cast<int>(keypoints_right.size()))
    {
      continue;
    }

    const cv::Point2f & left_pt = keypoints_left[static_cast<size_t>(match.queryIdx)].pt;
    const cv::Point2f & right_pt = keypoints_right[static_cast<size_t>(match.trainIdx)].pt;
    auto & stats = bin_stats[binIndex(left_pt.x)];
    ++stats.matched;
    if (max_descriptor_distance > 0 && match.distance > static_cast<float>(max_descriptor_distance))
    {
      ++stats.rejected_descriptor;
      continue;
    }

    const double vertical_disparity =
      std::abs((static_cast<double>(left_pt.y) - cy) - (static_cast<double>(right_pt.y) - cy_right));
    if (vertical_disparity > max_vertical_disparity_px)
    {
      ++stats.rejected_vertical;
      continue;
    }

    const double normalized_disparity =
      (static_cast<double>(left_pt.x) - cx) - (static_cast<double>(right_pt.x) - cx_right);
    if (std::abs(normalized_disparity) <= 1e-6)
    {
      ++stats.rejected_non_positive_disparity;
      continue;
    }

    const double depth_m = tx_delta / normalized_disparity;
    if (!std::isfinite(depth_m) || depth_m <= 1e-6)
    {
      ++stats.rejected_invalid_depth;
      continue;
    }

    visual_slam::map::MapPoint point;
    point.id = point_id++;
    point.source_keyframe_id = source_keyframe_id;
    const Eigen::Vector3d point_cam(
      ((static_cast<double>(left_pt.x) - cx) * depth_m - tx_left) / fx,
      ((static_cast<double>(left_pt.y) - cy) * depth_m - ty_left) / fy,
      depth_m);
    point.position = cameraOpticalToMap(point_cam);
    point.observation_count = 1;
    point.descriptor = descriptorFromRow(descriptors_left, match.queryIdx);
    points.push_back(point);
    ++stats.accepted;
  }

  RCLCPP_INFO(
    featureLogger(),
    "Stereo map points: left_features=%zu right_features=%zu raw_matches=%zu accepted=%zu cross_check=%d max_desc=%d baseline=%.4f fx=%.2f bins[left matched=%zu accept=%zu rej_desc=%zu rej_v=%zu rej_disp=%zu rej_depth=%zu | mid matched=%zu accept=%zu rej_desc=%zu rej_v=%zu rej_disp=%zu rej_depth=%zu | right matched=%zu accept=%zu rej_desc=%zu rej_v=%zu rej_disp=%zu rej_depth=%zu]",
    keypoints_left.size(), keypoints_right.size(), raw_matches.size(), points.size(), cross_check ? 1 : 0,
    max_descriptor_distance, baseline_m, fx,
    bin_stats[0].matched, bin_stats[0].accepted, bin_stats[0].rejected_descriptor, bin_stats[0].rejected_vertical,
    bin_stats[0].rejected_non_positive_disparity, bin_stats[0].rejected_invalid_depth,
    bin_stats[1].matched, bin_stats[1].accepted, bin_stats[1].rejected_descriptor, bin_stats[1].rejected_vertical,
    bin_stats[1].rejected_non_positive_disparity, bin_stats[1].rejected_invalid_depth,
    bin_stats[2].matched, bin_stats[2].accepted, bin_stats[2].rejected_descriptor, bin_stats[2].rejected_vertical,
    bin_stats[2].rejected_non_positive_disparity, bin_stats[2].rejected_invalid_depth);

  return points;
}

}
