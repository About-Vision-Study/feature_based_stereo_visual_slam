#include "visual_slam/tracking/feature.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <string>

#include <cv_bridge/cv_bridge.h>
#include <opencv2/calib3d.hpp>
#include <opencv2/imgproc.hpp>
#include <rclcpp/logging.hpp>
#include <sensor_msgs/image_encodings.hpp>

#include "visual_slam/util.hpp"

namespace visual_slam::tracking
{

Feature::Feature(int min_feature_count, const OrbParams & orb_params)
{
  const int n_features = orb_params.n_features > 0 ?
    orb_params.n_features :
    std::max(1000, min_feature_count * 3);
  const double scale_factor =
    orb_params.scale_factor > 1.0 ? orb_params.scale_factor : 1.2;
  const int n_levels = std::max(1, orb_params.n_levels);
  const int edge_threshold = std::max(0, orb_params.edge_threshold);
  const int first_level = std::max(0, orb_params.first_level);
  const int wta_k =
    orb_params.wta_k == 3 || orb_params.wta_k == 4 ? orb_params.wta_k : 2;
  const int score_type = orb_params.score_type == cv::ORB::FAST_SCORE ?
    cv::ORB::FAST_SCORE :
    cv::ORB::HARRIS_SCORE;
  const int patch_size = std::max(2, orb_params.patch_size);
  const int fast_threshold = std::max(0, orb_params.fast_threshold);

  orb_ = cv::ORB::create(
    n_features, static_cast<float>(scale_factor), n_levels,
    edge_threshold, first_level, wta_k,
    static_cast<cv::ORB::ScoreType>(score_type),
    patch_size, fast_threshold);
}

bool Feature::extract(
  const sensor_msgs::msg::Image & msg,
  std::vector<cv::KeyPoint> & keypoints,
  cv::Mat & descriptors, cv::Mat & grayscale_8u_out)
{
  keypoints.clear();
  descriptors.release();
  grayscale_8u_out.release();

  cv::Mat gray;
  if (!util::feature::imageToGray8(msg, gray)) {
    return false;
  }

  grayscale_8u_out = gray;
  orb_->detectAndCompute(
    grayscale_8u_out, cv::noArray(), keypoints,
    descriptors);
  return !keypoints.empty() && !descriptors.empty();
}

std::vector<visual_slam::map::MapPoint> Feature::createStereoMapPoints(
  const cv::Mat & P_left_34, const cv::Mat & P_right_34,
  const cv::Mat & left_color_bgr8,
  const std::vector<cv::KeyPoint> & keypoints_left,
  const cv::Mat & descriptors_left,
  const std::vector<cv::KeyPoint> & keypoints_right,
  const cv::Mat & descriptors_right, double max_vertical_disparity_px,
  int max_descriptor_distance, bool cross_check, size_t source_keyframe_id,
  size_t first_point_id,
  const std::vector<uint8_t> & eligible_left_features,
  double disparity_sigma_px,
  double max_depth_uncertainty_ratio) const
{
  if (!util::feature::validProjectionMatrix(P_left_34) ||
    !util::feature::validProjectionMatrix(P_right_34) ||
    keypoints_left.empty() || keypoints_right.empty() ||
    descriptors_left.empty() || descriptors_right.empty())
  {
    return {};
  }

  std::vector<cv::DMatch> raw_matches;
  cv::BFMatcher matcher(cv::NORM_HAMMING, cross_check);
  constexpr float kStereoDescriptorRatio = 0.80F;
  if (cross_check) {
    matcher.match(descriptors_left, descriptors_right, raw_matches);
  } else {
    std::vector<std::vector<cv::DMatch>> knn_matches;
    matcher.knnMatch(descriptors_left, descriptors_right, knn_matches, 2);
    raw_matches.reserve(knn_matches.size());
    for (const auto & matches : knn_matches) {
      if (matches.empty()) {
        continue;
      }
      if (matches.size() == 1 ||
        matches[0].distance <= kStereoDescriptorRatio * matches[1].distance)
      {
        raw_matches.push_back(matches[0]);
      }
    }
  }
  std::sort(
    raw_matches.begin(), raw_matches.end(),
    [](const cv::DMatch & a, const cv::DMatch & b) {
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
  if (fx <= 1e-9 || fy <= 1e-9 || std::abs(tx_delta) <= 1e-9) {
    return {};
  }

  std::array<StereoMapPointBinStats, 3> bin_stats;
  const auto binIndex = [&](float x) {
      const double image_width = std::max(1.0, 2.0 * cx);
      const int bin = static_cast<int>(
        std::floor(3.0 * static_cast<double>(x) / image_width));
      return static_cast<size_t>(std::clamp(bin, 0, 2));
    };

  // Depth-uncertainty gate: stereo depth stddev grows as z^2, so
  // sigma_z / z = z * sigma_disparity / (fx * baseline). Rejecting points
  // whose relative depth uncertainty exceeds the ratio is a principled,
  // baseline-aware depth cap that removes the ill-conditioned far points
  // dominating the "fuzzy shell". Disabled when ratio or sigma <= 0.
  const bool uncertainty_gate_enabled =
    max_depth_uncertainty_ratio > 0.0 && disparity_sigma_px > 0.0;
  const double max_uncertainty_depth_m = uncertainty_gate_enabled ?
    max_depth_uncertainty_ratio * fx * baseline_m / disparity_sigma_px :
    0.0;
  size_t rejected_uncertainty_total = 0;

  std::vector<visual_slam::map::MapPoint> points;
  points.reserve(raw_matches.size());
  size_t point_id = first_point_id;
  for (const cv::DMatch & match : raw_matches) {
    if (match.queryIdx < 0 || match.trainIdx < 0 ||
      match.queryIdx >= static_cast<int>(keypoints_left.size()) ||
      match.trainIdx >= static_cast<int>(keypoints_right.size()))
    {
      continue;
    }
    if (!eligible_left_features.empty() &&
      (static_cast<size_t>(match.queryIdx) >= eligible_left_features.size() ||
      !eligible_left_features[static_cast<size_t>(match.queryIdx)]))
    {
      continue;
    }

    const cv::Point2f & left_pt =
      keypoints_left[static_cast<size_t>(match.queryIdx)].pt;
    const cv::Point2f & right_pt =
      keypoints_right[static_cast<size_t>(match.trainIdx)].pt;
    auto & stats = bin_stats[binIndex(left_pt.x)];
    ++stats.matched;
    if (max_descriptor_distance > 0 &&
      match.distance > static_cast<float>(max_descriptor_distance))
    {
      ++stats.rejected_descriptor;
      continue;
    }

    const double vertical_disparity =
      std::abs(
      (static_cast<double>(left_pt.y) - cy) -
      (static_cast<double>(right_pt.y) - cy_right));
    if (vertical_disparity > max_vertical_disparity_px) {
      ++stats.rejected_vertical;
      continue;
    }

    const double normalized_disparity =
      (static_cast<double>(left_pt.x) - cx) -
      (static_cast<double>(right_pt.x) - cx_right);
    if (std::abs(normalized_disparity) <= 1e-6) {
      ++stats.rejected_non_positive_disparity;
      continue;
    }

    const double depth_m = tx_delta / normalized_disparity;
    if (!std::isfinite(depth_m) || depth_m <= 1e-6) {
      ++stats.rejected_invalid_depth;
      continue;
    }
    if (uncertainty_gate_enabled && depth_m > max_uncertainty_depth_m) {
      ++rejected_uncertainty_total;
      continue;
    }

    visual_slam::map::MapPoint point;
    point.id = point_id++;
    point.source_keyframe_id = source_keyframe_id;
    const Eigen::Vector3d point_cam(
      ((static_cast<double>(left_pt.x) - cx) * depth_m - tx_left) / fx,
      ((static_cast<double>(left_pt.y) - cy) * depth_m - ty_left) / fy,
      depth_m);
    point.position = util::feature::cameraOpticalToMap(point_cam);
    point.observation_count = 1;
    point.observations.push_back(
      visual_slam::map::Observation{
        source_keyframe_id, static_cast<size_t>(match.queryIdx), left_pt});
    point.descriptor =
      util::feature::descriptorFromRow(descriptors_left, match.queryIdx);
    if (!left_color_bgr8.empty() && left_color_bgr8.type() == CV_8UC3) {
      const int u = std::clamp(
        static_cast<int>(std::lround(left_pt.x)), 0,
        left_color_bgr8.cols - 1);
      const int v = std::clamp(
        static_cast<int>(std::lround(left_pt.y)), 0,
        left_color_bgr8.rows - 1);
      const cv::Vec3b color = left_color_bgr8.at<cv::Vec3b>(v, u);
      point.b = color[0];
      point.g = color[1];
      point.r = color[2];
    }
    points.push_back(point);
    ++stats.accepted;
  }

  RCLCPP_INFO(
    util::feature::logger(),
    "Stereo map points: left_features=%zu right_features=%zu raw_matches=%zu "
    "accepted=%zu cross_check=%d max_desc=%d baseline=%.4f fx=%.2f bins[left "
    "matched=%zu accept=%zu rej_desc=%zu rej_v=%zu rej_disp=%zu "
    "rej_depth=%zu | mid matched=%zu accept=%zu rej_desc=%zu rej_v=%zu "
    "rej_disp=%zu rej_depth=%zu | right matched=%zu accept=%zu rej_desc=%zu "
    "rej_v=%zu rej_disp=%zu rej_depth=%zu]",
    keypoints_left.size(), keypoints_right.size(), raw_matches.size(),
    points.size(), cross_check ? 1 : 0, max_descriptor_distance, baseline_m,
    fx, bin_stats[0].matched, bin_stats[0].accepted,
    bin_stats[0].rejected_descriptor, bin_stats[0].rejected_vertical,
    bin_stats[0].rejected_non_positive_disparity,
    bin_stats[0].rejected_invalid_depth, bin_stats[1].matched,
    bin_stats[1].accepted, bin_stats[1].rejected_descriptor,
    bin_stats[1].rejected_vertical,
    bin_stats[1].rejected_non_positive_disparity,
    bin_stats[1].rejected_invalid_depth, bin_stats[2].matched,
    bin_stats[2].accepted, bin_stats[2].rejected_descriptor,
    bin_stats[2].rejected_vertical,
    bin_stats[2].rejected_non_positive_disparity,
    bin_stats[2].rejected_invalid_depth);

  if (uncertainty_gate_enabled) {
    RCLCPP_INFO(
      util::feature::logger(),
      "Stereo depth-uncertainty gate: ratio=%.3f disparity_sigma=%.2fpx "
      "max_depth=%.2fm rejected=%zu accepted=%zu",
      max_depth_uncertainty_ratio, disparity_sigma_px,
      max_uncertainty_depth_m, rejected_uncertainty_total, points.size());
  }

  return points;
}

std::vector<visual_slam::map::StereoFeaturePoint> Feature::createStereoFeaturePoints(
  const cv::Mat & P_left_34, const cv::Mat & P_right_34,
  const std::vector<cv::KeyPoint> & keypoints_left,
  const cv::Mat & descriptors_left,
  const std::vector<cv::KeyPoint> & keypoints_right,
  const cv::Mat & descriptors_right, double max_vertical_disparity_px,
  int max_descriptor_distance, bool cross_check,
  double min_depth_m, double max_depth_m) const
{
  if (!util::feature::validProjectionMatrix(P_left_34) ||
    !util::feature::validProjectionMatrix(P_right_34) ||
    keypoints_left.empty() || keypoints_right.empty() ||
    descriptors_left.empty() || descriptors_right.empty())
  {
    return {};
  }

  std::vector<cv::DMatch> raw_matches;
  cv::BFMatcher matcher(cv::NORM_HAMMING, cross_check);
  constexpr float kStereoDescriptorRatio = 0.80F;
  if (cross_check) {
    matcher.match(descriptors_left, descriptors_right, raw_matches);
  } else {
    std::vector<std::vector<cv::DMatch>> knn_matches;
    matcher.knnMatch(descriptors_left, descriptors_right, knn_matches, 2);
    raw_matches.reserve(knn_matches.size());
    for (const auto & matches : knn_matches) {
      if (matches.empty()) {
        continue;
      }
      if (matches.size() == 1 ||
        matches[0].distance <= kStereoDescriptorRatio * matches[1].distance)
      {
        raw_matches.push_back(matches[0]);
      }
    }
  }
  std::sort(
    raw_matches.begin(), raw_matches.end(),
    [](const cv::DMatch & a, const cv::DMatch & b) {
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
  if (fx <= 1e-9 || fy <= 1e-9 || std::abs(tx_delta) <= 1e-9) {
    return {};
  }

  std::vector<visual_slam::map::StereoFeaturePoint> points;
  points.reserve(raw_matches.size());
  std::vector<uint8_t> used_left(keypoints_left.size(), 0);
  size_t rejected_duplicate_left = 0;
  size_t rejected_descriptor = 0;
  size_t rejected_vertical = 0;
  size_t rejected_disparity = 0;
  size_t rejected_depth = 0;
  for (const cv::DMatch & match : raw_matches) {
    if (match.queryIdx < 0 || match.trainIdx < 0 ||
      match.queryIdx >= static_cast<int>(keypoints_left.size()) ||
      match.trainIdx >= static_cast<int>(keypoints_right.size()))
    {
      continue;
    }

    const size_t left_index = static_cast<size_t>(match.queryIdx);
    if (used_left[left_index]) {
      ++rejected_duplicate_left;
      continue;
    }
    if (max_descriptor_distance > 0 &&
      match.distance > static_cast<float>(max_descriptor_distance))
    {
      ++rejected_descriptor;
      continue;
    }

    const cv::Point2f & left_pt = keypoints_left[left_index].pt;
    const cv::Point2f & right_pt =
      keypoints_right[static_cast<size_t>(match.trainIdx)].pt;
    const double vertical_disparity =
      std::abs(
      (static_cast<double>(left_pt.y) - cy) -
      (static_cast<double>(right_pt.y) - cy_right));
    if (vertical_disparity > max_vertical_disparity_px) {
      ++rejected_vertical;
      continue;
    }

    const double normalized_disparity =
      (static_cast<double>(left_pt.x) - cx) -
      (static_cast<double>(right_pt.x) - cx_right);
    if (std::abs(normalized_disparity) <= 1e-6) {
      ++rejected_disparity;
      continue;
    }

    const double depth_m = tx_delta / normalized_disparity;
    if (!std::isfinite(depth_m) || depth_m <= 1e-6 ||
      (min_depth_m > 0.0 && depth_m < min_depth_m) ||
      (max_depth_m > 0.0 && depth_m > max_depth_m))
    {
      ++rejected_depth;
      continue;
    }

    const Eigen::Vector3d point_cam_optical(
      ((static_cast<double>(left_pt.x) - cx) * depth_m - tx_left) / fx,
      ((static_cast<double>(left_pt.y) - cy) * depth_m - ty_left) / fy,
      depth_m);

    visual_slam::map::StereoFeaturePoint point;
    point.position_camera = util::feature::cameraOpticalToMap(point_cam_optical);
    point.descriptor = util::feature::descriptorFromRow(descriptors_left, match.queryIdx);
    point.left_pixel = left_pt;
    point.right_pixel = right_pt;
    point.left_feature_index = left_index;
    point.disparity = normalized_disparity;
    point.depth = depth_m;
    points.push_back(point);
    used_left[left_index] = 1;
  }

  RCLCPP_INFO(
    util::feature::logger(),
    "Current stereo feature points: left_features=%zu right_features=%zu raw_matches=%zu accepted=%zu cross_check=%d max_desc=%d rejected[dup_left=%zu desc=%zu vertical=%zu disparity=%zu depth=%zu]",
    keypoints_left.size(), keypoints_right.size(), raw_matches.size(),
    points.size(), cross_check ? 1 : 0, max_descriptor_distance,
    rejected_duplicate_left, rejected_descriptor, rejected_vertical,
    rejected_disparity, rejected_depth);
  return points;
}

size_t Feature::countStereoMapPointCandidates(
  const cv::Mat & P_left_34, const cv::Mat & P_right_34,
  const std::vector<cv::KeyPoint> & keypoints_left,
  const cv::Mat & descriptors_left,
  const std::vector<cv::KeyPoint> & keypoints_right,
  const cv::Mat & descriptors_right, double max_vertical_disparity_px,
  int max_descriptor_distance, bool cross_check,
  const std::vector<uint8_t> & eligible_left_features) const
{
  if (!util::feature::validProjectionMatrix(P_left_34) ||
    !util::feature::validProjectionMatrix(P_right_34) ||
    keypoints_left.empty() || keypoints_right.empty() ||
    descriptors_left.empty() || descriptors_right.empty())
  {
    return 0;
  }

  std::vector<cv::DMatch> raw_matches;
  cv::BFMatcher matcher(cv::NORM_HAMMING, cross_check);
  constexpr float kStereoDescriptorRatio = 0.80F;
  if (cross_check) {
    matcher.match(descriptors_left, descriptors_right, raw_matches);
  } else {
    std::vector<std::vector<cv::DMatch>> knn_matches;
    matcher.knnMatch(descriptors_left, descriptors_right, knn_matches, 2);
    raw_matches.reserve(knn_matches.size());
    for (const auto & matches : knn_matches) {
      if (matches.empty()) {
        continue;
      }
      if (matches.size() == 1 ||
        matches[0].distance <= kStereoDescriptorRatio * matches[1].distance)
      {
        raw_matches.push_back(matches[0]);
      }
    }
  }

  const double fx = P_left_34.at<double>(0, 0);
  const double fy = P_left_34.at<double>(1, 1);
  const double cx = P_left_34.at<double>(0, 2);
  const double cy = P_left_34.at<double>(1, 2);
  const double cx_right = P_right_34.at<double>(0, 2);
  const double cy_right = P_right_34.at<double>(1, 2);
  const double tx_left = P_left_34.at<double>(0, 3);
  const double tx_delta = tx_left - P_right_34.at<double>(0, 3);
  if (fx <= 1e-9 || fy <= 1e-9 || std::abs(tx_delta) <= 1e-9) {
    return 0;
  }

  size_t accepted_count = 0;
  for (const cv::DMatch & match : raw_matches) {
    if (match.queryIdx < 0 || match.trainIdx < 0 ||
      match.queryIdx >= static_cast<int>(keypoints_left.size()) ||
      match.trainIdx >= static_cast<int>(keypoints_right.size()))
    {
      continue;
    }
    if (!eligible_left_features.empty() &&
      (static_cast<size_t>(match.queryIdx) >= eligible_left_features.size() ||
      !eligible_left_features[static_cast<size_t>(match.queryIdx)]))
    {
      continue;
    }
    if (max_descriptor_distance > 0 &&
      match.distance > static_cast<float>(max_descriptor_distance))
    {
      continue;
    }

    const cv::Point2f & left_pt =
      keypoints_left[static_cast<size_t>(match.queryIdx)].pt;
    const cv::Point2f & right_pt =
      keypoints_right[static_cast<size_t>(match.trainIdx)].pt;
    const double vertical_disparity =
      std::abs(
      (static_cast<double>(left_pt.y) - cy) -
      (static_cast<double>(right_pt.y) - cy_right));
    if (vertical_disparity > max_vertical_disparity_px) {
      continue;
    }

    const double normalized_disparity =
      (static_cast<double>(left_pt.x) - cx) -
      (static_cast<double>(right_pt.x) - cx_right);
    if (std::abs(normalized_disparity) <= 1e-6) {
      continue;
    }

    const double depth_m = tx_delta / normalized_disparity;
    if (!std::isfinite(depth_m) || depth_m <= 1e-6) {
      continue;
    }
    ++accepted_count;
  }
  return accepted_count;
}

std::vector<visual_slam::map::MapPoint> Feature::createDenseStereoMapPoints(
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
