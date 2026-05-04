#include "visual_slam/tracking/initialization.hpp"

#include <cmath>
#include <cstring>
#include <limits>

#include <opencv2/calib3d.hpp>

#include "visual_slam/map/global_map.hpp"
#include "visual_slam/map/keyframe.hpp"
#include "visual_slam/map/types.hpp"

namespace visual_slam::tracking
{

Initialization::Initialization(int min_stereo_matches, int min_initial_map_points, double max_vertical_disparity_px)
: min_stereo_matches_(min_stereo_matches),
  min_initial_map_points_(min_initial_map_points),
  max_vertical_disparity_px_(max_vertical_disparity_px)
{
}

bool Initialization::tryStereoFirstKeyframe(
  const cv::Mat & P_left_34, const cv::Mat & P_right_34, const std::vector<cv::KeyPoint> & kpl,
  const std::vector<cv::KeyPoint> & kpr, const cv::Mat & desc_l, const cv::Mat & desc_r,
  visual_slam::map::GlobalMap & map_db, size_t keyframe_id, double stamp_sec,
  const Eigen::Isometry3d & first_keyframe_pose)
{
  if (initialized_) {
    last_stage_ = "already_initialized";
    return true;
  }

  if (P_left_34.empty() || P_right_34.empty() || P_left_34.rows != 3 || P_left_34.cols != 4 ||
      P_right_34.rows != 3 || P_right_34.cols != 4) {
    last_stage_ = "invalid_projection_matrices";
    return false;
  }

  if (desc_l.empty() || desc_r.empty()) {
    last_stage_ = "empty_descriptors";
    return false;
  }

  std::vector<std::vector<cv::DMatch>> knn_matches;
  matcher_.knnMatch(desc_l, desc_r, knn_matches, 2);

  std::vector<cv::DMatch> good_matches;
  good_matches.reserve(knn_matches.size());
  for (const auto & pair : knn_matches) {
    if (pair.size() < 2) {
      continue;
    }
    if (pair[0].distance < 0.75f * pair[1].distance) {
      good_matches.push_back(pair[0]);
    }
  }

  last_stage_ = "stereo_descriptor_matches_" + std::to_string(good_matches.size());
  if (static_cast<int>(good_matches.size()) < min_stereo_matches_) {
    last_stage_ += "_need_more_matches_or_check_rectification";
    return false;
  }

  std::vector<cv::Point2f> pts_l;
  std::vector<cv::Point2f> pts_r;
  pts_l.reserve(good_matches.size());
  pts_r.reserve(good_matches.size());
  std::vector<cv::DMatch> rect_filtered;
  rect_filtered.reserve(good_matches.size());

  for (const auto & m : good_matches) {
    const auto & pl = kpl[static_cast<size_t>(m.queryIdx)].pt;
    const auto & pr = kpr[static_cast<size_t>(m.trainIdx)].pt;
    if (std::abs(pl.y - pr.y) > max_vertical_disparity_px_) {
      continue;
    }
    pts_l.push_back(pl);
    pts_r.push_back(pr);
    rect_filtered.push_back(m);
  }

  last_stage_ = "stereo_rect_filtered_matches_" + std::to_string(rect_filtered.size());
  if (static_cast<int>(rect_filtered.size()) < min_stereo_matches_) {
    last_stage_ += "_need_better_stereo_overlap";
    return false;
  }

  cv::Mat points_4d;
  cv::triangulatePoints(P_left_34, P_right_34, pts_l, pts_r, points_4d);

  constexpr double min_depth = 1e-3;
  constexpr double max_depth = 1e5;

  std::vector<visual_slam::map::MapPoint> initial_map_points;
  initial_map_points.reserve(static_cast<size_t>(points_4d.cols));
  size_t point_id = 0;
  double z_min = std::numeric_limits<double>::infinity();
  double z_max = -std::numeric_limits<double>::infinity();
  size_t skipped_behind = 0;
  size_t skipped_depth = 0;
  size_t skipped_w = 0;

  for (int i = 0; i < points_4d.cols; ++i) {
    const double w = points_4d.at<double>(3, i);
    if (std::abs(w) < 1e-9) {
      ++skipped_w;
      continue;
    }
    const double x = points_4d.at<double>(0, i) / w;
    const double y = points_4d.at<double>(1, i) / w;
    const double z = points_4d.at<double>(2, i) / w;
    z_min = std::min(z_min, z);
    z_max = std::max(z_max, z);
    if (z <= 0.0) {
      ++skipped_behind;
      continue;
    }
    if (!(z >= min_depth && z <= max_depth)) {
      ++skipped_depth;
      continue;
    }

    visual_slam::map::MapPoint point;
    point.id = point_id++;
    point.position = Eigen::Vector3d(x, y, z);
    point.observation_count = 2;
    const auto & desc_row = desc_l.row(rect_filtered[static_cast<size_t>(i)].queryIdx);
    std::memcpy(point.descriptor.data(), desc_row.data, point.descriptor.size());
    initial_map_points.push_back(point);
  }

  if (static_cast<int>(initial_map_points.size()) < min_initial_map_points_) {
    last_stage_ = "tri_after_filter pts=" + std::to_string(initial_map_points.size()) + " need>=" +
                  std::to_string(min_initial_map_points_) + " | skip_z<=0=" + std::to_string(skipped_behind) +
                  " skip_depth=" + std::to_string(skipped_depth) + " skip_w=" + std::to_string(skipped_w) +
                  " z_span=[" + (std::isfinite(z_min) ? std::to_string(z_min) : std::string("nan")) + "," +
                  (std::isfinite(z_max) ? std::to_string(z_max) : std::string("nan")) + "]";
    return false;
  }

  map_db.addMapPoints(initial_map_points);

  visual_slam::map::Keyframe first_keyframe(keyframe_id, stamp_sec, first_keyframe_pose);
  map_db.addKeyframe(first_keyframe);

  initialized_ = true;
  last_stage_ = "initialized_stereo";
  return true;
}

}  // namespace visual_slam::tracking
