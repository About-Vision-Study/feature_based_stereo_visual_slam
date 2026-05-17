#include "visual_slam/tracking/initialization.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <utility>
#include <vector>

#include <opencv2/calib3d.hpp>

#include "visual_slam/map/global_map.hpp"
#include "visual_slam/map/keyframe.hpp"
#include "visual_slam/map/types.hpp"

namespace visual_slam::tracking
{

namespace
{
double medianZ(std::vector<double> zs)
{
  if (zs.empty()) {
    return 0.0;
  }
  std::sort(zs.begin(), zs.end());
  const size_t n = zs.size();
  if (n % 2U == 1U) {
    return zs[n / 2];
  }
  return 0.5 * (zs[n / 2 - 1] + zs[n / 2]);
}
}  // namespace

Initialization::Initialization(
  int min_stereo_matches, int min_initial_map_points, double max_vertical_disparity_px, double init_min_depth_m,
  double init_max_depth_m, double init_median_span_ratio)
: min_stereo_matches_(min_stereo_matches),
  min_initial_map_points_(min_initial_map_points),
  max_vertical_disparity_px_(max_vertical_disparity_px),
  init_min_depth_m_(init_min_depth_m),
  init_max_depth_m_(init_max_depth_m),
  init_median_span_ratio_(init_median_span_ratio)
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

  std::vector<cv::DMatch> cross_matches;
  crosscheck_matcher_.match(desc_l, desc_r, cross_matches);
  std::sort(cross_matches.begin(), cross_matches.end(), [](const auto & a, const auto & b) {
    return a.distance < b.distance;
  });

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

  if (good_matches.size() < cross_matches.size()) {
    good_matches = std::move(cross_matches);
    if (good_matches.size() > static_cast<size_t>(std::max(min_stereo_matches_ * 8, 300))) {
      good_matches.resize(static_cast<size_t>(std::max(min_stereo_matches_ * 8, 300)));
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
  size_t rejected_vertical = 0;

  for (const auto & m : good_matches) {
    const auto & pl = kpl[static_cast<size_t>(m.queryIdx)].pt;
    const auto & pr = kpr[static_cast<size_t>(m.trainIdx)].pt;
    if (std::abs(pl.y - pr.y) > max_vertical_disparity_px_) {
      ++rejected_vertical;
      continue;
    }
    pts_l.push_back(pl);
    pts_r.push_back(pr);
    rect_filtered.push_back(m);
  }

  last_stage_ = "stereo_rect_filtered_matches_" + std::to_string(rect_filtered.size());
  if (static_cast<int>(rect_filtered.size()) < min_stereo_matches_) {
    last_stage_ += "_need_better_stereo_overlap | rejected_vertical=" + std::to_string(rejected_vertical) +
                   " max_vertical_px=" + std::to_string(max_vertical_disparity_px_) +
                   " left_kp=" + std::to_string(kpl.size()) + " right_kp=" + std::to_string(kpr.size());
    return false;
  }

  cv::Mat points_4d;
  cv::triangulatePoints(P_left_34, P_right_34, pts_l, pts_r, points_4d);

  struct Cand
  {
    int col;
    Eigen::Vector3d p;
  };
  std::vector<Cand> candidates;
  candidates.reserve(static_cast<size_t>(points_4d.cols));

  double z_min = std::numeric_limits<double>::infinity();
  double z_max = -std::numeric_limits<double>::infinity();
  size_t skipped_behind = 0;
  size_t skipped_depth = 0;
  size_t skipped_w = 0;
  size_t negative_disparity = 0;
  size_t positive_disparity = 0;

  for (int i = 0; i < points_4d.cols; ++i) {
    const double disparity = static_cast<double>(pts_l[static_cast<size_t>(i)].x - pts_r[static_cast<size_t>(i)].x);
    if (disparity < 0.0) {
      ++negative_disparity;
    } else if (disparity > 0.0) {
      ++positive_disparity;
    }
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
    if (!(z >= init_min_depth_m_ && z <= init_max_depth_m_) || !std::isfinite(x) || !std::isfinite(y)) {
      ++skipped_depth;
      continue;
    }

    candidates.push_back(Cand{i, Eigen::Vector3d(x, y, z)});
  }

  size_t skipped_median = 0;
  if (init_median_span_ratio_ > 1e-9 && candidates.size() >= 5) {
    std::vector<double> zs;
    zs.reserve(candidates.size());
    for (const auto & c : candidates) {
      zs.push_back(c.p.z());
    }
    const double med = medianZ(std::move(zs));
    if (std::isfinite(med) && med > 1e-9) {
      const double lo = med / init_median_span_ratio_;
      const double hi = med * init_median_span_ratio_;
      const auto new_end = std::remove_if(
        candidates.begin(), candidates.end(),
        [lo, hi](const Cand & c) { return c.p.z() < lo || c.p.z() > hi; });
      skipped_median += static_cast<size_t>(std::distance(new_end, candidates.end()));
      candidates.erase(new_end, candidates.end());
    }
  }

  std::vector<visual_slam::map::MapPoint> initial_map_points;
  initial_map_points.reserve(candidates.size());
  size_t point_id = 0;
  for (const auto & c : candidates) {
    visual_slam::map::MapPoint point;
    point.id = point_id++;
    point.source_keyframe_id = keyframe_id;
    point.position = c.p;
    point.observation_count = 2;
    const auto & desc_row = desc_l.row(rect_filtered[static_cast<size_t>(c.col)].queryIdx);
    std::memcpy(point.descriptor.data(), desc_row.ptr<uint8_t>(0), point.descriptor.size());
    initial_map_points.push_back(point);
  }

  if (static_cast<int>(initial_map_points.size()) < min_initial_map_points_) {
    last_stage_ = "tri_after_filter pts=" + std::to_string(initial_map_points.size()) + " need>=" +
                  std::to_string(min_initial_map_points_) + " | skip_z<=0=" + std::to_string(skipped_behind) +
                  " skip_depth_bounds=" + std::to_string(skipped_depth) + " skip_w=" + std::to_string(skipped_w) +
                  " skip_median_band=" + std::to_string(skipped_median) + " depth_m=[" +
                  std::to_string(init_min_depth_m_) + "," + std::to_string(init_max_depth_m_) + "] z_span_raw=[" +
                  (std::isfinite(z_min) ? std::to_string(z_min) : std::string("nan")) + "," +
                  (std::isfinite(z_max) ? std::to_string(z_max) : std::string("nan")) + "] disparity_sign(+/-)=[" +
                  std::to_string(positive_disparity) + "/" + std::to_string(negative_disparity) + "]";
    return false;
  }

  map_db.addMapPoints(initial_map_points);

  visual_slam::map::Keyframe first_keyframe(keyframe_id, stamp_sec, first_keyframe_pose, desc_l);
  map_db.addKeyframe(first_keyframe);

  initialized_ = true;
  last_stage_ = "initialized_stereo";
  return true;
}

}  // namespace visual_slam::tracking
