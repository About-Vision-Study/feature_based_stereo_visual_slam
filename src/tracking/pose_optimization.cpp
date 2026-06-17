#include "visual_slam/tracking/pose_optimization.hpp"

#include <algorithm>
#include <cmath>
#include <exception>
#include <limits>

#include <gtsam/base/numericalDerivative.h>
#include <gtsam/geometry/Pose3.h>
#include <gtsam/nonlinear/LevenbergMarquardtOptimizer.h>
#include <gtsam/nonlinear/NonlinearFactor.h>
#include <gtsam/nonlinear/NonlinearFactorGraph.h>
#include <gtsam/nonlinear/Values.h>
#include <gtsam/inference/Symbol.h>
#include <rclcpp/logging.hpp>
#include <rclcpp/time.hpp>

#include "visual_slam/map/global_map.hpp"
#include "visual_slam/map/submap.hpp"
#include "visual_slam/util.hpp"

namespace visual_slam::tracking
{

PoseOptimization::PoseOptimization(
  int min_feature_count, int stereo_vo_min_correspondences,
  const visual_slam::map::Submap::Params & submap_params)
: min_feature_count_(min_feature_count),
  stereo_vo_min_correspondences_(stereo_vo_min_correspondences),
  submap_params_(submap_params)
{
}

void PoseOptimization::setCameraIntrinsics(double fx, double fy, double cx, double cy)
{
  fx_ = fx;
  fy_ = fy;
  cx_ = cx;
  cy_ = cy;
}

visual_slam::map::Frame PoseOptimization::processStereoTrackingFrame(
  const sensor_msgs::msg::Image & left_msg, const std::vector<cv::KeyPoint> & keypoints_left,
  const cv::Mat & descriptors_left, const Eigen::Isometry3d & pose_prior,
  visual_slam::map::GlobalMap & map_db)
{
  visual_slam::map::Frame frame;
  frame.id = frame_id_++;
  frame.stamp_sec = rclcpp::Time(left_msg.header.stamp).seconds();
  frame.feature_count = static_cast<int>(keypoints_left.size());
  frame.pose = pose_prior;

  std::vector<Eigen::Vector3d> submap_points_3d;
  std::vector<cv::Point2f> submap_points_2d;
  if (trackByProjection(
      keypoints_left, descriptors_left, pose_prior, map_db, submap_points_3d,
      submap_points_2d))
  {
    const auto [optimized_pose,
      ok] = runMotionOnlyBA(pose_prior, submap_points_3d, submap_points_2d);
    if (ok) {
      frame.pose = optimized_pose;
      last_track_stage_ = "submap_motion_only_ba";
    } else {
      last_track_stage_ = "submap_pnp_failed";
    }
    last_correspondence_count_ = static_cast<int>(submap_points_3d.size());
  } else {
    last_track_stage_ = "not_enough_submap_matches";
    last_correspondence_count_ = 0;
  }
  return frame;
}

bool PoseOptimization::runLocalPoseOnlyBundleAdjustment(visual_slam::map::GlobalMap & map_db) const
{
  visual_slam::map::Submap submap(submap_params_, fx_, fy_, cx_, cy_);
  return submap.runLocalPoseOnlyBundleAdjustment(map_db);
}

std::string PoseOptimization::lastTrackStage() const
{
  return last_track_stage_;
}

int PoseOptimization::lastCorrespondenceCount() const
{
  return last_correspondence_count_;
}

bool PoseOptimization::trackByProjection(
  const std::vector<cv::KeyPoint> & keypoints, const cv::Mat & descriptors,
  const Eigen::Isometry3d & pose_prior, const visual_slam::map::GlobalMap & map_db,
  std::vector<Eigen::Vector3d> & points_3d, std::vector<cv::Point2f> & points_2d) const
{
  points_3d.clear();
  points_2d.clear();
  if (keypoints.empty() || descriptors.empty()) {
    return false;
  }

  visual_slam::map::Submap submap(submap_params_);
  const auto map_points = submap.activeMapPoints(map_db);
  if (map_points.empty()) {
    return false;
  }

  std::vector<util::pose_optimization::ProjectionCandidate> candidates;
  candidates.reserve(map_points.size());
  const double projection_gate_sq =
    util::pose_optimization::kProjectionGatePx * util::pose_optimization::kProjectionGatePx;
  std::vector<cv::Point2d> projected_pixels(map_points.size());
  std::vector<uint8_t> projected_valid(map_points.size(), 0);
  size_t projected_count = 0;
  size_t spatial_neighbor_count = 0;
  for (size_t point_index = 0; point_index < map_points.size(); ++point_index) {
    const auto & point = map_points[point_index];
    const cv::Point2d projected = projectPoint(point.position, pose_prior);
    if (!std::isfinite(projected.x) || !std::isfinite(projected.y)) {
      continue;
    }
    projected_pixels[point_index] = projected;
    projected_valid[point_index] = 1;
    ++projected_count;
  }

  const cv::Mat map_descriptors = util::pose_optimization::mapPointDescriptorsMat(map_points);
  std::vector<std::vector<cv::DMatch>> descriptor_matches;
  cv::BFMatcher matcher(cv::NORM_HAMMING);
  matcher.knnMatch(
    map_descriptors, descriptors, descriptor_matches,
    util::pose_optimization::kProjectionDescriptorKnn);

  for (const auto & matches : descriptor_matches) {
    if (matches.empty()) {
      continue;
    }

    util::pose_optimization::ProjectionCandidate best_candidate;
    best_candidate.descriptor_distance = std::numeric_limits<int>::max();
    best_candidate.second_descriptor_distance = std::numeric_limits<int>::max();
    best_candidate.score = std::numeric_limits<double>::max();

    for (const auto & match : matches) {
      if (
        match.queryIdx < 0 || match.trainIdx < 0 ||
        match.queryIdx >= static_cast<int>(map_points.size()) ||
        match.trainIdx >= static_cast<int>(keypoints.size()))
      {
        continue;
      }

      const size_t point_index = static_cast<size_t>(match.queryIdx);
      if (!projected_valid[point_index]) {
        continue;
      }
      if (match.distance > static_cast<float>(util::pose_optimization::kMaxDescriptorDistance)) {
        continue;
      }

      const cv::Point2d & projected = projected_pixels[point_index];
      const cv::Point2f & observed = keypoints[static_cast<size_t>(match.trainIdx)].pt;
      const double dx = projected.x - static_cast<double>(observed.x);
      const double dy = projected.y - static_cast<double>(observed.y);
      const double reprojection_distance_sq = dx * dx + dy * dy;
      if (reprojection_distance_sq > projection_gate_sq) {
        continue;
      }

      const int descriptor_distance = static_cast<int>(match.distance);
      const double reprojection_distance = std::sqrt(reprojection_distance_sq);
      const double score =
        static_cast<double>(descriptor_distance) + 0.25 * reprojection_distance;
      if (score < best_candidate.score) {
        if (best_candidate.feature_index >= 0) {
          best_candidate.second_descriptor_distance =
            std::min(
            best_candidate.second_descriptor_distance,
            best_candidate.descriptor_distance);
        } else {
          ++spatial_neighbor_count;
        }
        best_candidate.map_point_index = point_index;
        best_candidate.feature_index = match.trainIdx;
        best_candidate.descriptor_distance = descriptor_distance;
        best_candidate.reprojection_distance_px = reprojection_distance;
        best_candidate.score = score;
      } else {
        best_candidate.second_descriptor_distance =
          std::min(best_candidate.second_descriptor_distance, descriptor_distance);
      }
    }

    if (best_candidate.feature_index >= 0) {
      if (
        best_candidate.second_descriptor_distance != std::numeric_limits<int>::max() &&
        static_cast<double>(best_candidate.descriptor_distance) >
        util::pose_optimization::kDescriptorRatio *
        static_cast<double>(best_candidate.second_descriptor_distance))
      {
        continue;
      }
      candidates.push_back(best_candidate);
    }
  }

  std::sort(
    candidates.begin(), candidates.end(), [](const auto & a, const auto & b) {
      if (a.score != b.score) {
        return a.score < b.score;
      }
      if (a.descriptor_distance != b.descriptor_distance) {
        return a.descriptor_distance < b.descriptor_distance;
      }
      return a.reprojection_distance_px < b.reprojection_distance_px;
    });

  std::vector<uint8_t> used_features(keypoints.size(), 0);
  points_3d.reserve(candidates.size());
  points_2d.reserve(candidates.size());
  for (const auto & candidate : candidates) {
    if (candidate.feature_index < 0 || candidate.map_point_index >= map_points.size()) {
      continue;
    }
    const size_t feature_index = static_cast<size_t>(candidate.feature_index);
    if (feature_index >= keypoints.size() || used_features[feature_index]) {
      continue;
    }

    const auto & point = map_points[candidate.map_point_index];
    points_3d.push_back(point.position);
    points_2d.push_back(keypoints[feature_index].pt);
    used_features[feature_index] = 1;
    if (points_3d.size() >=
      static_cast<size_t>(std::max(min_feature_count_, stereo_vo_min_correspondences_ * 4)))
    {
      break;
    }
  }
  RCLCPP_DEBUG(
    util::pose_optimization::logger(),
    "Projection tracking: map_points=%zu projected=%zu spatial_neighbors=%zu descriptor_candidates=%zu correspondences=%zu min_required=%d projection_gate_px=%.1f descriptor_gate=%g descriptor_ratio=%.2f",
    map_points.size(), projected_count, spatial_neighbor_count, candidates.size(), points_3d.size(),
    std::max(6, stereo_vo_min_correspondences_), util::pose_optimization::kProjectionGatePx,
    util::pose_optimization::kMaxDescriptorDistance, util::pose_optimization::kDescriptorRatio);
  return points_3d.size() >= static_cast<size_t>(std::max(6, stereo_vo_min_correspondences_));
}

std::pair<Eigen::Isometry3d, bool> PoseOptimization::runMotionOnlyBA(
  const Eigen::Isometry3d & predicted_pose, const std::vector<Eigen::Vector3d> & points_3d,
  const std::vector<cv::Point2f> & points_2d) const
{
  if (points_3d.size() < 6 || points_3d.size() != points_2d.size()) {
    RCLCPP_DEBUG(
      util::pose_optimization::logger(),
      "GTSAM motion-only BA rejected: points_3d=%zu points_2d=%zu",
      points_3d.size(), points_2d.size());
    return {predicted_pose, false};
  }

  const gtsam::Key pose_key = gtsam::Symbol('x', 0);
  gtsam::NonlinearFactorGraph graph;
  const auto base_noise = gtsam::noiseModel::Isotropic::Sigma(
    2, util::pose_optimization::kGtsamReprojectionSigmaPx);
  const auto robust_noise =
    gtsam::noiseModel::Robust::Create(
    gtsam::noiseModel::mEstimator::Huber::Create(util::pose_optimization::kGtsamHuberK),
    base_noise);

  for (size_t i = 0; i < points_3d.size(); ++i) {
    graph.add(
      std::make_shared<util::pose_optimization::FixedLandmarkProjectionFactor>(
        pose_key, points_3d[i], points_2d[i], fx_, fy_, cx_, cy_, robust_noise));
  }

  gtsam::Values initial_values;
  initial_values.insert(
    pose_key, util::pose_optimization::opticalCameraPoseInWorld(predicted_pose));

  gtsam::LevenbergMarquardtParams params;
  params.setVerbosityLM("SILENT");
  params.setMaxIterations(30);
  params.setlambdaInitial(1e-3);

  try {
    gtsam::LevenbergMarquardtOptimizer optimizer(graph, initial_values, params);
    const gtsam::Values result = optimizer.optimize();
    const gtsam::Pose3 optimized_pose = result.at<gtsam::Pose3>(pose_key);
    const Eigen::Isometry3d pose_world_to_cam_body =
      util::pose_optimization::worldToCameraBodyPoseFromOpticalPoseInWorld(optimized_pose);
    RCLCPP_DEBUG(
      util::pose_optimization::logger(),
      "GTSAM motion-only BA accepted: correspondences=%zu initial_error=%.3f final_error=%.3f",
      points_3d.size(), graph.error(initial_values), graph.error(result));
    return {pose_world_to_cam_body, true};
  } catch (const std::exception & e) {
    RCLCPP_DEBUG(
      util::pose_optimization::logger(),
      "GTSAM motion-only BA failed: %s correspondences=%zu", e.what(), points_3d.size());
    return {predicted_pose, false};
  }
}

cv::Point2d PoseOptimization::projectPoint(
  const Eigen::Vector3d & point_world, const Eigen::Isometry3d & pose_world_to_cam) const
{
  const Eigen::Vector3d point_cam_body = pose_world_to_cam * point_world;
  const Eigen::Vector3d point_cam_optical =
    util::pose_optimization::mapToOptical(point_cam_body);
  if (point_cam_optical.z() <= 1e-6 || !point_cam_optical.allFinite()) {
    return cv::Point2d(
      std::numeric_limits<double>::quiet_NaN(), std::numeric_limits<double>::quiet_NaN());
  }

  return cv::Point2d(
    fx_ * point_cam_optical.x() / point_cam_optical.z() + cx_,
    fy_ * point_cam_optical.y() / point_cam_optical.z() + cy_);
}

}  // namespace visual_slam::tracking
