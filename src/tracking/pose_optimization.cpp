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

namespace visual_slam::tracking
{

namespace
{
constexpr double kProjectionGatePx = 50.0;
constexpr double kMaxDescriptorDistance = 70.0;
constexpr double kDescriptorRatio = 0.85;
constexpr int kProjectionDescriptorKnn = 5;
constexpr double kGtsamReprojectionSigmaPx = 2.0;
constexpr double kGtsamHuberK = 4.0;

rclcpp::Logger poseOptimizationLogger()
{
  return rclcpp::get_logger("visual_slam.pose_optimization");
}

Eigen::Matrix3d opticalToMapRotation()
{
  Eigen::Matrix3d rotation;
  rotation << 0.0, 0.0, 1.0,
    -1.0, 0.0, 0.0,
    0.0, -1.0, 0.0;
  return rotation;
}

Eigen::Vector3d mapToOptical(const Eigen::Vector3d & point_map_frame)
{
  return opticalToMapRotation().transpose() * point_map_frame;
}

gtsam::Pose3 eigenIsometryToPose3(const Eigen::Isometry3d & transform)
{
  return gtsam::Pose3(
    gtsam::Rot3(transform.linear()),
    gtsam::Point3(transform.translation()));
}

Eigen::Isometry3d pose3ToEigenIsometry(const gtsam::Pose3 & pose)
{
  Eigen::Isometry3d transform = Eigen::Isometry3d::Identity();
  transform.linear() = pose.rotation().matrix();
  transform.translation() = pose.translation();
  return transform;
}

gtsam::Pose3 opticalCameraPoseInWorld(const Eigen::Isometry3d & pose_world_to_cam_body)
{
  Eigen::Isometry3d pose_optical_to_body = Eigen::Isometry3d::Identity();
  pose_optical_to_body.linear() = opticalToMapRotation();

  const Eigen::Isometry3d pose_cam_body_to_world = pose_world_to_cam_body.inverse();
  const Eigen::Isometry3d pose_optical_to_world = pose_cam_body_to_world * pose_optical_to_body;
  return eigenIsometryToPose3(pose_optical_to_world);
}

Eigen::Isometry3d worldToCameraBodyPoseFromOpticalPoseInWorld(const gtsam::Pose3 & pose_optical_to_world)
{
  Eigen::Isometry3d pose_optical_to_body = Eigen::Isometry3d::Identity();
  pose_optical_to_body.linear() = opticalToMapRotation();

  const Eigen::Isometry3d pose_cam_body_to_world =
    pose3ToEigenIsometry(pose_optical_to_world) * pose_optical_to_body.inverse();
  return pose_cam_body_to_world.inverse();
}

cv::Mat mapPointDescriptorsMat(const std::vector<visual_slam::map::MapPoint> & map_points)
{
  cv::Mat descriptors(static_cast<int>(map_points.size()), 32, CV_8U);
  for (size_t row = 0; row < map_points.size(); ++row) {
    for (size_t col = 0; col < map_points[row].descriptor.size(); ++col) {
      descriptors.at<uint8_t>(static_cast<int>(row), static_cast<int>(col)) = map_points[row].descriptor[col];
    }
  }
  return descriptors;
}

class FixedLandmarkProjectionFactor : public gtsam::NoiseModelFactor1<gtsam::Pose3>
{
public:
  FixedLandmarkProjectionFactor(
    gtsam::Key pose_key, const Eigen::Vector3d & point_world, const cv::Point2f & measured,
    double fx, double fy, double cx, double cy, const gtsam::SharedNoiseModel & noise_model)
  : gtsam::NoiseModelFactor1<gtsam::Pose3>(noise_model, pose_key),
    point_world_(point_world.x(), point_world.y(), point_world.z()),
    measured_(static_cast<double>(measured.x), static_cast<double>(measured.y)),
    fx_(fx),
    fy_(fy),
    cx_(cx),
    cy_(cy)
  {
  }

  gtsam::Vector evaluateError(
    const gtsam::Pose3 & pose_optical_to_world,
    gtsam::OptionalMatrixType H) const override
  {
    const auto error_function = [this](const gtsam::Pose3 & pose) {
      return projectError(pose);
    };

    if (H) {
      *H = gtsam::numericalDerivative11<gtsam::Vector2, gtsam::Pose3>(error_function, pose_optical_to_world);
    }
    return error_function(pose_optical_to_world);
  }

private:
  gtsam::Vector2 projectError(const gtsam::Pose3 & pose_optical_to_world) const
  {
    const gtsam::Point3 point_cam = pose_optical_to_world.transformTo(point_world_);
    const double z = point_cam.z();
    if (z <= 1e-6 || !std::isfinite(point_cam.x()) || !std::isfinite(point_cam.y()) || !std::isfinite(z)) {
      return gtsam::Vector2(1.0e3, 1.0e3);
    }

    const gtsam::Vector2 projected(
      fx_ * point_cam.x() / z + cx_,
      fy_ * point_cam.y() / z + cy_);
    return projected - measured_;
  }

  gtsam::Point3 point_world_;
  gtsam::Vector2 measured_;
  double fx_;
  double fy_;
  double cx_;
  double cy_;
};

}  // namespace

PoseOptimization::PoseOptimization(
  int min_feature_count, int stereo_vo_min_correspondences, int submap_window_size)
: min_feature_count_(min_feature_count),
  stereo_vo_min_correspondences_(stereo_vo_min_correspondences),
  submap_window_size_(std::max(1, submap_window_size))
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
  if (trackByProjection(keypoints_left, descriptors_left, pose_prior, map_db, submap_points_3d, submap_points_2d)) {
    const auto [optimized_pose, ok] = runMotionOnlyBA(pose_prior, submap_points_3d, submap_points_2d);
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

bool PoseOptimization::runFullBundleAdjustmentStub(visual_slam::map::GlobalMap & map_db) const
{
  visual_slam::map::Submap submap(submap_window_size_);
  submap.runFullBundleAdjustment(map_db);
  return true;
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

  visual_slam::map::Submap submap(submap_window_size_);
  const auto map_points = submap.activeMapPoints(map_db);
  if (map_points.empty()) {
    return false;
  }

  struct ProjectionCandidate
  {
    size_t map_point_index{0};
    int feature_index{-1};
    int descriptor_distance{0};
    int second_descriptor_distance{std::numeric_limits<int>::max()};
    double reprojection_distance_px{0.0};
  };

  std::vector<ProjectionCandidate> candidates;
  candidates.reserve(map_points.size());
  const double projection_gate_sq = kProjectionGatePx * kProjectionGatePx;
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

  const cv::Mat map_descriptors = mapPointDescriptorsMat(map_points);
  std::vector<std::vector<cv::DMatch>> descriptor_matches;
  cv::BFMatcher matcher(cv::NORM_HAMMING);
  matcher.knnMatch(map_descriptors, descriptors, descriptor_matches, kProjectionDescriptorKnn);

  for (const auto & matches : descriptor_matches) {
    if (matches.empty()) {
      continue;
    }

    ProjectionCandidate best_candidate;
    best_candidate.descriptor_distance = std::numeric_limits<int>::max();
    best_candidate.second_descriptor_distance = matches.size() > 1 ?
      static_cast<int>(matches[1].distance) :
      std::numeric_limits<int>::max();

    for (const auto & match : matches) {
      // if (
      //   match.queryIdx < 0 || match.trainIdx < 0 ||
      //   match.queryIdx >= static_cast<int>(map_points.size()) ||
      //   match.trainIdx >= static_cast<int>(keypoints.size()))
      // {
      //   continue;
      // }

      const size_t point_index = static_cast<size_t>(match.queryIdx);
      // if (!projected_valid[point_index]) {
      //   continue;
      // }
      // if (match.distance > static_cast<float>(kMaxDescriptorDistance)) {
      //   continue;
      // }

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
      if (best_candidate.feature_index < 0) {
        ++spatial_neighbor_count;
      }
      best_candidate.map_point_index = point_index;
      best_candidate.feature_index = match.trainIdx;
      best_candidate.descriptor_distance = descriptor_distance;
      best_candidate.reprojection_distance_px = reprojection_distance;
      break;
    }

    if (best_candidate.feature_index >= 0) {
      if (
        best_candidate.second_descriptor_distance != std::numeric_limits<int>::max() &&
        static_cast<double>(best_candidate.descriptor_distance) >
          kDescriptorRatio * static_cast<double>(best_candidate.second_descriptor_distance))
      {
        continue;
      }
      candidates.push_back(best_candidate);
    }
  }

  std::sort(candidates.begin(), candidates.end(), [](const auto & a, const auto & b) {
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
    if (points_3d.size() >= static_cast<size_t>(std::max(min_feature_count_, stereo_vo_min_correspondences_ * 4))) {
      break;
    }
  }
  RCLCPP_DEBUG(
    poseOptimizationLogger(),
    "Projection tracking: map_points=%zu projected=%zu spatial_neighbors=%zu descriptor_candidates=%zu correspondences=%zu min_required=%d projection_gate_px=%.1f descriptor_gate=%g descriptor_ratio=%.2f",
    map_points.size(), projected_count, spatial_neighbor_count, candidates.size(), points_3d.size(),
    std::max(6, stereo_vo_min_correspondences_), kProjectionGatePx, kMaxDescriptorDistance, kDescriptorRatio);
  return points_3d.size() >= static_cast<size_t>(std::max(6, stereo_vo_min_correspondences_));
}

std::pair<Eigen::Isometry3d, bool> PoseOptimization::runMotionOnlyBA(
  const Eigen::Isometry3d & predicted_pose, const std::vector<Eigen::Vector3d> & points_3d,
  const std::vector<cv::Point2f> & points_2d) const
{
  if (points_3d.size() < 6 || points_3d.size() != points_2d.size()) {
    RCLCPP_DEBUG(
      poseOptimizationLogger(), "GTSAM motion-only BA rejected: points_3d=%zu points_2d=%zu",
      points_3d.size(), points_2d.size());
    return {predicted_pose, false};
  }

  const gtsam::Key pose_key = gtsam::Symbol('x', 0);
  gtsam::NonlinearFactorGraph graph;
  const auto base_noise = gtsam::noiseModel::Isotropic::Sigma(2, kGtsamReprojectionSigmaPx);
  const auto robust_noise =
    gtsam::noiseModel::Robust::Create(gtsam::noiseModel::mEstimator::Huber::Create(kGtsamHuberK), base_noise);

  for (size_t i = 0; i < points_3d.size(); ++i) {
    graph.add(std::make_shared<FixedLandmarkProjectionFactor>(
      pose_key, points_3d[i], points_2d[i], fx_, fy_, cx_, cy_, robust_noise));
  }

  gtsam::Values initial_values;
  initial_values.insert(pose_key, opticalCameraPoseInWorld(predicted_pose));

  gtsam::LevenbergMarquardtParams params;
  params.setVerbosityLM("SILENT");
  params.setMaxIterations(30);
  params.setlambdaInitial(1e-3);

  try {
    gtsam::LevenbergMarquardtOptimizer optimizer(graph, initial_values, params);
    const gtsam::Values result = optimizer.optimize();
    const gtsam::Pose3 optimized_pose = result.at<gtsam::Pose3>(pose_key);
    const Eigen::Isometry3d pose_world_to_cam_body =
      worldToCameraBodyPoseFromOpticalPoseInWorld(optimized_pose);
    RCLCPP_DEBUG(
      poseOptimizationLogger(),
      "GTSAM motion-only BA accepted: correspondences=%zu initial_error=%.3f final_error=%.3f",
      points_3d.size(), graph.error(initial_values), graph.error(result));
    return {pose_world_to_cam_body, true};
  } catch (const std::exception & e) {
    RCLCPP_DEBUG(
      poseOptimizationLogger(), "GTSAM motion-only BA failed: %s correspondences=%zu", e.what(), points_3d.size());
    return {predicted_pose, false};
  }
}

cv::Point2d PoseOptimization::projectPoint(
  const Eigen::Vector3d & point_world, const Eigen::Isometry3d & pose_world_to_cam) const
{
  const Eigen::Vector3d point_cam_body = pose_world_to_cam * point_world;
  const Eigen::Vector3d point_cam_optical = mapToOptical(point_cam_body);
  if (point_cam_optical.z() <= 1e-6 || !point_cam_optical.allFinite()) {
    return cv::Point2d(
      std::numeric_limits<double>::quiet_NaN(), std::numeric_limits<double>::quiet_NaN());
  }

  return cv::Point2d(
    fx_ * point_cam_optical.x() / point_cam_optical.z() + cx_,
    fy_ * point_cam_optical.y() / point_cam_optical.z() + cy_);
}

}  // namespace visual_slam::tracking
