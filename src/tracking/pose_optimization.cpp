#include "visual_slam/tracking/pose_optimization.hpp"

#include <algorithm>
#include <cmath>
#include <limits>

#include <opencv2/calib3d.hpp>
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
constexpr double kPnPRansacReprojectionErrorPx = 4.0;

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

Eigen::Isometry3d opticalPoseToMapPose(const cv::Mat & rvec, const cv::Mat & tvec)
{
  cv::Mat rotation_cv;
  cv::Rodrigues(rvec, rotation_cv);

  Eigen::Matrix3d rotation_optical;
  Eigen::Vector3d translation_optical;
  for (int r = 0; r < 3; ++r) {
    translation_optical(r) = tvec.at<double>(r, 0);
    for (int c = 0; c < 3; ++c) {
      rotation_optical(r, c) = rotation_cv.at<double>(r, c);
    }
  }

  Eigen::Isometry3d pose = Eigen::Isometry3d::Identity();
  const Eigen::Matrix3d optical_to_map = opticalToMapRotation();
  pose.linear() = optical_to_map * rotation_optical;
  pose.translation() = optical_to_map * translation_optical;
  return pose;
}

void mapPoseToOpticalPose(const Eigen::Isometry3d & pose_world_to_cam, cv::Mat & rvec, cv::Mat & tvec)
{
  const Eigen::Matrix3d map_to_optical = opticalToMapRotation().transpose();
  const Eigen::Matrix3d rotation_optical = map_to_optical * pose_world_to_cam.linear();
  const Eigen::Vector3d translation_optical = mapToOptical(pose_world_to_cam.translation());

  cv::Mat rotation_cv(3, 3, CV_64F);
  tvec.create(3, 1, CV_64F);
  for (int r = 0; r < 3; ++r) {
    tvec.at<double>(r, 0) = translation_optical(r);
    for (int c = 0; c < 3; ++c) {
      rotation_cv.at<double>(r, c) = rotation_optical(r, c);
    }
  }
  cv::Rodrigues(rotation_cv, rvec);
}

int descriptorDistance(
  const std::array<uint8_t, 32> & map_descriptor, const cv::Mat & descriptors, int descriptor_row)
{
  if (
    descriptors.empty() || descriptors.type() != CV_8U || descriptors.cols < 32 ||
    descriptor_row < 0 || descriptor_row >= descriptors.rows)
  {
    return std::numeric_limits<int>::max();
  }

  int distance = 0;
  const uint8_t * feature_descriptor = descriptors.ptr<uint8_t>(descriptor_row);
  for (size_t i = 0; i < map_descriptor.size(); ++i) {
    distance += __builtin_popcount(static_cast<unsigned>(map_descriptor[i] ^ feature_descriptor[i]));
  }
  return distance;
}

}  // namespace

PoseOptimization::PoseOptimization(
  int min_feature_count, double fx, double fy, double cx, double cy, double gravity,
  bool use_imu_preintegration, bool stereo_vo_enable, double stereo_vo_max_vertical_px,
  int stereo_vo_min_correspondences, int submap_window_size)
: min_feature_count_(min_feature_count),
  fx_(fx),
  fy_(fy),
  cx_(cx),
  cy_(cy),
  use_imu_(use_imu_preintegration),
  stereo_vo_min_correspondences_(stereo_vo_min_correspondences),
  submap_window_size_(std::max(1, submap_window_size))
{
  (void)stereo_vo_enable;
  (void)stereo_vo_max_vertical_px;
  (void)gravity;
}

void PoseOptimization::setCameraIntrinsics(double fx, double fy, double cx, double cy)
{
  fx_ = fx;
  fy_ = fy;
  cx_ = cx;
  cy_ = cy;
}

void PoseOptimization::setUseImuPreintegration(bool enabled)
{
  use_imu_ = enabled;
}

bool PoseOptimization::useImuPreintegration() const
{
  return use_imu_;
}

void PoseOptimization::setStereoVisualOdometryParams(
  bool enable, double max_vertical_disparity_px, int min_correspondences)
{
  (void)enable;
  (void)max_vertical_disparity_px;
  stereo_vo_min_correspondences_ = min_correspondences;
}

void PoseOptimization::integrateImu(const sensor_msgs::msg::Imu & msg)
{
  (void)msg;
}

visual_slam::map::Frame PoseOptimization::processLeftFrame(
  const sensor_msgs::msg::Image & left_msg, const std::vector<cv::KeyPoint> & keypoints_left,
  const cv::Mat & descriptors_left, const Eigen::Isometry3d & pose_prior, visual_slam::map::GlobalMap & map_db)
{
  visual_slam::map::Frame frame;
  frame.id = frame_id_++;
  frame.stamp_sec = rclcpp::Time(left_msg.header.stamp).seconds();
  frame.feature_count = static_cast<int>(keypoints_left.size());
  frame.pose = pose_prior;

  runPoseRefinementOnFrame(frame, pose_prior, {}, {});

  std::vector<Eigen::Vector3d> points_3d;
  std::vector<cv::Point2f> points_2d;
  if (trackByProjection(keypoints_left, descriptors_left, pose_prior, map_db, points_3d, points_2d)) {
    const auto [optimized_pose, ok] = runMotionOnlyBA(pose_prior, points_3d, points_2d);
    if (ok) {
      frame.pose = optimized_pose;
      last_track_stage_ = "submap_motion_only_ba";
    } else {
      last_track_stage_ = "submap_pnp_failed";
    }
  } else {
    last_track_stage_ = "not_enough_submap_matches";
  }
  last_correspondence_count_ = static_cast<int>(points_3d.size());
  return frame;
}

visual_slam::map::Frame PoseOptimization::processStereoTrackingFrame(
  const sensor_msgs::msg::Image & left_msg, const std::vector<cv::KeyPoint> & keypoints_left,
  const cv::Mat & descriptors_left, const std::vector<cv::KeyPoint> & keypoints_right,
  const cv::Mat & descriptors_right, const cv::Mat & P_left_34, const cv::Mat & P_right_34,
  const Eigen::Isometry3d & pose_prior, visual_slam::map::GlobalMap & map_db)
{
  (void)keypoints_right;
  (void)descriptors_right;
  (void)P_left_34;
  (void)P_right_34;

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

gtsam::Pose3 PoseOptimization::consumePosePrediction()
{
  return gtsam::Pose3();
}

void PoseOptimization::runPoseRefinementOnFrame(
  visual_slam::map::Frame & frame, const Eigen::Isometry3d & pose_prior,
  const std::vector<Eigen::Vector3d> & points_3d, const std::vector<cv::Point2f> & points_2d)
{
  if (points_3d.empty() || points_2d.empty()) {
    frame.pose = pose_prior;
    return;
  }
  const auto [optimized_pose, ok] = runMotionOnlyBA(pose_prior, points_3d, points_2d);
  frame.pose = ok ? optimized_pose : pose_prior;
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
  size_t projected_count = 0;
  size_t spatial_neighbor_count = 0;
  for (size_t point_index = 0; point_index < map_points.size(); ++point_index) {
    const auto & point = map_points[point_index];
    const cv::Point2d projected = projectPoint(point.position, pose_prior);
    if (!std::isfinite(projected.x) || !std::isfinite(projected.y)) {
      continue;
    }
    ++projected_count;

    ProjectionCandidate best_candidate;
    best_candidate.map_point_index = point_index;
    int best_descriptor_distance = std::numeric_limits<int>::max();
    int second_descriptor_distance = std::numeric_limits<int>::max();
    double best_reprojection_distance = std::numeric_limits<double>::infinity();
    bool has_spatial_neighbor = false;
    for (size_t feature_index = 0; feature_index < keypoints.size(); ++feature_index) {
      const cv::Point2f & observed = keypoints[feature_index].pt;
      const double dx = projected.x - static_cast<double>(observed.x);
      const double dy = projected.y - static_cast<double>(observed.y);
      const double reprojection_distance_sq = dx * dx + dy * dy;
      if (reprojection_distance_sq > projection_gate_sq) {
        continue;
      }
      has_spatial_neighbor = true;

      const int hamming_distance =
        descriptorDistance(point.descriptor, descriptors, static_cast<int>(feature_index));
      if (hamming_distance > kMaxDescriptorDistance) {
        continue;
      }

      const double reprojection_distance = std::sqrt(reprojection_distance_sq);
      if (
        hamming_distance < best_descriptor_distance ||
        (hamming_distance == best_descriptor_distance && reprojection_distance < best_reprojection_distance))
      {
        second_descriptor_distance = best_descriptor_distance;
        best_descriptor_distance = hamming_distance;
        best_reprojection_distance = reprojection_distance;
        best_candidate.feature_index = static_cast<int>(feature_index);
        best_candidate.descriptor_distance = hamming_distance;
        best_candidate.reprojection_distance_px = reprojection_distance;
      } else if (hamming_distance < second_descriptor_distance) {
        second_descriptor_distance = hamming_distance;
      }
    }

    if (has_spatial_neighbor) {
      ++spatial_neighbor_count;
    }
    if (best_candidate.feature_index >= 0) {
      best_candidate.second_descriptor_distance = second_descriptor_distance;
      if (
        second_descriptor_distance != std::numeric_limits<int>::max() &&
        static_cast<double>(best_candidate.descriptor_distance) >
          kDescriptorRatio * static_cast<double>(second_descriptor_distance))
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

bool PoseOptimization::trySolvePnPRansac(
  const std::vector<Eigen::Vector3d> & points_3d, const std::vector<cv::Point2f> & points_2d,
  Eigen::Isometry3d & pose_world_to_cam, std::vector<int> & inlier_indices) const
{
  inlier_indices.clear();
  if (points_3d.size() < 6 || points_3d.size() != points_2d.size()) {
    return false;
  }

  std::vector<cv::Point3f> object_points;
  object_points.reserve(points_3d.size());
  for (const auto & point : points_3d) {
    object_points.emplace_back(
      static_cast<float>(point.x()), static_cast<float>(point.y()), static_cast<float>(point.z()));
  }

  cv::Mat camera_matrix = (cv::Mat_<double>(3, 3) << fx_, 0.0, cx_, 0.0, fy_, cy_, 0.0, 0.0, 1.0);
  cv::Mat dist_coeffs = cv::Mat::zeros(4, 1, CV_64F);
  cv::Mat rvec;
  cv::Mat tvec;
  mapPoseToOpticalPose(pose_world_to_cam, rvec, tvec);

  std::vector<int> inliers;
  const bool ok = cv::solvePnPRansac(
    object_points, points_2d, camera_matrix, dist_coeffs, rvec, tvec, true, 100,
    kPnPRansacReprojectionErrorPx, 0.99, inliers,
    cv::SOLVEPNP_ITERATIVE);
  RCLCPP_DEBUG(
    poseOptimizationLogger(), "PnP RANSAC: correspondences=%zu ok=%d inliers=%zu min_inliers=%d",
    points_3d.size(), ok ? 1 : 0, inliers.size(), std::max(6, stereo_vo_min_correspondences_ / 2));
  if (!ok || inliers.size() < static_cast<size_t>(std::max(6, stereo_vo_min_correspondences_ / 2))) {
    return false;
  }

  pose_world_to_cam = opticalPoseToMapPose(rvec, tvec);
  inlier_indices = std::move(inliers);
  return true;
}

std::pair<Eigen::Isometry3d, bool> PoseOptimization::runMotionOnlyBA(
  const Eigen::Isometry3d & predicted_pose, const std::vector<Eigen::Vector3d> & points_3d,
  const std::vector<cv::Point2f> & points_2d) const
{
  if (points_3d.size() < 6 || points_3d.size() != points_2d.size()) {
    RCLCPP_DEBUG(
      poseOptimizationLogger(), "Motion-only BA rejected before PnP: points_3d=%zu points_2d=%zu",
      points_3d.size(), points_2d.size());
    return {predicted_pose, false};
  }

  Eigen::Isometry3d pose = predicted_pose;
  std::vector<int> inlier_indices;
  if (!trySolvePnPRansac(points_3d, points_2d, pose, inlier_indices)) {
    RCLCPP_DEBUG(
      poseOptimizationLogger(), "Motion-only BA failed: PnP RANSAC rejected correspondences=%zu",
      points_3d.size());
    return {predicted_pose, false};
  }

  if (!optimizePoseHuber(points_3d, points_2d, inlier_indices, pose)) {
    RCLCPP_DEBUG(
      poseOptimizationLogger(),
      "Motion-only BA accepted PnP pose without LM refine: correspondences=%zu pnp_inliers=%zu",
      points_3d.size(), inlier_indices.size());
    return {pose, true};
  }
  RCLCPP_DEBUG(
    poseOptimizationLogger(),
    "Motion-only BA accepted LM-refined pose: correspondences=%zu pnp_inliers=%zu",
    points_3d.size(), inlier_indices.size());
  return {pose, true};
}

bool PoseOptimization::optimizePoseHuber(
  const std::vector<Eigen::Vector3d> & points_3d, const std::vector<cv::Point2f> & points_2d,
  const std::vector<int> & inlier_indices, Eigen::Isometry3d & pose) const
{
  if (points_3d.size() < 6 || points_3d.size() != points_2d.size()) {
    return false;
  }

  std::vector<cv::Point3f> object_points;
  std::vector<cv::Point2f> image_points;
  object_points.reserve(points_3d.size());
  image_points.reserve(points_2d.size());

  const auto append_inlier = [&](size_t i) {
    if (i >= points_3d.size()) {
      return;
    }
    const cv::Point2d projected = projectPoint(points_3d[i], pose);
    if (!std::isfinite(projected.x) || !std::isfinite(projected.y)) {
      return;
    }
    const double dx = projected.x - points_2d[i].x;
    const double dy = projected.y - points_2d[i].y;
    if (std::sqrt(dx * dx + dy * dy) > kProjectionGatePx) {
      return;
    }
    object_points.emplace_back(
      static_cast<float>(points_3d[i].x()), static_cast<float>(points_3d[i].y()),
      static_cast<float>(points_3d[i].z()));
    image_points.push_back(points_2d[i]);
  };

  if (!inlier_indices.empty()) {
    for (const int index : inlier_indices) {
      if (index >= 0) {
        append_inlier(static_cast<size_t>(index));
      }
    }
  } else {
    for (size_t i = 0; i < points_3d.size(); ++i) {
      append_inlier(i);
    }
  }

  if (object_points.size() < 6) {
    RCLCPP_DEBUG(
      poseOptimizationLogger(),
      "Motion-only BA LM refine skipped: usable_inliers=%zu pnp_inliers=%zu",
      object_points.size(), inlier_indices.size());
    return false;
  }

  cv::Mat camera_matrix = (cv::Mat_<double>(3, 3) << fx_, 0.0, cx_, 0.0, fy_, cy_, 0.0, 0.0, 1.0);
  cv::Mat dist_coeffs = cv::Mat::zeros(4, 1, CV_64F);
  cv::Mat rvec;
  cv::Mat tvec;
  mapPoseToOpticalPose(pose, rvec, tvec);
  cv::solvePnPRefineLM(object_points, image_points, camera_matrix, dist_coeffs, rvec, tvec);
  pose = opticalPoseToMapPose(rvec, tvec);
  RCLCPP_DEBUG(
    poseOptimizationLogger(), "Motion-only BA LM refine: optimized_inliers=%zu",
    object_points.size());
  return true;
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
