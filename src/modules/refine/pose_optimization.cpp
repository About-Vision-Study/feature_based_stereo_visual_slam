#include "visual_slam/modules/refine/pose_optimization.hpp"

#include <algorithm>
#include <cmath>
#include <exception>
#include <limits>
#include <numeric>

#include <gtsam/base/numericalDerivative.h>
#include <gtsam/geometry/Pose3.h>
#include <opencv2/calib3d.hpp>
#include <gtsam/nonlinear/LevenbergMarquardtOptimizer.h>
#include <gtsam/nonlinear/NonlinearFactor.h>
#include <gtsam/nonlinear/NonlinearFactorGraph.h>
#include <gtsam/nonlinear/Values.h>
#include <gtsam/slam/PriorFactor.h>
#include <gtsam/base/make_shared.h>
#include <gtsam/inference/Symbol.h>
#include <rclcpp/logging.hpp>
#include <rclcpp/time.hpp>

#include "visual_slam/core/interfaces/map_store.hpp"
#include "visual_slam/modules/refine/ba_factors.hpp"

namespace visual_slam::tracking
{

namespace
{

int descriptorHammingDistance(
  const std::array<uint8_t, 32> & lhs,
  const std::array<uint8_t, 32> & rhs)
{
  int distance = 0;
  for (size_t i = 0; i < lhs.size(); ++i) {
    distance += __builtin_popcount(static_cast<unsigned>(lhs[i] ^ rhs[i]));
  }
  return distance;
}

double rotationAngleDeg(const Eigen::Matrix3d & rotation)
{
  const double trace = rotation.trace();
  const double cos_angle = std::clamp((trace - 1.0) * 0.5, -1.0, 1.0);
  return std::acos(cos_angle) * 180.0 / M_PI;
}

bool finiteIsometry(const Eigen::Isometry3d & pose)
{
  return pose.matrix().allFinite();
}

}  // namespace

PoseOptimization::PoseOptimization(
  int min_feature_count, int stereo_vo_min_correspondences,
  const visual_slam::map::ILocalRefinerFactory & refiner_factory,
  const CoarseTrackingParams & coarse_tracking_params)
: min_feature_count_(min_feature_count),
  stereo_vo_min_correspondences_(stereo_vo_min_correspondences),
  refiner_factory_(refiner_factory),
  coarse_tracking_params_(coarse_tracking_params)
{
  coarse_tracking_params_.spatial_gate_m =                  std::max(1e-6, coarse_tracking_params_.spatial_gate_m);
  coarse_tracking_params_.max_descriptor_distance=          std::max(0, coarse_tracking_params_.max_descriptor_distance);
  coarse_tracking_params_.descriptor_ratio =                std::clamp(coarse_tracking_params_.descriptor_ratio, 0.0, 1.0);
  coarse_tracking_params_.minimum_correspondences =         std::max(3, coarse_tracking_params_.minimum_correspondences);
  coarse_tracking_params_.minimum_inliers =                 std::max(3, coarse_tracking_params_.minimum_inliers);
  coarse_tracking_params_.minimum_inlier_ratio =            std::clamp(coarse_tracking_params_.minimum_inlier_ratio, 0.0, 1.0);
  coarse_tracking_params_.inlier_residual_m =               std::max(1e-6, coarse_tracking_params_.inlier_residual_m);
  coarse_tracking_params_.maximum_mean_residual_m =         std::max(1e-6, coarse_tracking_params_.maximum_mean_residual_m);
  coarse_tracking_params_.maximum_translation_increment_m = std::max(1e-6, coarse_tracking_params_.maximum_translation_increment_m);
  coarse_tracking_params_.maximum_rotation_increment_deg =  std::max(1e-6, coarse_tracking_params_.maximum_rotation_increment_deg);
  coarse_tracking_params_.noise_sigma_m =                   std::max(1e-6, coarse_tracking_params_.noise_sigma_m);
  coarse_tracking_params_.huber_k =                         std::max(1e-6, coarse_tracking_params_.huber_k);
  coarse_tracking_params_.max_iterations =                  std::max(1, coarse_tracking_params_.max_iterations);
}

void PoseOptimization::setCameraIntrinsics(double fx, double fy, double cx, double cy)
{
  fx_ = fx;
  fy_ = fy;
  cx_ = cx;
  cy_ = cy;
}

void PoseOptimization::setRotationPrior(
  const std::optional<Eigen::Isometry3d> & world_to_cam_predicted,
  double sigma_rad)
{
  if (world_to_cam_predicted.has_value() && sigma_rad > 0.0 &&
    finiteIsometry(world_to_cam_predicted.value()))
  {
    rotation_prior_world_to_cam_ = world_to_cam_predicted;
    rotation_prior_sigma_rad_ = sigma_rad;
  } else {
    rotation_prior_world_to_cam_.reset();
    rotation_prior_sigma_rad_ = 0.0;
  }
}

visual_slam::map::Frame PoseOptimization::processStereoTrackingFrame(
  const sensor_msgs::msg::Image & left_msg, const std::vector<cv::KeyPoint> & keypoints_left,
  const cv::Mat & descriptors_left,
  const std::vector<visual_slam::map::StereoFeaturePoint> & stereo_points,
  const Eigen::Isometry3d & pose_prior,
  visual_slam::map::IMapStore & map_db)
{
  visual_slam::map::Frame frame;
  frame.id = frame_id_++;
  frame.stamp_sec = rclcpp::Time(left_msg.header.stamp).seconds();
  frame.feature_count = static_cast<int>(keypoints_left.size());
  frame.pose = pose_prior;

  // One snapshot of the active local map per frame; both the coarse 3D
  // matcher and the projection fallback reuse it. Each activeMapPoints()
  // call recomputes covisibility over the whole map and copies it, so the
  // previous one-call-per-stage pattern dominated per-frame tracking cost.
  const auto local_map_points =
    refiner_factory_.create()->activeMapPoints(map_db);

  Eigen::Isometry3d ba_initial_pose = pose_prior;
  std::vector<Eigen::Vector3d> submap_points_3d;
  std::vector<cv::Point2f> submap_points_2d;
  if (coarse_tracking_params_.enabled) {
    std::vector<Eigen::Vector3d> current_points_camera;
    std::vector<Eigen::Vector3d> coarse_map_points_world;
    std::vector<cv::Point2f> coarse_left_pixels;
    if (matchStereoPointsToSubmap3d(
        stereo_points, pose_prior, local_map_points, current_points_camera,
        coarse_map_points_world, coarse_left_pixels))
    {
      const auto [coarse_pose, coarse_ok] =
        runPointToPointCoarseOptimization(
        pose_prior, current_points_camera, coarse_map_points_world);
      if (coarse_ok) {
        ba_initial_pose = coarse_pose;
        submap_points_3d = std::move(coarse_map_points_world);
        submap_points_2d = std::move(coarse_left_pixels);
        last_track_stage_ = "coarse_3d_ready";
      } else {
        last_track_stage_ = "coarse_3d_failed";
      }
      last_correspondence_count_ = static_cast<int>(current_points_camera.size());
    } else {
      last_track_stage_ = "not_enough_3d_matches";
      last_correspondence_count_ = 0;
    }
  }

  if (!submap_points_3d.empty()) {
    const auto [optimized_pose, ok] =
      runMotionOnlyBA(ba_initial_pose, submap_points_3d, submap_points_2d);
    if (ok) {
      frame.pose = optimized_pose;
      last_track_stage_ = "coarse_3d_motion_only_ba";
      last_correspondence_count_ = static_cast<int>(submap_points_3d.size());
      consecutive_failures_ = 0;
      updateFrameToFrameReference(stereo_points, frame.pose, true);
      return frame;
    }
    last_track_stage_ = "coarse_3d_ba_failed";
  }

  // Recovery mode: after a few missed frames the prior can sit outside the
  // nominal 50px association gate (typically at turn onset); widen the gate
  // so the just-extended submap can be re-acquired instead of staying lost.
  // The wide gate admits many wrong associations, so recovery demands a much
  // stronger RANSAC consensus before a pose is accepted — and only such a
  // consensus may override the pose-increment gate.
  const bool recovery_mode = consecutive_failures_ >= 5;
  const double projection_gate_scale = recovery_mode ? 3.0 : 1.0;
  const int pnp_min_inliers = recovery_mode ?
    12 : std::max(6, stereo_vo_min_correspondences_);
  if (trackByProjection(
      keypoints_left, descriptors_left, pose_prior, local_map_points,
      submap_points_3d, submap_points_2d, projection_gate_scale))
  {
    const auto [ransac_pose, ransac_ok] =
      runPnpRansac(submap_points_3d, submap_points_2d, pnp_min_inliers);
    if (recovery_mode && !ransac_ok) {
      // Wide-gate associations without a consensus are mostly wrong; do not
      // hand them to the (outlier-blind post-RANSAC) refinement. The
      // frame-to-frame fallback below still gets its chance.
      last_track_stage_ = "recovery_pnp_failed";
      last_correspondence_count_ =
        static_cast<int>(submap_points_3d.size());
    } else {
      // A large jump from the prior is only trustworthy on a strong
      // consensus (points_3d now holds exactly the RANSAC inliers).
      const bool allow_large_increment =
        recovery_mode && ransac_ok && submap_points_3d.size() >= 20;
      const auto [optimized_pose, ok] = runMotionOnlyBA(
        ransac_ok ? ransac_pose : pose_prior, submap_points_3d,
        submap_points_2d, allow_large_increment);
      if (ok) {
        frame.pose = optimized_pose;
        last_track_stage_ = "submap_motion_only_ba";
        consecutive_failures_ = 0;
        updateFrameToFrameReference(stereo_points, frame.pose, true);
        return frame;
      }
      last_track_stage_ = "submap_pnp_failed";
      last_correspondence_count_ = static_cast<int>(submap_points_3d.size());
    }
  } else {
    last_track_stage_ = "not_enough_submap_matches";
    last_correspondence_count_ = 0;
  }

  // Map-free fallback: chain off the previous frame's stereo points.
  const auto [frame_to_frame_pose, frame_to_frame_ok] =
    trackFrameToFrame(keypoints_left, descriptors_left, pose_prior);
  if (frame_to_frame_ok) {
    frame.pose = frame_to_frame_pose;
    last_track_stage_ = "frame_to_frame_vo";
    consecutive_failures_ = 0;
    updateFrameToFrameReference(stereo_points, frame.pose, true);
    return frame;
  }

  ++consecutive_failures_;
  // Seed the frame-to-frame reference from the prior even on failure in two
  // cases, so tracking bridges the gap instead of collapsing:
  //  (a) Bootstrap — while the map is still 1-2 keyframes, the first failure
  //      otherwise stalls forever: a rejected pose blocks keyframe creation
  //      (map-poisoning guard), the map never grows past the initial ~450
  //      points, and every later frame matches the same stale set and fails.
  //  (b) A single-frame dropout — the IMU rotation prior keeps the predicted
  //      pose accurate across one missed frame, so seeding lets f2f VO
  //      re-acquire next frame instead of losing tracking. Kept to one frame:
  //      chaining longer accumulates dead-reckoning drift that hurts ATE more
  //      than the occasional relocalization it avoids.
  const bool bootstrap_seed = map_db.allKeyframes().size() <= 2;
  const bool short_dropout_seed = consecutive_failures_ <= 1;
  const bool seed =
    (bootstrap_seed || short_dropout_seed) && finiteIsometry(frame.pose);
  updateFrameToFrameReference(stereo_points, frame.pose, seed);
  return frame;
}

void PoseOptimization::updateFrameToFrameReference(
  const std::vector<visual_slam::map::StereoFeaturePoint> & stereo_points,
  const Eigen::Isometry3d & pose_world_to_cam, bool pose_accepted)
{
  if (!pose_accepted || stereo_points.empty() ||
    !finiteIsometry(pose_world_to_cam))
  {
    // Chaining off an unknown pose would just re-anchor the drift; the
    // reference stays invalid until a pose is accepted again.
    frame_reference_valid_ = false;
    return;
  }

  const Eigen::Isometry3d pose_cam_to_world = pose_world_to_cam.inverse();
  frame_reference_points_world_.clear();
  frame_reference_points_world_.reserve(stereo_points.size());
  frame_reference_descriptors_.create(
    static_cast<int>(stereo_points.size()), 32, CV_8U);
  int row = 0;
  for (const auto & stereo_point : stereo_points) {
    if (!stereo_point.position_camera.allFinite()) {
      continue;
    }
    frame_reference_points_world_.push_back(
      pose_cam_to_world * stereo_point.position_camera);
    for (size_t col = 0; col < 32; ++col) {
      frame_reference_descriptors_.at<uint8_t>(row, static_cast<int>(col)) =
        stereo_point.descriptor[col];
    }
    ++row;
  }
  frame_reference_descriptors_ = frame_reference_descriptors_.rowRange(0, row);
  frame_reference_valid_ = row >= 30;
}

std::pair<Eigen::Isometry3d, bool> PoseOptimization::trackFrameToFrame(
  const std::vector<cv::KeyPoint> & keypoints, const cv::Mat & descriptors,
  const Eigen::Isometry3d & pose_prior)
{
  constexpr int kMinInliers = 25;
  constexpr double kMinInlierRatio = 0.4;
  constexpr float kMaxDescriptorDistance = 60.0F;
  constexpr float kDescriptorRatio = 0.75F;

  if (!frame_reference_valid_ || keypoints.empty() || descriptors.empty()) {
    return {pose_prior, false};
  }

  cv::BFMatcher matcher(cv::NORM_HAMMING);
  std::vector<std::vector<cv::DMatch>> knn_matches;
  matcher.knnMatch(frame_reference_descriptors_, descriptors, knn_matches, 2);

  std::unordered_map<int, cv::DMatch> best_by_feature;
  for (const auto & matches : knn_matches) {
    if (matches.empty() || matches[0].distance > kMaxDescriptorDistance) {
      continue;
    }
    if (matches.size() > 1 &&
      matches[0].distance > kDescriptorRatio * matches[1].distance)
    {
      continue;
    }
    const auto existing = best_by_feature.find(matches[0].trainIdx);
    if (existing == best_by_feature.end() ||
      matches[0].distance < existing->second.distance)
    {
      best_by_feature[matches[0].trainIdx] = matches[0];
    }
  }
  if (best_by_feature.size() < static_cast<size_t>(kMinInliers)) {
    return {pose_prior, false};
  }

  std::vector<Eigen::Vector3d> points_3d;
  std::vector<cv::Point2f> points_2d;
  points_3d.reserve(best_by_feature.size());
  points_2d.reserve(best_by_feature.size());
  for (const auto & [feature_index, match] : best_by_feature) {
    points_3d.push_back(
      frame_reference_points_world_[static_cast<size_t>(match.queryIdx)]);
    points_2d.push_back(keypoints[static_cast<size_t>(feature_index)].pt);
  }
  const size_t total_matches = points_3d.size();

  const auto [ransac_pose, ransac_ok] =
    runPnpRansac(points_3d, points_2d, kMinInliers);
  if (!ransac_ok ||
    static_cast<double>(points_3d.size()) /
    static_cast<double>(total_matches) < kMinInlierRatio)
  {
    RCLCPP_DEBUG(
      util::pose_optimization::logger(),
      "Frame-to-frame VO rejected: matches=%zu inliers=%zu",
      total_matches, points_3d.size());
    return {pose_prior, false};
  }

  const auto [optimized_pose, ok] =
    runMotionOnlyBA(ransac_pose, points_3d, points_2d);
  if (!ok) {
    return {pose_prior, false};
  }
  RCLCPP_DEBUG(
    util::pose_optimization::logger(),
    "Frame-to-frame VO accepted: matches=%zu inliers=%zu",
    total_matches, points_3d.size());
  return {optimized_pose, true};
}

std::pair<Eigen::Isometry3d, bool> PoseOptimization::runPnpRansac(
  std::vector<Eigen::Vector3d> & points_3d,
  std::vector<cv::Point2f> & points_2d,
  int min_inliers_in) const
{
  const size_t min_inliers = static_cast<size_t>(std::max(4, min_inliers_in));
  if (points_3d.size() < min_inliers || points_3d.size() != points_2d.size()) {
    return {Eigen::Isometry3d::Identity(), false};
  }

  std::vector<cv::Point3f> object_points;
  std::vector<cv::Point2f> image_points;
  object_points.reserve(points_3d.size());
  image_points.reserve(points_2d.size());
  for (size_t i = 0; i < points_3d.size(); ++i) {
    object_points.emplace_back(
      static_cast<float>(points_3d[i].x()), static_cast<float>(points_3d[i].y()),
      static_cast<float>(points_3d[i].z()));
    image_points.push_back(points_2d[i]);
  }

  const cv::Mat camera_matrix =
    (cv::Mat_<double>(3, 3) << fx_, 0.0, cx_, 0.0, fy_, cy_, 0.0, 0.0, 1.0);
  cv::Mat rvec;
  cv::Mat tvec;
  std::vector<int> inlier_indices;
  bool ok = false;
  try {
    // 5px: tight enough that features on slowly-moving objects (passing
    // vehicles) rarely survive into the consensus set.
    ok = cv::solvePnPRansac(
      object_points, image_points, camera_matrix, cv::noArray(), rvec, tvec,
      false, 100, 5.0, 0.99, inlier_indices, cv::SOLVEPNP_EPNP);
  } catch (const cv::Exception & e) {
    RCLCPP_DEBUG(
      util::pose_optimization::logger(), "PnP-RANSAC threw: %s", e.what());
    return {Eigen::Isometry3d::Identity(), false};
  }
  // A small consensus inside many matches is usually coincidental agreement
  // among wrong associations — exactly the pose that poisons the map once it
  // becomes a keyframe — so demand a minimum consensus fraction too.
  constexpr double kMinInlierRatio = 0.35;
  const double consensus_ratio = object_points.empty() ? 0.0 :
    static_cast<double>(inlier_indices.size()) /
    static_cast<double>(object_points.size());
  if (!ok || inlier_indices.size() < min_inliers ||
    consensus_ratio < kMinInlierRatio)
  {
    RCLCPP_DEBUG(
      util::pose_optimization::logger(),
      "PnP-RANSAC rejected: inliers=%zu of %zu min=%zu ratio=%.2f",
      inlier_indices.size(), object_points.size(), min_inliers,
      consensus_ratio);
    return {Eigen::Isometry3d::Identity(), false};
  }

  std::vector<Eigen::Vector3d> inlier_points_3d;
  std::vector<cv::Point2f> inlier_points_2d;
  inlier_points_3d.reserve(inlier_indices.size());
  inlier_points_2d.reserve(inlier_indices.size());
  for (const int index : inlier_indices) {
    inlier_points_3d.push_back(points_3d[static_cast<size_t>(index)]);
    inlier_points_2d.push_back(points_2d[static_cast<size_t>(index)]);
  }
  points_3d = std::move(inlier_points_3d);
  points_2d = std::move(inlier_points_2d);

  cv::Mat rotation_cv;
  cv::Rodrigues(rvec, rotation_cv);
  Eigen::Isometry3d world_to_optical = Eigen::Isometry3d::Identity();
  for (int row = 0; row < 3; ++row) {
    for (int col = 0; col < 3; ++col) {
      world_to_optical.linear()(row, col) = rotation_cv.at<double>(row, col);
    }
  }
  world_to_optical.translation() = Eigen::Vector3d(
    tvec.at<double>(0), tvec.at<double>(1), tvec.at<double>(2));
  if (!finiteIsometry(world_to_optical)) {
    return {Eigen::Isometry3d::Identity(), false};
  }
  const Eigen::Isometry3d pose_world_to_cam_body =
    util::pose_optimization::worldToCameraBodyPoseFromOpticalPoseInWorld(
    util::pose_optimization::eigenIsometryToPose3(world_to_optical.inverse()));
  RCLCPP_DEBUG(
    util::pose_optimization::logger(),
    "PnP-RANSAC accepted: inliers=%zu of %zu", inlier_indices.size(),
    object_points.size());
  return {pose_world_to_cam_body, finiteIsometry(pose_world_to_cam_body)};
}

bool PoseOptimization::runLocalBundleAdjustment(
  visual_slam::map::IMapStore & map_db,
  const std::unordered_set<size_t> & preferred_keyframe_ids) const
{
  return refiner_factory_.create(fx_, fy_, cx_, cy_)
         ->runLocalBundleAdjustment(map_db, preferred_keyframe_ids);
}

std::string PoseOptimization::lastTrackStage() const
{
  return last_track_stage_;
}

int PoseOptimization::lastCorrespondenceCount() const
{
  return last_correspondence_count_;
}

bool PoseOptimization::matchStereoPointsToSubmap3d(
  const std::vector<visual_slam::map::StereoFeaturePoint> & stereo_points,
  const Eigen::Isometry3d & pose_prior,
  const std::vector<visual_slam::map::MapPoint> & local_map_points,
  std::vector<Eigen::Vector3d> & current_points_camera,
  std::vector<Eigen::Vector3d> & map_points_world,
  std::vector<cv::Point2f> & left_pixels) const
{
  current_points_camera.clear();
  map_points_world.clear();
  left_pixels.clear();
  if (stereo_points.empty() || !finiteIsometry(pose_prior)) {
    return false;
  }
  if (local_map_points.empty()) {
    return false;
  }

  const Eigen::Isometry3d pose_camera_to_world = pose_prior.inverse();
  const double spatial_gate_sq =
    coarse_tracking_params_.spatial_gate_m * coarse_tracking_params_.spatial_gate_m;
  std::vector<util::pose_optimization::Point3dCandidate> candidates;
  size_t spatial_candidate_count = 0;
  candidates.reserve(stereo_points.size());

  for (size_t stereo_index = 0; stereo_index < stereo_points.size(); ++stereo_index) {
    const auto & stereo_point = stereo_points[stereo_index];
    if (!stereo_point.position_camera.allFinite()) {
      continue;
    }

    const Eigen::Vector3d predicted_world =
      pose_camera_to_world * stereo_point.position_camera;
    util::pose_optimization::Point3dCandidate best_candidate;
    best_candidate.descriptor_distance = std::numeric_limits<int>::max();
    best_candidate.second_descriptor_distance = std::numeric_limits<int>::max();
    best_candidate.score = std::numeric_limits<double>::max();

    for (size_t map_index = 0; map_index < local_map_points.size(); ++map_index) {
      const auto & map_point = local_map_points[map_index];
      if (!map_point.position.allFinite()) {
        continue;
      }
      const double distance_sq = (predicted_world - map_point.position).squaredNorm();
      if (distance_sq > spatial_gate_sq) {
        continue;
      }
      ++spatial_candidate_count;

      const int descriptor_distance =
        descriptorHammingDistance(stereo_point.descriptor, map_point.descriptor);
      if (descriptor_distance > coarse_tracking_params_.max_descriptor_distance) {
        continue;
      }

      const double spatial_distance = std::sqrt(distance_sq);
      const double score =
        static_cast<double>(descriptor_distance) +
        20.0 * spatial_distance / coarse_tracking_params_.spatial_gate_m;
      if (score < best_candidate.score) {
        if (best_candidate.map_point_index < local_map_points.size()) {
          best_candidate.second_descriptor_distance =
            std::min(
            best_candidate.second_descriptor_distance,
            best_candidate.descriptor_distance);
        }
        best_candidate.map_point_index = map_index;
        best_candidate.stereo_point_index = stereo_index;
        best_candidate.descriptor_distance = descriptor_distance;
        best_candidate.spatial_distance_m = spatial_distance;
        best_candidate.score = score;
      } else {
        best_candidate.second_descriptor_distance =
          std::min(best_candidate.second_descriptor_distance, descriptor_distance);
      }
    }

    if (best_candidate.descriptor_distance == std::numeric_limits<int>::max()) {
      continue;
    }
    if (best_candidate.second_descriptor_distance != std::numeric_limits<int>::max() &&
      static_cast<double>(best_candidate.descriptor_distance) >
      coarse_tracking_params_.descriptor_ratio *
      static_cast<double>(best_candidate.second_descriptor_distance))
    {
      continue;
    }
    candidates.push_back(best_candidate);
  }

  std::sort(
    candidates.begin(), candidates.end(), [](const auto & lhs, const auto & rhs) {
      if (lhs.score != rhs.score) {
        return lhs.score < rhs.score;
      }
      if (lhs.descriptor_distance != rhs.descriptor_distance) {
        return lhs.descriptor_distance < rhs.descriptor_distance;
      }
      return lhs.spatial_distance_m < rhs.spatial_distance_m;
    });

  std::vector<uint8_t> used_map_points(local_map_points.size(), 0);
  current_points_camera.reserve(candidates.size());
  map_points_world.reserve(candidates.size());
  left_pixels.reserve(candidates.size());
  for (const auto & candidate : candidates) {
    if (candidate.map_point_index >= local_map_points.size() ||
      candidate.stereo_point_index >= stereo_points.size() ||
      used_map_points[candidate.map_point_index])
    {
      continue;
    }

    const auto & stereo_point = stereo_points[candidate.stereo_point_index];
    const auto & map_point = local_map_points[candidate.map_point_index];
    current_points_camera.push_back(stereo_point.position_camera);
    map_points_world.push_back(map_point.position);
    left_pixels.push_back(stereo_point.left_pixel);
    used_map_points[candidate.map_point_index] = 1;
  }

  RCLCPP_DEBUG(
    util::pose_optimization::logger(),
    "3D submap matching: stereo_points=%zu map_points=%zu spatial_candidates=%zu descriptor_candidates=%zu correspondences=%zu min_required=%d spatial_gate=%.2f descriptor_gate=%d ratio=%.2f",
    stereo_points.size(), local_map_points.size(), spatial_candidate_count,
    candidates.size(), current_points_camera.size(),
    coarse_tracking_params_.minimum_correspondences,
    coarse_tracking_params_.spatial_gate_m,
    coarse_tracking_params_.max_descriptor_distance,
    coarse_tracking_params_.descriptor_ratio);

  return current_points_camera.size() >=
         static_cast<size_t>(coarse_tracking_params_.minimum_correspondences);
}

std::pair<Eigen::Isometry3d, bool> PoseOptimization::runPointToPointCoarseOptimization(
  const Eigen::Isometry3d & pose_prior,
  const std::vector<Eigen::Vector3d> & current_points_camera,
  const std::vector<Eigen::Vector3d> & map_points_world) const
{
  if (current_points_camera.size() != map_points_world.size() ||
    current_points_camera.size() <
    static_cast<size_t>(coarse_tracking_params_.minimum_correspondences) ||
    !finiteIsometry(pose_prior))
  {
    return {pose_prior, false};
  }

  // Per-correspondence sigma multiplier from its depth: (1 + (z/ref)^2),
  // mirroring the z^2 growth of stereo depth error. Depth is the forward
  // (body x) component of the current camera-frame point. <=0 ref disables.
  const double depth_ref = coarse_tracking_params_.depth_uncertainty_ref_m;
  const bool depth_weighted = depth_ref > 1e-6;
  const auto depth_sigma_scale = [&](const Eigen::Vector3d & point_camera) {
      if (!depth_weighted) {
        return 1.0;
      }
      const double depth = std::max(0.1, point_camera.x());
      const double ratio = depth / depth_ref;
      return 1.0 + ratio * ratio;
    };

  const auto optimize = [&](const std::vector<size_t> & indices,
      const Eigen::Isometry3d & initial_pose_world_to_camera,
      double & initial_error, double & final_error) -> std::pair<Eigen::Isometry3d, bool> {
      const gtsam::Key pose_key = gtsam::Symbol('c', 0);
      gtsam::NonlinearFactorGraph graph;
      const auto huber =
        gtsam::noiseModel::mEstimator::Huber::Create(coarse_tracking_params_.huber_k);

      for (const size_t index : indices) {
        const double sigma = coarse_tracking_params_.noise_sigma_m *
          depth_sigma_scale(current_points_camera[index]);
        const auto robust_noise = gtsam::noiseModel::Robust::Create(
          huber, gtsam::noiseModel::Isotropic::Sigma(3, sigma));
        graph.add(
          gtsam::make_shared<util::pose_optimization::PointToPointFactor>(
            pose_key, current_points_camera[index], map_points_world[index],
            robust_noise));
      }

      gtsam::Values initial_values;
      initial_values.insert(
        pose_key,
        util::pose_optimization::eigenIsometryToPose3(
          initial_pose_world_to_camera.inverse()));

      gtsam::LevenbergMarquardtParams params;
      params.setVerbosityLM("SILENT");
      params.setMaxIterations(coarse_tracking_params_.max_iterations);
      params.setlambdaInitial(1e-3);

      try {
        initial_error = graph.error(initial_values);
        gtsam::LevenbergMarquardtOptimizer optimizer(graph, initial_values, params);
        const gtsam::Values result = optimizer.optimize();
        final_error = graph.error(result);
        const gtsam::Pose3 pose_camera_to_world = result.at<gtsam::Pose3>(pose_key);
        const Eigen::Isometry3d optimized_pose_world_to_camera =
          util::pose_optimization::pose3ToEigenIsometry(pose_camera_to_world).inverse();
        return {optimized_pose_world_to_camera, finiteIsometry(optimized_pose_world_to_camera)};
      } catch (const std::exception & e) {
        RCLCPP_DEBUG(
          util::pose_optimization::logger(),
          "3D coarse optimizer failed: %s correspondences=%zu",
          e.what(), indices.size());
        return {initial_pose_world_to_camera, false};
      }
    };

  std::vector<size_t> all_indices(current_points_camera.size());
  std::iota(all_indices.begin(), all_indices.end(), 0);

  double initial_error = 0.0;
  double first_error = 0.0;
  const auto [first_pose, first_ok] = optimize(
    all_indices, pose_prior, initial_error, first_error);
  if (!first_ok) {
    return {pose_prior, false};
  }

  std::vector<double> residuals;
  residuals.reserve(all_indices.size());
  std::vector<size_t> inlier_indices;
  inlier_indices.reserve(all_indices.size());
  const Eigen::Isometry3d first_pose_camera_to_world = first_pose.inverse();
  for (size_t i = 0; i < current_points_camera.size(); ++i) {
    const double residual =
      (first_pose_camera_to_world * current_points_camera[i] -
      map_points_world[i]).norm();
    residuals.push_back(residual);
    // Depth-scaled inlier gate: a far point is allowed a proportionally
    // larger metric residual (same Mahalanobis distance), so it stays an
    // inlier instead of being culled for its inherent depth uncertainty.
    const double inlier_gate = coarse_tracking_params_.inlier_residual_m *
      depth_sigma_scale(current_points_camera[i]);
    if (residual <= inlier_gate) {
      inlier_indices.push_back(i);
    }
  }

  if (inlier_indices.size() < static_cast<size_t>(coarse_tracking_params_.minimum_inliers)) {
    RCLCPP_DEBUG(
      util::pose_optimization::logger(),
      "3D coarse rejected: inliers=%zu min_inliers=%d correspondences=%zu",
      inlier_indices.size(), coarse_tracking_params_.minimum_inliers,
      current_points_camera.size());
    return {pose_prior, false};
  }
  const double inlier_ratio =
    static_cast<double>(inlier_indices.size()) /
    static_cast<double>(current_points_camera.size());
  if (inlier_ratio < coarse_tracking_params_.minimum_inlier_ratio) {
    RCLCPP_DEBUG(
      util::pose_optimization::logger(),
      "3D coarse rejected: inlier_ratio=%.3f min=%.3f",
      inlier_ratio, coarse_tracking_params_.minimum_inlier_ratio);
    return {pose_prior, false};
  }

  double second_initial_error = 0.0;
  double final_error = 0.0;
  const auto [final_pose, second_ok] = optimize(
    inlier_indices, first_pose, second_initial_error, final_error);
  if (!second_ok) {
    return {pose_prior, false};
  }

  std::vector<double> final_residuals;
  final_residuals.reserve(inlier_indices.size());
  const Eigen::Isometry3d final_pose_camera_to_world = final_pose.inverse();
  double mean_residual = 0.0;
  double mean_depth_scaled_residual = 0.0;
  for (const size_t index : inlier_indices) {
    const double residual =
      (final_pose_camera_to_world * current_points_camera[index] -
      map_points_world[index]).norm();
    final_residuals.push_back(residual);
    mean_residual += residual;
    // Depth-normalized residual for the acceptance gate: far points, whose
    // metric residual is larger by construction, must not fail an otherwise
    // good frame. Equals mean_residual when depth weighting is off.
    mean_depth_scaled_residual +=
      residual / depth_sigma_scale(current_points_camera[index]);
  }
  const double inlier_count = static_cast<double>(std::max<size_t>(1, final_residuals.size()));
  mean_residual /= inlier_count;
  mean_depth_scaled_residual /= inlier_count;
  std::nth_element(
    final_residuals.begin(),
    final_residuals.begin() + static_cast<long>(final_residuals.size() / 2),
    final_residuals.end());
  const double median_residual = final_residuals[final_residuals.size() / 2];

  if (mean_depth_scaled_residual > coarse_tracking_params_.maximum_mean_residual_m) {
    RCLCPP_DEBUG(
      util::pose_optimization::logger(),
      "3D coarse rejected: mean_depth_scaled_residual=%.3f (raw=%.3f) max=%.3f",
      mean_depth_scaled_residual, mean_residual,
      coarse_tracking_params_.maximum_mean_residual_m);
    return {pose_prior, false};
  }

  const Eigen::Isometry3d delta = final_pose * pose_prior.inverse();
  const double translation_increment = delta.translation().norm();
  const double rotation_increment_deg = rotationAngleDeg(delta.linear());
  if (translation_increment > coarse_tracking_params_.maximum_translation_increment_m ||
    rotation_increment_deg > coarse_tracking_params_.maximum_rotation_increment_deg)
  {
    RCLCPP_DEBUG(
      util::pose_optimization::logger(),
      "3D coarse rejected: trans_inc=%.3f max=%.3f rot_inc=%.2f max=%.2f",
      translation_increment,
      coarse_tracking_params_.maximum_translation_increment_m,
      rotation_increment_deg,
      coarse_tracking_params_.maximum_rotation_increment_deg);
    return {pose_prior, false};
  }

  RCLCPP_DEBUG(
    util::pose_optimization::logger(),
    "3D coarse accepted: corr=%zu inliers=%zu outliers=%zu initial_error=%.3f first_error=%.3f final_error=%.3f mean=%.3f median=%.3f trans_inc=%.3f rot_inc=%.2fdeg",
    current_points_camera.size(), inlier_indices.size(),
    current_points_camera.size() - inlier_indices.size(), initial_error,
    first_error, final_error, mean_residual, median_residual,
    translation_increment, rotation_increment_deg);

  return {final_pose, true};
}

bool PoseOptimization::trackByProjection(
  const std::vector<cv::KeyPoint> & keypoints, const cv::Mat & descriptors,
  const Eigen::Isometry3d & pose_prior,
  const std::vector<visual_slam::map::MapPoint> & local_map_points,
  std::vector<Eigen::Vector3d> & points_3d, std::vector<cv::Point2f> & points_2d,
  double projection_gate_scale) const
{
  points_3d.clear();
  points_2d.clear();
  if (keypoints.empty() || descriptors.empty()) {
    return false;
  }

  const auto & map_points = local_map_points;
  if (map_points.empty()) {
    return false;
  }

  std::vector<util::pose_optimization::ProjectionCandidate> candidates;
  candidates.reserve(map_points.size());
  const double projection_gate_px =
    util::pose_optimization::kProjectionGatePx *
    std::max(1.0, projection_gate_scale);
  const double projection_gate_sq = projection_gate_px * projection_gate_px;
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
    std::max(6, stereo_vo_min_correspondences_), projection_gate_px,
    util::pose_optimization::kMaxDescriptorDistance, util::pose_optimization::kDescriptorRatio);
  return points_3d.size() >= static_cast<size_t>(std::max(6, stereo_vo_min_correspondences_));
}

std::pair<Eigen::Isometry3d, bool> PoseOptimization::runMotionOnlyBA(
  const Eigen::Isometry3d & predicted_pose, const std::vector<Eigen::Vector3d> & points_3d,
  const std::vector<cv::Point2f> & points_2d,
  bool allow_large_increment) const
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
      gtsam::make_shared<util::pose_optimization::FixedLandmarkProjectionFactor>(
        pose_key, points_3d[i], points_2d[i], fx_, fy_, cx_, cy_, robust_noise));
  }

  // IMU rotation constraint: pin the rotation to the IMU-predicted value with
  // a small rotation sigma but a huge translation sigma, so position is still
  // free to follow the reprojection factors. Without this the optimizer
  // under-rotates on sharp turns when the (small, near-only) map geometry
  // barely observes rotation. The prior pose's translation is irrelevant here.
  if (rotation_prior_world_to_cam_.has_value() && rotation_prior_sigma_rad_ > 0.0) {
    const gtsam::Pose3 prior_optical =
      util::pose_optimization::opticalCameraPoseInWorld(
      rotation_prior_world_to_cam_.value());
    constexpr double kTranslationFreeSigma = 1.0e4;
    const gtsam::Vector6 prior_sigmas(
      (gtsam::Vector6() << rotation_prior_sigma_rad_, rotation_prior_sigma_rad_,
      rotation_prior_sigma_rad_, kTranslationFreeSigma, kTranslationFreeSigma,
      kTranslationFreeSigma).finished());
    graph.add(
      gtsam::PriorFactor<gtsam::Pose3>(
        pose_key, prior_optical,
        gtsam::noiseModel::Diagonal::Sigmas(prior_sigmas)));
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
    if (!finiteIsometry(pose_world_to_cam_body)) {
      return {predicted_pose, false};
    }

    // Result gates. The optimizer happily converges to an arbitrary pose
    // when the (few) correspondences contain wrong associations; without
    // these gates a single bad frame teleports tracking and every keyframe
    // after it poisons the map.
    const Eigen::Isometry3d increment =
      pose_world_to_cam_body * predicted_pose.inverse();
    const double translation_increment = increment.translation().norm();
    const double rotation_increment_deg = rotationAngleDeg(increment.linear());
    if (!allow_large_increment &&
      (translation_increment >
      coarse_tracking_params_.maximum_translation_increment_m ||
      rotation_increment_deg >
      coarse_tracking_params_.maximum_rotation_increment_deg))
    {
      RCLCPP_DEBUG(
        util::pose_optimization::logger(),
        "GTSAM motion-only BA rejected (increment): trans=%.2fm rot=%.1fdeg",
        translation_increment, rotation_increment_deg);
      return {predicted_pose, false};
    }

    constexpr double kInlierRadiusPx = 10.0;
    size_t inliers = 0;
    for (size_t i = 0; i < points_3d.size(); ++i) {
      const cv::Point2d projected =
        projectPoint(points_3d[i], pose_world_to_cam_body);
      const double dx = projected.x - static_cast<double>(points_2d[i].x);
      const double dy = projected.y - static_cast<double>(points_2d[i].y);
      if (std::isfinite(dx) && std::isfinite(dy) &&
        dx * dx + dy * dy <= kInlierRadiusPx * kInlierRadiusPx)
      {
        ++inliers;
      }
    }
    const double inlier_ratio =
      static_cast<double>(inliers) / static_cast<double>(points_3d.size());
    if (inliers < 6 || inlier_ratio < 0.5) {
      RCLCPP_DEBUG(
        util::pose_optimization::logger(),
        "GTSAM motion-only BA rejected (inliers): inliers=%zu of %zu",
        inliers, points_3d.size());
      return {predicted_pose, false};
    }

    RCLCPP_DEBUG(
      util::pose_optimization::logger(),
      "GTSAM motion-only BA accepted: correspondences=%zu inliers=%zu "
      "initial_error=%.3f final_error=%.3f",
      points_3d.size(), inliers, graph.error(initial_values), graph.error(result));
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
