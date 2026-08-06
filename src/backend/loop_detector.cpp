#include "visual_slam/backend/loop_detector.hpp"

#include <algorithm>
#include <cmath>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#include <opencv2/calib3d.hpp>
#include <opencv2/core.hpp>
#include <opencv2/features2d.hpp>
#include <rclcpp/logging.hpp>

#include "visual_slam/core/map_store.hpp"

namespace visual_slam::map
{

namespace
{

rclcpp::Logger logger()
{
  return rclcpp::get_logger("visual_slam.loop_detector");
}

/** Columns map optical axes (x right, y down, z forward) onto body axes
 *  (x forward, y left, z up) — same convention as util::pose_optimization. */
Eigen::Isometry3d opticalPoseInBody()
{
  Eigen::Isometry3d pose = Eigen::Isometry3d::Identity();
  Eigen::Matrix3d rotation;
  rotation << 0.0, 0.0, 1.0, -1.0, 0.0, 0.0, 0.0, -1.0, 0.0;
  pose.linear() = rotation;
  return pose;
}

double rotationAngleDeg(const Eigen::Matrix3d & rotation)
{
  const double trace = std::clamp((rotation.trace() - 1.0) / 2.0, -1.0, 1.0);
  return std::acos(trace) * 180.0 / M_PI;
}

}  // namespace

LoopDetector::LoopDetector(const Params & params)
: params_(params)
{
  params_.min_keyframe_gap = std::max(1, params_.min_keyframe_gap);
  params_.max_candidates = std::max(1, params_.max_candidates);
  params_.min_matches = std::max(4, params_.min_matches);
  params_.pnp_min_inliers = std::max(4, params_.pnp_min_inliers);
}

std::optional<LoopDetector::Result> LoopDetector::detect(
  const Keyframe & current, const MapStore & map_db,
  double fx, double fy, double cx, double cy)
{
  if (!params_.enabled || fx <= 0.0 || fy <= 0.0 ||
    !std::isfinite(fx) || !std::isfinite(fy))
  {
    return std::nullopt;
  }
  if (static_cast<long>(current.id) - last_accepted_keyframe_id_ <
    static_cast<long>(params_.cooldown_keyframes))
  {
    return std::nullopt;
  }
  if (current.descriptors.empty() || current.keypoints.empty() ||
    !current.pose.matrix().allFinite())
  {
    return std::nullopt;
  }

  const Eigen::Vector3d current_position = current.pose.translation();
  struct Candidate
  {
    size_t id{0};
    double distance_m{0.0};
    Eigen::Isometry3d pose{Eigen::Isometry3d::Identity()};
  };
  std::vector<Candidate> candidates;
  for (const auto & keyframe : map_db.allKeyframes()) {
    if (keyframe.id + static_cast<size_t>(params_.min_keyframe_gap) > current.id) {
      continue;
    }
    const double distance_m =
      (keyframe.pose.translation() - current_position).norm();
    if (distance_m > params_.search_radius_m) {
      continue;
    }
    candidates.push_back({keyframe.id, distance_m, keyframe.pose});
  }
  if (candidates.empty()) {
    return std::nullopt;
  }
  std::sort(
    candidates.begin(), candidates.end(),
    [](const Candidate & a, const Candidate & b) {
      return a.distance_m < b.distance_m;
    });
  if (candidates.size() > static_cast<size_t>(params_.max_candidates)) {
    candidates.resize(static_cast<size_t>(params_.max_candidates));
  }

  // One pass over the map: landmarks observed by any candidate keyframe.
  std::unordered_set<size_t> candidate_ids;
  for (const auto & candidate : candidates) {
    candidate_ids.insert(candidate.id);
  }
  const auto all_points = map_db.allMapPoints();
  std::unordered_map<size_t, std::vector<const MapPoint *>> points_by_candidate;
  for (const auto & point : all_points) {
    if (!point.position.allFinite()) {
      continue;
    }
    for (const auto & observation : point.observations) {
      if (candidate_ids.count(observation.keyframe_id) > 0) {
        points_by_candidate[observation.keyframe_id].push_back(&point);
      }
    }
  }

  const cv::Mat camera_matrix =
    (cv::Mat_<double>(3, 3) << fx, 0.0, cx, 0.0, fy, cy, 0.0, 0.0, 1.0);
  const Eigen::Isometry3d optical_in_body = opticalPoseInBody();
  const Eigen::Isometry3d estimated_current_optical_in_world =
    current.pose * optical_in_body;
  cv::BFMatcher matcher(cv::NORM_HAMMING);

  for (const auto & candidate : candidates) {
    const auto points_it = points_by_candidate.find(candidate.id);
    if (points_it == points_by_candidate.end() ||
      points_it->second.size() < static_cast<size_t>(params_.min_matches))
    {
      continue;
    }
    const auto & candidate_points = points_it->second;

    cv::Mat point_descriptors(
      static_cast<int>(candidate_points.size()), 32, CV_8U);
    for (size_t row = 0; row < candidate_points.size(); ++row) {
      for (size_t col = 0; col < 32; ++col) {
        point_descriptors.at<uint8_t>(
          static_cast<int>(row), static_cast<int>(col)) =
          candidate_points[row]->descriptor[col];
      }
    }

    std::vector<std::vector<cv::DMatch>> knn_matches;
    matcher.knnMatch(point_descriptors, current.descriptors, knn_matches, 2);

    // Ratio + absolute gate, then keep the best landmark per current feature
    // so repeated map-point descriptors cannot vote several times.
    std::unordered_map<int, cv::DMatch> best_by_feature;
    for (const auto & matches : knn_matches) {
      if (matches.empty() ||
        matches[0].distance >
        static_cast<float>(params_.max_descriptor_distance))
      {
        continue;
      }
      if (matches.size() > 1 &&
        matches[0].distance >
        static_cast<float>(params_.descriptor_ratio) * matches[1].distance)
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
    if (best_by_feature.size() < static_cast<size_t>(params_.min_matches)) {
      RCLCPP_DEBUG(
        logger(),
        "Loop candidate rejected (matches): current=%zu candidate=%zu "
        "matches=%zu",
        current.id, candidate.id, best_by_feature.size());
      continue;
    }

    std::vector<cv::Point3f> object_points;
    std::vector<cv::Point2f> image_points;
    object_points.reserve(best_by_feature.size());
    image_points.reserve(best_by_feature.size());
    for (const auto & [feature_index, match] : best_by_feature) {
      const MapPoint * point = candidate_points[match.queryIdx];
      object_points.emplace_back(
        static_cast<float>(point->position.x()),
        static_cast<float>(point->position.y()),
        static_cast<float>(point->position.z()));
      image_points.push_back(
        current.keypoints[static_cast<size_t>(feature_index)].pt);
    }

    cv::Mat rvec;
    cv::Mat tvec;
    std::vector<int> inlier_indices;
    const bool pnp_ok = cv::solvePnPRansac(
      object_points, image_points, camera_matrix, cv::noArray(), rvec, tvec,
      false, params_.pnp_iterations, params_.pnp_reprojection_error_px, 0.99,
      inlier_indices, cv::SOLVEPNP_EPNP);
    double inlier_ratio = 0.0;
    if (!object_points.empty()) {
      inlier_ratio = static_cast<double>(inlier_indices.size()) /
        static_cast<double>(object_points.size());
    }
    if (!pnp_ok ||
      inlier_indices.size() < static_cast<size_t>(params_.pnp_min_inliers) ||
      inlier_ratio < params_.pnp_min_inlier_ratio)
    {
      RCLCPP_DEBUG(
        logger(),
        "Loop candidate rejected (PnP): current=%zu candidate=%zu "
        "matches=%zu inliers=%zu ratio=%.2f",
        current.id, candidate.id, best_by_feature.size(),
        inlier_indices.size(), inlier_ratio);
      continue;
    }

    std::vector<cv::Point3f> inlier_object_points;
    std::vector<cv::Point2f> inlier_image_points;
    inlier_object_points.reserve(inlier_indices.size());
    inlier_image_points.reserve(inlier_indices.size());
    for (const int index : inlier_indices) {
      inlier_object_points.push_back(object_points[static_cast<size_t>(index)]);
      inlier_image_points.push_back(image_points[static_cast<size_t>(index)]);
    }
    cv::solvePnPRefineLM(
      inlier_object_points, inlier_image_points, camera_matrix, cv::noArray(),
      rvec, tvec);

    cv::Mat rotation_cv;
    cv::Rodrigues(rvec, rotation_cv);
    Eigen::Matrix3d rotation_world_to_optical;
    for (int row = 0; row < 3; ++row) {
      for (int col = 0; col < 3; ++col) {
        rotation_world_to_optical(row, col) = rotation_cv.at<double>(row, col);
      }
    }
    Eigen::Isometry3d world_to_current_optical = Eigen::Isometry3d::Identity();
    world_to_current_optical.linear() = rotation_world_to_optical;
    world_to_current_optical.translation() = Eigen::Vector3d(
      tvec.at<double>(0), tvec.at<double>(1), tvec.at<double>(2));
    if (!world_to_current_optical.matrix().allFinite()) {
      continue;
    }
    const Eigen::Isometry3d pnp_current_optical_in_world =
      world_to_current_optical.inverse();

    // The gap between the PnP pose and the running estimate is the drift this
    // closure would correct; an implausibly large gap means a false match.
    const Eigen::Isometry3d correction =
      estimated_current_optical_in_world.inverse() *
      pnp_current_optical_in_world;
    const double correction_m = correction.translation().norm();
    const double correction_deg = rotationAngleDeg(correction.linear());
    if (correction_m > params_.max_correction_m ||
      correction_deg > params_.max_correction_deg)
    {
      RCLCPP_WARN(
        logger(),
        "Loop candidate rejected (correction gate): current=%zu candidate=%zu "
        "correction=%.2fm %.1fdeg inliers=%zu",
        current.id, candidate.id, correction_m, correction_deg,
        inlier_indices.size());
      continue;
    }

    const Eigen::Isometry3d matched_optical_in_world =
      candidate.pose * optical_in_body;
    Result result;
    result.matched_keyframe_id = candidate.id;
    result.current_keyframe_id = current.id;
    result.relative_pose_optical =
      matched_optical_in_world.inverse() * pnp_current_optical_in_world;
    result.inliers = static_cast<int>(inlier_indices.size());
    result.matches = static_cast<int>(best_by_feature.size());
    result.correction_m = correction_m;
    last_accepted_keyframe_id_ = static_cast<long>(current.id);
    RCLCPP_INFO(
      logger(),
      "Loop closure detected: current=%zu matched=%zu distance=%.2fm "
      "matches=%d inliers=%d correction=%.2fm %.1fdeg",
      current.id, candidate.id, candidate.distance_m, result.matches,
      result.inliers, correction_m, correction_deg);
    return result;
  }
  return std::nullopt;
}

std::optional<LoopDetector::Result> LoopDetector::detectByAppearance(
  const Keyframe & current, const MapStore & map_db,
  double fx, double fy, double cx, double cy)
{
  // Full-map matching is expensive; space the attempts out.
  constexpr long kAttemptEveryNKeyframes = 3;
  if (!params_.enabled ||
    static_cast<long>(current.id) - last_accepted_keyframe_id_ <
    static_cast<long>(params_.cooldown_keyframes) ||
    static_cast<long>(current.id) - last_appearance_attempt_keyframe_id_ <
    kAttemptEveryNKeyframes ||
    current.id < static_cast<size_t>(params_.min_keyframe_gap))
  {
    return std::nullopt;
  }
  last_appearance_attempt_keyframe_id_ = static_cast<long>(current.id);

  const auto reloc = relocalize(
    current.keypoints, current.descriptors, map_db, fx, fy, cx, cy,
    current.id - static_cast<size_t>(params_.min_keyframe_gap));
  if (!reloc.has_value()) {
    return std::nullopt;
  }

  const Eigen::Isometry3d pnp_body_in_world = reloc->pose_world_to_cam.inverse();
  const Eigen::Isometry3d correction =
    current.pose.inverse() * pnp_body_in_world;
  const double correction_m = correction.translation().norm();
  const double correction_deg = rotationAngleDeg(correction.linear());
  if (correction_m > params_.max_correction_m ||
    correction_deg > params_.max_correction_deg)
  {
    RCLCPP_WARN(
      logger(),
      "Appearance loop rejected (correction gate): current=%zu matched=%zu "
      "correction=%.2fm %.1fdeg inliers=%d",
      current.id, reloc->matched_keyframe_id, correction_m, correction_deg,
      reloc->inliers);
    return std::nullopt;
  }

  const auto matched_pose = map_db.keyframePose(reloc->matched_keyframe_id);
  if (!matched_pose.has_value()) {
    return std::nullopt;
  }
  const Eigen::Isometry3d optical_in_body = opticalPoseInBody();
  const Eigen::Isometry3d matched_optical_in_world =
    matched_pose.value() * optical_in_body;
  const Eigen::Isometry3d current_optical_in_world =
    pnp_body_in_world * optical_in_body;

  Result result;
  result.matched_keyframe_id = reloc->matched_keyframe_id;
  result.current_keyframe_id = current.id;
  result.relative_pose_optical =
    matched_optical_in_world.inverse() * current_optical_in_world;
  result.inliers = reloc->inliers;
  result.matches = reloc->matches;
  result.correction_m = correction_m;
  last_accepted_keyframe_id_ = static_cast<long>(current.id);
  RCLCPP_INFO(
    logger(),
    "Loop closure detected (appearance): current=%zu matched=%zu matches=%d "
    "inliers=%d correction=%.2fm %.1fdeg",
    current.id, reloc->matched_keyframe_id, result.matches, result.inliers,
    correction_m, correction_deg);
  return result;
}

std::optional<LoopDetector::RelocalizationResult> LoopDetector::relocalize(
  const std::vector<cv::KeyPoint> & keypoints, const cv::Mat & descriptors,
  const MapStore & map_db,
  double fx, double fy, double cx, double cy,
  std::optional<size_t> max_candidate_keyframe_id) const
{
  if (!params_.relocalization_enabled || !params_.enabled ||
    keypoints.empty() || descriptors.empty() ||
    fx <= 0.0 || fy <= 0.0 || !std::isfinite(fx) || !std::isfinite(fy))
  {
    return std::nullopt;
  }

  const auto all_points = map_db.allMapPoints();
  std::vector<const MapPoint *> points;
  points.reserve(all_points.size());
  for (const auto & point : all_points) {
    if (point.position.allFinite()) {
      points.push_back(&point);
    }
  }
  if (points.size() < static_cast<size_t>(params_.min_matches)) {
    return std::nullopt;
  }

  cv::Mat point_descriptors(static_cast<int>(points.size()), 32, CV_8U);
  for (size_t row = 0; row < points.size(); ++row) {
    for (size_t col = 0; col < 32; ++col) {
      point_descriptors.at<uint8_t>(
        static_cast<int>(row), static_cast<int>(col)) =
        points[row]->descriptor[col];
    }
  }

  cv::BFMatcher matcher(cv::NORM_HAMMING);
  std::vector<std::vector<cv::DMatch>> knn_matches;
  matcher.knnMatch(point_descriptors, descriptors, knn_matches, 2);

  std::unordered_map<int, cv::DMatch> best_by_feature;
  for (const auto & matches : knn_matches) {
    if (matches.empty() ||
      matches[0].distance > static_cast<float>(params_.max_descriptor_distance))
    {
      continue;
    }
    if (matches.size() > 1 &&
      matches[0].distance >
      static_cast<float>(params_.descriptor_ratio) * matches[1].distance)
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
  if (best_by_feature.size() < static_cast<size_t>(params_.min_matches)) {
    return std::nullopt;
  }

  // Matched landmarks vote for the keyframes that observe them; the
  // top-voted keyframes are the relocalization candidates (appearance-based
  // place recognition without a pose prior).
  std::unordered_map<size_t, int> votes;
  for (const auto & [feature_index, match] : best_by_feature) {
    for (const auto & observation : points[match.queryIdx]->observations) {
      if (max_candidate_keyframe_id.has_value() &&
        observation.keyframe_id > max_candidate_keyframe_id.value())
      {
        continue;
      }
      ++votes[observation.keyframe_id];
    }
  }
  std::vector<std::pair<size_t, int>> ranked(votes.begin(), votes.end());
  std::sort(
    ranked.begin(), ranked.end(),
    [](const auto & a, const auto & b) {return a.second > b.second;});
  if (ranked.size() > static_cast<size_t>(params_.max_candidates)) {
    ranked.resize(static_cast<size_t>(params_.max_candidates));
  }

  const cv::Mat camera_matrix =
    (cv::Mat_<double>(3, 3) << fx, 0.0, cx, 0.0, fy, cy, 0.0, 0.0, 1.0);
  const Eigen::Isometry3d optical_in_body = opticalPoseInBody();
  const size_t min_inliers = static_cast<size_t>(
    std::max(params_.pnp_min_inliers, params_.reloc_min_inliers));

  for (const auto & [candidate_id, vote_count] : ranked) {
    if (vote_count < params_.min_matches) {
      continue;
    }

    std::vector<cv::Point3f> object_points;
    std::vector<cv::Point2f> image_points;
    for (const auto & [feature_index, match] : best_by_feature) {
      const MapPoint * point = points[match.queryIdx];
      const bool observed_by_candidate = std::any_of(
        point->observations.begin(), point->observations.end(),
        [&](const Observation & observation) {
          return observation.keyframe_id == candidate_id;
        });
      if (!observed_by_candidate) {
        continue;
      }
      object_points.emplace_back(
        static_cast<float>(point->position.x()),
        static_cast<float>(point->position.y()),
        static_cast<float>(point->position.z()));
      image_points.push_back(
        keypoints[static_cast<size_t>(match.trainIdx)].pt);
    }
    if (object_points.size() < min_inliers) {
      continue;
    }

    cv::Mat rvec;
    cv::Mat tvec;
    std::vector<int> inlier_indices;
    bool pnp_ok = false;
    try {
      pnp_ok = cv::solvePnPRansac(
        object_points, image_points, camera_matrix, cv::noArray(), rvec, tvec,
        false, params_.pnp_iterations, params_.pnp_reprojection_error_px,
        0.99, inlier_indices, cv::SOLVEPNP_EPNP);
    } catch (const cv::Exception &) {
      continue;
    }
    if (!pnp_ok || inlier_indices.size() < min_inliers) {
      RCLCPP_DEBUG(
        logger(),
        "Relocalization candidate rejected: keyframe=%zu votes=%d "
        "matches=%zu inliers=%zu",
        candidate_id, vote_count, object_points.size(),
        inlier_indices.size());
      continue;
    }

    std::vector<cv::Point3f> inlier_object_points;
    std::vector<cv::Point2f> inlier_image_points;
    inlier_object_points.reserve(inlier_indices.size());
    inlier_image_points.reserve(inlier_indices.size());
    for (const int index : inlier_indices) {
      inlier_object_points.push_back(object_points[static_cast<size_t>(index)]);
      inlier_image_points.push_back(image_points[static_cast<size_t>(index)]);
    }
    cv::solvePnPRefineLM(
      inlier_object_points, inlier_image_points, camera_matrix, cv::noArray(),
      rvec, tvec);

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
    if (!world_to_optical.matrix().allFinite()) {
      continue;
    }
    const Eigen::Isometry3d body_in_world =
      world_to_optical.inverse() * optical_in_body.inverse();

    const auto candidate_pose = map_db.keyframePose(candidate_id);
    if (candidate_pose.has_value()) {
      const double distance_m =
        (body_in_world.translation() - candidate_pose->translation()).norm();
      if (distance_m > params_.reloc_max_distance_from_candidate_m) {
        RCLCPP_WARN(
          logger(),
          "Relocalization rejected (distance gate): keyframe=%zu "
          "distance=%.1fm inliers=%zu",
          candidate_id, distance_m, inlier_indices.size());
        continue;
      }
    }

    RelocalizationResult result;
    result.matched_keyframe_id = candidate_id;
    result.pose_world_to_cam = body_in_world.inverse();
    result.inliers = static_cast<int>(inlier_indices.size());
    result.matches = static_cast<int>(best_by_feature.size());
    if (!result.pose_world_to_cam.matrix().allFinite()) {
      continue;
    }
    RCLCPP_INFO(
      logger(),
      "Relocalization succeeded: matched_keyframe=%zu votes=%d matches=%d "
      "inliers=%d",
      candidate_id, vote_count, result.matches, result.inliers);
    return result;
  }
  return std::nullopt;
}

}  // namespace visual_slam::map
