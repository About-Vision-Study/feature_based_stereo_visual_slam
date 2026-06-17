#include "visual_slam/map/submap.hpp"

#include <algorithm>
#include <cmath>
#include <exception>
#include <limits>
#include <memory>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#include <gtsam/geometry/Cal3_S2.h>
#include <gtsam/geometry/Pose3.h>
#include <gtsam/inference/Symbol.h>
#include <gtsam/nonlinear/LevenbergMarquardtOptimizer.h>
#include <gtsam/nonlinear/NonlinearFactorGraph.h>
#include <gtsam/nonlinear/Values.h>
#include <gtsam/slam/PriorFactor.h>
#include <gtsam/slam/ProjectionFactor.h>

#include "visual_slam/map/global_map.hpp"
#include "visual_slam/util.hpp"

namespace visual_slam::map
{

namespace
{

Eigen::Vector3d mapToOptical(const Eigen::Vector3d & point_map_frame)
{
  return Eigen::Vector3d(
    -point_map_frame.y(), -point_map_frame.z(),
    point_map_frame.x());
}

bool projectMapPointToPixel(
  const MapPoint & point, const Eigen::Isometry3d & pose_world_to_camera,
  const cv::Mat & projection, const cv::Size & image_size, cv::Point2f & pixel)
{
  if (
    projection.empty() || projection.rows != 3 || projection.cols != 4 ||
    projection.type() != CV_64F || image_size.empty())
  {
    return false;
  }

  const Eigen::Vector3d point_camera_body =
    pose_world_to_camera * point.position;
  const Eigen::Vector3d point_camera_optical = mapToOptical(point_camera_body);
  if (!point_camera_optical.allFinite() || point_camera_optical.z() <= 1e-6) {
    return false;
  }

  const double fx = projection.at<double>(0, 0);
  const double fy = projection.at<double>(1, 1);
  const double cx = projection.at<double>(0, 2);
  const double cy = projection.at<double>(1, 2);
  const double u = fx * point_camera_optical.x() / point_camera_optical.z() + cx;
  const double v = fy * point_camera_optical.y() / point_camera_optical.z() + cy;
  if (
    !std::isfinite(u) || !std::isfinite(v) || u < 0.0 || v < 0.0 ||
    u >= image_size.width || v >= image_size.height)
  {
    return false;
  }

  pixel = cv::Point2f(static_cast<float>(u), static_cast<float>(v));
  return true;
}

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

bool isSameMapPoint(
  const MapPoint & lhs, const MapPoint & rhs,
  double max_distance_m, int max_descriptor_distance)
{
  if ((lhs.position - rhs.position).squaredNorm() >
    max_distance_m * max_distance_m)
  {
    return false;
  }
  return descriptorHammingDistance(lhs.descriptor, rhs.descriptor) <=
         max_descriptor_distance;
}

bool hasObservationInKeyframes(
  const MapPoint & point, const std::unordered_set<size_t> & keyframe_ids)
{
  return std::any_of(
    point.observations.begin(), point.observations.end(),
    [&](const Observation & observation) {
      return keyframe_ids.find(observation.keyframe_id) != keyframe_ids.end();
    });
}

void mergeObservations(MapPoint & target, const MapPoint & source)
{
  for (const auto & observation : source.observations) {
    const bool already_present =
      std::any_of(
      target.observations.begin(), target.observations.end(),
      [&](const Observation & existing) {
        return existing.keyframe_id == observation.keyframe_id;
      });
    if (!already_present) {
      target.observations.push_back(observation);
    }
  }
  target.observation_count = static_cast<int>(target.observations.size());
}

std::vector<MapPoint> cullAndFuseMapPoints(
  const std::vector<MapPoint> & all_points,
  const std::unordered_set<size_t> & active_keyframe_ids,
  size_t current_keyframe_id, int min_observations,
  size_t grace_keyframes, double max_distance_m,
  int max_descriptor_distance, size_t & culled_count,
  size_t & fused_count)
{
  culled_count = 0;
  fused_count = 0;
  std::vector<MapPoint> maintained;
  maintained.reserve(all_points.size());

  for (auto point : all_points) {
    point.observation_count = static_cast<int>(point.observations.size());
    const bool old_enough =
      current_keyframe_id >= point.source_keyframe_id + grace_keyframes;
    if (!point.position.allFinite() || point.observations.empty() ||
      (old_enough && point.observation_count < min_observations))
    {
      ++culled_count;
      continue;
    }

    bool fused = false;
    if (hasObservationInKeyframes(point, active_keyframe_ids)) {
      for (auto & existing : maintained) {
        if (!hasObservationInKeyframes(existing, active_keyframe_ids) ||
          !isSameMapPoint(
            existing, point, max_distance_m,
            max_descriptor_distance))
        {
          continue;
        }
        const double existing_weight =
          static_cast<double>(std::max(1, existing.observation_count));
        const double point_weight =
          static_cast<double>(std::max(1, point.observation_count));
        existing.position = (existing_weight * existing.position +
          point_weight * point.position) /
          (existing_weight + point_weight);
        mergeObservations(existing, point);
        fused = true;
        ++fused_count;
        break;
      }
    }
    if (!fused) {
      maintained.push_back(std::move(point));
    }
  }
  return maintained;
}

}  // namespace

Submap::Submap(const Params & params, double fx, double fy, double cx, double cy)
: params_(params), fx_(fx), fy_(fy), cx_(cx), cy_(cy)
{
  params_.window_size = std::max(1, params_.window_size);
  params_.min_observations = std::max(2, params_.min_observations);
  params_.min_landmarks = std::max(1, params_.min_landmarks);
  params_.min_active_poses = std::max(2, params_.min_active_poses);
  params_.max_descriptor_distance =
    std::max(0, params_.max_descriptor_distance);
  params_.descriptor_ratio = std::clamp(params_.descriptor_ratio, 0.0, 1.0);
  params_.reprojection_gate_px = std::max(0.1, params_.reprojection_gate_px);
  params_.reprojection_sigma_px = std::max(1e-6, params_.reprojection_sigma_px);
  params_.huber_k = std::max(1e-6, params_.huber_k);
  params_.max_iterations = std::max(1, params_.max_iterations);
  params_.lambda_initial = std::max(1e-9, params_.lambda_initial);
  params_.anchor_sigma = std::max(1e-12, params_.anchor_sigma);
}

Submap::ExistingMapPointMatches Submap::matchExistingMapPoints(
  const GlobalMap & map_db,
  const std::vector<cv::KeyPoint> & keypoints, const cv::Mat & descriptors,
  const Eigen::Isometry3d & pose_world_to_camera, const cv::Mat & projection,
  const cv::Size & image_size, size_t keyframe_id) const
{
  ExistingMapPointMatches result;
  result.unmatched_features.assign(keypoints.size(), 1);

  const auto map_points = activeMapPoints(map_db);
  if (
    map_points.empty() || keypoints.empty() || descriptors.empty() ||
    descriptors.type() != CV_8U)
  {
    return result;
  }

  struct Candidate
  {
    size_t map_point_index{0};
    size_t feature_index{0};
    float descriptor_distance{0.0F};
    double reprojection_distance_sq{0.0};
  };

  const cv::Mat map_descriptors =
    util::pose_optimization::mapPointDescriptorsMat(map_points);
  cv::BFMatcher matcher(cv::NORM_HAMMING);
  std::vector<std::vector<cv::DMatch>> matches;
  matcher.knnMatch(
    map_descriptors, descriptors, matches,
    util::pose_optimization::kProjectionDescriptorKnn);

  const double gate_sq = params_.reprojection_gate_px * params_.reprojection_gate_px;
  std::vector<Candidate> candidates;
  candidates.reserve(matches.size());
  for (size_t map_point_index = 0; map_point_index < matches.size();
    ++map_point_index)
  {
    Candidate best_candidate;
    best_candidate.descriptor_distance = std::numeric_limits<float>::max();
    float second_valid_descriptor_distance = std::numeric_limits<float>::max();

    for (const cv::DMatch & match : matches[map_point_index]) {
      if (match.trainIdx < 0 ||
        match.trainIdx >= static_cast<int>(keypoints.size()) ||
        match.distance > static_cast<float>(params_.max_descriptor_distance))
      {
        continue;
      }

      cv::Point2f projected;
      if (!projectMapPointToPixel(
          map_points[map_point_index], pose_world_to_camera,
          projection, image_size, projected))
      {
        continue;
      }

      const cv::Point2f & measured =
        keypoints[static_cast<size_t>(match.trainIdx)].pt;
      const double dx = static_cast<double>(projected.x - measured.x);
      const double dy = static_cast<double>(projected.y - measured.y);
      const double reprojection_distance_sq = dx * dx + dy * dy;
      if (reprojection_distance_sq > gate_sq) {
        continue;
      }

      const double score =
        static_cast<double>(match.distance) +
        0.25 * std::sqrt(reprojection_distance_sq);
      if (best_candidate.descriptor_distance == std::numeric_limits<float>::max() ||
        score < static_cast<double>(best_candidate.descriptor_distance) +
        0.25 * std::sqrt(best_candidate.reprojection_distance_sq))
      {
        if (best_candidate.descriptor_distance !=
          std::numeric_limits<float>::max())
        {
          second_valid_descriptor_distance =
            std::min(
            second_valid_descriptor_distance,
            best_candidate.descriptor_distance);
        }
        best_candidate = Candidate{
          map_point_index, static_cast<size_t>(match.trainIdx),
          match.distance, reprojection_distance_sq};
      } else {
        second_valid_descriptor_distance =
          std::min(second_valid_descriptor_distance, match.distance);
      }
    }

    if (best_candidate.descriptor_distance == std::numeric_limits<float>::max()) {
      continue;
    }
    if (second_valid_descriptor_distance != std::numeric_limits<float>::max() &&
      best_candidate.descriptor_distance >
      static_cast<float>(params_.descriptor_ratio) * second_valid_descriptor_distance)
    {
      continue;
    }
    candidates.push_back(best_candidate);
  }

  std::sort(
    candidates.begin(), candidates.end(),
    [](const Candidate & lhs, const Candidate & rhs) {
      if (lhs.descriptor_distance != rhs.descriptor_distance) {
        return lhs.descriptor_distance < rhs.descriptor_distance;
      }
      return lhs.reprojection_distance_sq < rhs.reprojection_distance_sq;
    });

  std::vector<uint8_t> used_map_points(map_points.size(), 0);
  for (const Candidate & candidate : candidates) {
    if (used_map_points[candidate.map_point_index] ||
      !result.unmatched_features[candidate.feature_index])
    {
      continue;
    }

    MapPoint point = map_points[candidate.map_point_index];
    const cv::Point2f & pixel = keypoints[candidate.feature_index].pt;
    point.observations.push_back(
      Observation{keyframe_id, candidate.feature_index, pixel});
    point.observation_count = static_cast<int>(point.observations.size());
    result.updated_points.push_back(std::move(point));
    used_map_points[candidate.map_point_index] = 1;
    result.unmatched_features[candidate.feature_index] = 0;
    ++result.matched_count;
  }
  return result;
}

Submap::KeyframeInsertResult Submap::insertKeyframe(
  GlobalMap & map_db, const Keyframe & keyframe,
  const ExistingMapPointMatches & existing_matches,
  const std::vector<MapPoint> & new_map_points,
  size_t current_keyframe_id, double fusion_distance_m,
  int fusion_descriptor_distance) const
{
  KeyframeInsertResult result;
  result.existing_observations = existing_matches.matched_count;
  result.new_points = new_map_points.size();
  if (existing_matches.updated_points.empty() && new_map_points.empty()) {
    result.total_points = map_db.allMapPoints().size();
    return result;
  }

  map_db.addKeyframe(keyframe);
  map_db.replaceMapPoints(existing_matches.updated_points);
  map_db.addMapPoints(new_map_points);

  const auto active_keyframes = localKeyframes(map_db);
  std::unordered_set<size_t> active_keyframe_ids;
  active_keyframe_ids.reserve(active_keyframes.size());
  for (const auto & active_keyframe : active_keyframes) {
    active_keyframe_ids.insert(active_keyframe.id);
  }

  const auto maintained_points = cullAndFuseMapPoints(
    map_db.allMapPoints(), active_keyframe_ids, current_keyframe_id,
    params_.min_observations, 2, fusion_distance_m,
    fusion_descriptor_distance, result.culled_points, result.fused_points);
  map_db.setMapPoints(maintained_points);
  result.total_points = maintained_points.size();
  result.accepted = true;
  return result;
}

void Submap::transformLocalMapPointsToWorld(
  std::vector<MapPoint> & points,
  const Eigen::Isometry3d & pose_world_to_camera)
{
  const Eigen::Isometry3d pose_camera_to_world = pose_world_to_camera.inverse();
  for (auto & point : points) {
    point.position = pose_camera_to_world * point.position;
  }
}

std::vector<Keyframe> Submap::localKeyframes(const GlobalMap & map_db) const
{
  const auto all_keyframes = map_db.allKeyframes();
  if (all_keyframes.empty()) {
    return {};
  }
  if (all_keyframes.size() <= 1) {
    return all_keyframes;
  }

  const Keyframe & anchor = all_keyframes.back();
  const auto all_map_points = map_db.allMapPoints();
  std::unordered_map<size_t, size_t> covisible_counts;
  for (const auto & point : all_map_points) {
    bool observed_by_anchor = false;
    for (const auto & observation : point.observations) {
      if (observation.keyframe_id == anchor.id) {
        observed_by_anchor = true;
        break;
      }
    }
    if (!observed_by_anchor) {
      continue;
    }

    std::unordered_set<size_t> counted_keyframes;
    for (const auto & observation : point.observations) {
      if (observation.keyframe_id == anchor.id) {
        continue;
      }
      if (counted_keyframes.insert(observation.keyframe_id).second) {
        ++covisible_counts[observation.keyframe_id];
      }
    }
  }

  std::unordered_map<size_t, Keyframe> keyframes_by_id;
  keyframes_by_id.reserve(all_keyframes.size());
  std::unordered_map<size_t, size_t> keyframe_order;
  keyframe_order.reserve(all_keyframes.size());
  for (size_t i = 0; i < all_keyframes.size(); ++i) {
    keyframes_by_id.emplace(all_keyframes[i].id, all_keyframes[i]);
    keyframe_order.emplace(all_keyframes[i].id, i);
  }

  std::vector<std::pair<size_t, size_t>> covisible;
  covisible.reserve(covisible_counts.size());
  for (const auto & [keyframe_id, shared_points] : covisible_counts) {
    if (keyframes_by_id.find(keyframe_id) != keyframes_by_id.end()) {
      covisible.emplace_back(keyframe_id, shared_points);
    }
  }
  std::sort(
    covisible.begin(), covisible.end(),
    [&](const auto & lhs, const auto & rhs) {
      if (lhs.second != rhs.second) {
        return lhs.second > rhs.second;
      }
      return keyframe_order[lhs.first] > keyframe_order[rhs.first];
    });

  std::vector<Keyframe> local_keyframes;
  local_keyframes.reserve(static_cast<size_t>(params_.window_size));
  std::unordered_set<size_t> selected_ids;
  local_keyframes.push_back(anchor);
  selected_ids.insert(anchor.id);

  for (const auto & [keyframe_id, shared_points] : covisible) {
    (void)shared_points;
    if (local_keyframes.size() >= static_cast<size_t>(params_.window_size)) {
      break;
    }
    if (selected_ids.insert(keyframe_id).second) {
      local_keyframes.push_back(keyframes_by_id[keyframe_id]);
    }
  }

  // Fallback keeps BA alive when the newest keyframe has too few shared observations.
  for (auto it = all_keyframes.rbegin();
    it != all_keyframes.rend() &&
    local_keyframes.size() < static_cast<size_t>(params_.window_size);
    ++it)
  {
    if (selected_ids.insert(it->id).second) {
      local_keyframes.push_back(*it);
    }
  }

  return local_keyframes;
}

bool Submap::runFullBundleAdjustment(GlobalMap & map_db) const
{
  auto submap_keyframes = localKeyframes(map_db);
  if (submap_keyframes.size() < 2 || fx_ <= 0.0 || fy_ <= 0.0 ||
    !std::isfinite(fx_) || !std::isfinite(fy_))
  {
    return false;
  }

  std::unordered_set<size_t> keyframe_ids;
  keyframe_ids.reserve(submap_keyframes.size());
  for (const auto & keyframe : submap_keyframes) {
    keyframe_ids.insert(keyframe.id);
  }

  const auto all_map_points = map_db.allMapPoints();
  std::vector<MapPoint> submap_points;
  submap_points.reserve(all_map_points.size());
  for (const auto & point : all_map_points) {
    const bool observed_in_submap =
      std::any_of(
      point.observations.begin(), point.observations.end(),
      [&](const Observation & observation) {
        return keyframe_ids.find(observation.keyframe_id) !=
        keyframe_ids.end();
      });
    if (observed_in_submap) {
      submap_points.push_back(point);
    }
  }
  if (submap_points.empty()) {
    return false;
  }

  const std::vector<util::submap::BundleAdjustmentObservation> observations =
    util::submap::buildObservations(submap_keyframes, submap_points);
  std::vector<int> observation_counts(submap_points.size(), 0);
  for (const auto & observation : observations) {
    ++observation_counts[observation.map_point_index];
  }

  std::vector<int> pose_factor_counts(submap_keyframes.size(), 0);
  size_t optimizable_point_count = 0;
  for (const int count : observation_counts) {
    if (count >= params_.min_observations) {
      ++optimizable_point_count;
    }
  }
  for (const auto & observation : observations) {
    if (observation_counts[observation.map_point_index] >=
      params_.min_observations)
    {
      ++pose_factor_counts[observation.keyframe_index];
    }
  }
  const size_t active_pose_count = static_cast<size_t>(
    std::count_if(
      pose_factor_counts.begin(), pose_factor_counts.end(),
      [](int count) {return count > 0;}));
  if (optimizable_point_count < static_cast<size_t>(params_.min_landmarks) ||
    active_pose_count < static_cast<size_t>(params_.min_active_poses))
  {
    RCLCPP_DEBUG(
      util::submap::logger(),
      "Local BA skipped: keyframes=%zu active_poses=%zu "
      "observations=%zu multi_view_points=%zu",
      submap_keyframes.size(), active_pose_count,
      observations.size(), optimizable_point_count);
    return false;
  }

  gtsam::NonlinearFactorGraph graph;
  gtsam::Values initial_values;
  const auto calibration =
    std::make_shared<gtsam::Cal3_S2>(fx_, fy_, 0.0, cx_, cy_);
  const auto base_noise =
    gtsam::noiseModel::Isotropic::Sigma(2, params_.reprojection_sigma_px);
  const auto robust_noise = gtsam::noiseModel::Robust::Create(
    gtsam::noiseModel::mEstimator::Huber::Create(params_.huber_k),
    base_noise);

  for (size_t i = 0; i < submap_keyframes.size(); ++i) {
    if (pose_factor_counts[i] == 0) {
      continue;
    }
    const gtsam::Key pose_key = gtsam::Symbol('x', submap_keyframes[i].id);
    initial_values.insert(
      pose_key,
      util::pose_optimization::opticalCameraPoseInWorld(
        submap_keyframes[i].pose.inverse()));
  }

  const auto anchor_it =
    std::find_if(
    pose_factor_counts.begin(), pose_factor_counts.end(),
    [](int count) {return count > 0;});
  const size_t anchor_index =
    static_cast<size_t>(std::distance(pose_factor_counts.begin(), anchor_it));
  const gtsam::Key anchor_key =
    gtsam::Symbol('x', submap_keyframes[anchor_index].id);
  const auto anchor_noise = gtsam::noiseModel::Diagonal::Sigmas(
    gtsam::Vector6::Constant(params_.anchor_sigma));
  graph.add(
    gtsam::PriorFactor<gtsam::Pose3>(
      anchor_key, initial_values.at<gtsam::Pose3>(anchor_key), anchor_noise));

  for (size_t point_index = 0; point_index < submap_points.size();
    ++point_index)
  {
    if (observation_counts[point_index] < params_.min_observations) {
      continue;
    }
    const gtsam::Key point_key =
      gtsam::Symbol('l', submap_points[point_index].id);
    initial_values.insert(
      point_key,
      gtsam::Point3(submap_points[point_index].position));
  }

  size_t factor_count = 0;
  for (const auto & observation : observations) {
    if (observation_counts[observation.map_point_index] <
      params_.min_observations)
    {
      continue;
    }
    const gtsam::Key pose_key =
      gtsam::Symbol('x', submap_keyframes[observation.keyframe_index].id);
    const gtsam::Key point_key =
      gtsam::Symbol('l', submap_points[observation.map_point_index].id);
    graph.add(
      gtsam::GenericProjectionFactor<gtsam::Pose3, gtsam::Point3,
      gtsam::Cal3_S2>(
        gtsam::Point2(observation.pixel.x, observation.pixel.y), robust_noise,
        pose_key, point_key, calibration));
    ++factor_count;
  }

  gtsam::LevenbergMarquardtParams params;
  params.setVerbosityLM("SILENT");
  params.setMaxIterations(params_.max_iterations);
  params.setlambdaInitial(params_.lambda_initial);

  try {
    const double initial_error = graph.error(initial_values);
    gtsam::LevenbergMarquardtOptimizer optimizer(graph, initial_values, params);
    const gtsam::Values result = optimizer.optimize();
    const double final_error = graph.error(result);
    if (!std::isfinite(final_error) || final_error > initial_error) {
      RCLCPP_WARN(
        util::submap::logger(),
        "Local BA rejected: initial_error=%.3f final_error=%.3f",
        initial_error, final_error);
      return false;
    }

    for (auto & keyframe : submap_keyframes) {
      const gtsam::Key pose_key = gtsam::Symbol('x', keyframe.id);
      if (!result.exists(pose_key)) {
        continue;
      }
      const gtsam::Pose3 optical_pose = result.at<gtsam::Pose3>(pose_key);
      keyframe.pose =
        util::pose_optimization::worldToCameraBodyPoseFromOpticalPoseInWorld(
        optical_pose)
        .inverse();
    }

    std::vector<MapPoint> optimized_points;
    optimized_points.reserve(optimizable_point_count);
    for (size_t point_index = 0; point_index < submap_points.size();
      ++point_index)
    {
      if (observation_counts[point_index] < params_.min_observations) {
        continue;
      }
      MapPoint point = submap_points[point_index];
      point.position = result.at<gtsam::Point3>(gtsam::Symbol('l', point.id));
      point.observation_count = static_cast<int>(point.observations.size());
      optimized_points.push_back(point);
    }

    map_db.updateKeyframePoses(submap_keyframes);
    map_db.replaceMapPoints(optimized_points);
    RCLCPP_INFO(
      util::submap::logger(),
      "Local full BA: window=%zu active_poses=%zu landmarks=%zu "
      "factors=%zu error=%.3f->%.3f",
      submap_keyframes.size(), active_pose_count,
      optimized_points.size(), factor_count, initial_error,
      final_error);
    return true;
  } catch (const std::exception & error) {
    RCLCPP_WARN(
      util::submap::logger(), "Local full BA failed: %s",
      error.what());
    return false;
  }
}

std::vector<MapPoint> Submap::activeMapPoints(const GlobalMap & map_db) const
{
  const auto keyframes = localKeyframes(map_db);
  const auto all_points = map_db.allMapPoints();
  if (keyframes.empty()) {
    return {};
  }

  std::unordered_set<size_t> active_keyframe_ids;
  active_keyframe_ids.reserve(keyframes.size());
  for (const auto & keyframe : keyframes) {
    active_keyframe_ids.insert(keyframe.id);
  }

  std::vector<MapPoint> active_points;
  active_points.reserve(all_points.size());
  for (const auto & point : all_points) {
    const bool observed_in_active_keyframe = std::any_of(
      point.observations.begin(), point.observations.end(),
      [&](const Observation & observation) {
        return active_keyframe_ids.find(observation.keyframe_id) !=
        active_keyframe_ids.end();
      });
    if (observed_in_active_keyframe) {
      active_points.push_back(point);
    }
  }
  return active_points;
}

std::vector<MapPoint> Submap::globalMapPoints(const GlobalMap & map_db) const
{
  const auto keyframes = localKeyframes(map_db);
  const auto all_points = map_db.allMapPoints();
  if (keyframes.empty()) {
    return all_points;
  }

  std::unordered_set<size_t> active_keyframe_ids;
  active_keyframe_ids.reserve(keyframes.size());
  for (const auto & keyframe : keyframes) {
    active_keyframe_ids.insert(keyframe.id);
  }

  std::vector<MapPoint> global_points;
  global_points.reserve(all_points.size());
  for (const auto & point : all_points) {
    const bool observed_in_active_keyframe = std::any_of(
      point.observations.begin(), point.observations.end(),
      [&](const Observation & observation) {
        return active_keyframe_ids.find(observation.keyframe_id) !=
        active_keyframe_ids.end();
      });
    if (!observed_in_active_keyframe) {
      global_points.push_back(point);
    }
  }
  return global_points;
}

} // namespace visual_slam::map
