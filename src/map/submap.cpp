#include "visual_slam/map/submap.hpp"

#include <algorithm>
#include <cmath>
#include <exception>
#include <memory>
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

bool Submap::runFullBundleAdjustment(GlobalMap & map_db) const
{
  auto submap_keyframes =
    map_db.recentKeyframes(static_cast<size_t>(params_.window_size));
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
  const auto keyframes =
    map_db.recentKeyframes(static_cast<size_t>(params_.window_size));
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
  const auto keyframes =
    map_db.recentKeyframes(static_cast<size_t>(params_.window_size));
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
