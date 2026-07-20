#include "visual_slam/modules/refine/global_graph.hpp"

#include <algorithm>
#include <cmath>
#include <exception>
#include <unordered_map>

#include <gtsam/base/make_shared.h>
#include <gtsam/geometry/Cal3_S2.h>
#include <gtsam/inference/Symbol.h>
#include <gtsam/nonlinear/ISAM2Params.h>
#include <gtsam/slam/BetweenFactor.h>
#include <gtsam/slam/PriorFactor.h>
#include <gtsam/slam/ProjectionFactor.h>
#include <rclcpp/logging.hpp>

#include "visual_slam/core/interfaces/map_store.hpp"
#include "visual_slam/modules/refine/ba_factors.hpp"

namespace visual_slam::map
{

namespace
{

rclcpp::Logger logger()
{
  return rclcpp::get_logger("visual_slam.global_graph");
}

gtsam::ISAM2Params makeIsam2Params()
{
  gtsam::ISAM2Params params;
  params.relinearizeThreshold = 0.05;
  params.relinearizeSkip = 1;
  return params;
}

}  // namespace

GlobalGraph::GlobalGraph(const Params & params)
: params_(params), isam2_(makeIsam2Params())
{
  params_.odometry_translation_sigma_m =
    std::max(1e-6, params_.odometry_translation_sigma_m);
  params_.odometry_rotation_sigma_deg =
    std::max(1e-6, params_.odometry_rotation_sigma_deg);
  params_.projection_sigma_px = std::max(1e-6, params_.projection_sigma_px);
  params_.huber_k = std::max(1e-6, params_.huber_k);
  params_.prior_sigma = std::max(1e-12, params_.prior_sigma);
  params_.update_every_n_keyframes = std::max(1, params_.update_every_n_keyframes);
  params_.loop_translation_sigma_m = std::max(1e-6, params_.loop_translation_sigma_m);
  params_.loop_rotation_sigma_deg = std::max(1e-6, params_.loop_rotation_sigma_deg);
  params_.loop_huber_k = std::max(1e-6, params_.loop_huber_k);
  params_.loop_extra_update_iterations =
    std::max(0, params_.loop_extra_update_iterations);
}

bool GlobalGraph::addLoopFactor(
  size_t matched_keyframe_id, size_t current_keyframe_id,
  const Eigen::Isometry3d & relative_pose_optical)
{
  if (!params_.enabled ||
    keyframes_in_graph_.find(matched_keyframe_id) == keyframes_in_graph_.end() ||
    keyframes_in_graph_.find(current_keyframe_id) == keyframes_in_graph_.end() ||
    !relative_pose_optical.matrix().allFinite())
  {
    return false;
  }

  const double rotation_sigma_rad =
    params_.loop_rotation_sigma_deg * M_PI / 180.0;
  const gtsam::Vector6 loop_sigmas(
    (gtsam::Vector6() << rotation_sigma_rad, rotation_sigma_rad,
    rotation_sigma_rad, params_.loop_translation_sigma_m,
    params_.loop_translation_sigma_m,
    params_.loop_translation_sigma_m).finished());
  // Robust kernel: a single surviving false closure degrades instead of
  // destroying the graph.
  const auto loop_noise = gtsam::noiseModel::Robust::Create(
    gtsam::noiseModel::mEstimator::Huber::Create(params_.loop_huber_k),
    gtsam::noiseModel::Diagonal::Sigmas(loop_sigmas));
  new_factors_.add(
    gtsam::BetweenFactor<gtsam::Pose3>(
      gtsam::Symbol('x', matched_keyframe_id),
      gtsam::Symbol('x', current_keyframe_id),
      util::pose_optimization::eigenIsometryToPose3(relative_pose_optical),
      loop_noise));
  loop_edges_.emplace_back(matched_keyframe_id, current_keyframe_id);
  has_pending_updates_ = true;
  force_next_optimize_ = true;
  loop_pending_ = true;
  RCLCPP_INFO(
    logger(), "GlobalGraph loop factor added: %zu <-> %zu (total loops=%zu)",
    matched_keyframe_id, current_keyframe_id, loop_edges_.size());
  return true;
}

void GlobalGraph::addKeyframe(
  const Keyframe & keyframe,
  const std::vector<MapPoint> & observed_points,
  double fx, double fy, double cx, double cy,
  bool is_first_keyframe)
{
  if (!params_.enabled || fx <= 0.0 || fy <= 0.0 ||
    !std::isfinite(fx) || !std::isfinite(fy))
  {
    return;
  }

  const gtsam::Key pose_key = gtsam::Symbol('x', keyframe.id);
  const gtsam::Pose3 optical_pose_in_world =
    util::pose_optimization::opticalCameraPoseInWorld(keyframe.pose.inverse());
  if (!optical_pose_in_world.matrix().allFinite()) {
    return;
  }

  const bool is_new_keyframe = keyframes_in_graph_.insert(keyframe.id).second;
  if (is_new_keyframe) {
    new_values_.insert(pose_key, optical_pose_in_world);

    if (is_first_keyframe || !last_keyframe_optical_pose_in_world_.has_value()) {
      const auto prior_noise = gtsam::noiseModel::Diagonal::Sigmas(
        gtsam::Vector6::Constant(params_.prior_sigma));
      new_factors_.add(
        gtsam::PriorFactor<gtsam::Pose3>(pose_key, optical_pose_in_world, prior_noise));
    } else {
      const gtsam::Key previous_pose_key = gtsam::Symbol('x', last_keyframe_id_);
      const gtsam::Pose3 relative_pose =
        last_keyframe_optical_pose_in_world_->between(optical_pose_in_world);
      double sigma_scale = 1.0;
      if (params_.odometry_jump_threshold_m > 0.0 &&
        relative_pose.translation().norm() > params_.odometry_jump_threshold_m)
      {
        sigma_scale = std::max(1.0, params_.odometry_jump_sigma_scale);
        RCLCPP_WARN(
          logger(),
          "GlobalGraph odometry jump %zu -> %zu (%.1fm): treating as "
          "discontinuity (sigma x%.0f)",
          last_keyframe_id_, keyframe.id, relative_pose.translation().norm(),
          sigma_scale);
      }
      const double rotation_sigma_rad =
        sigma_scale * params_.odometry_rotation_sigma_deg * M_PI / 180.0;
      const double translation_sigma_m =
        sigma_scale * params_.odometry_translation_sigma_m;
      const gtsam::Vector6 odometry_sigmas(
        (gtsam::Vector6() << rotation_sigma_rad, rotation_sigma_rad,
        rotation_sigma_rad, translation_sigma_m,
        translation_sigma_m,
        translation_sigma_m).finished());
      const auto odometry_noise =
        gtsam::noiseModel::Diagonal::Sigmas(odometry_sigmas);
      new_factors_.add(
        gtsam::BetweenFactor<gtsam::Pose3>(
          previous_pose_key, pose_key, relative_pose, odometry_noise));
      pose_edges_.emplace_back(last_keyframe_id_, keyframe.id);
    }
  }

  if (!params_.use_projection_factors) {
    last_keyframe_optical_pose_in_world_ = optical_pose_in_world;
    last_keyframe_id_ = keyframe.id;
    ++keyframes_since_optimize_;
    has_pending_updates_ = true;
    return;
  }

  const auto base_noise =
    gtsam::noiseModel::Isotropic::Sigma(2, params_.projection_sigma_px);
  const auto robust_noise = gtsam::noiseModel::Robust::Create(
    gtsam::noiseModel::mEstimator::Huber::Create(params_.huber_k), base_noise);
  const auto calibration =
    gtsam::make_shared<gtsam::Cal3_S2>(fx, fy, 0.0, cx, cy);
  using ProjectionFactor = gtsam::GenericProjectionFactor<
    gtsam::Pose3, gtsam::Point3, gtsam::Cal3_S2>;

  for (const auto & point : observed_points) {
    if (!point.position.allFinite()) {
      continue;
    }
    const gtsam::Key landmark_key = gtsam::Symbol('l', point.id);

    if (landmarks_in_graph_.find(point.id) == landmarks_in_graph_.end()) {
      // Admit a landmark only once it has been observed from at least two
      // keyframes. A single projection factor leaves the point unconstrained
      // along its viewing ray (ill-conditioned for iSAM2), and most
      // single-view stereo points get culled shortly after creation anyway —
      // keeping them out cuts the graph size dramatically.
      if (point.observations.size() < 2) {
        continue;
      }
      landmarks_in_graph_.insert(point.id);
      new_values_.insert(landmark_key, gtsam::Point3(point.position));
      // Backfill projection factors for every past observation whose keyframe
      // already has a pose node, so the first sighting is not lost.
      for (const auto & observation : point.observations) {
        if (keyframes_in_graph_.find(observation.keyframe_id) ==
          keyframes_in_graph_.end())
        {
          continue;
        }
        new_factors_.add(
          gtsam::make_shared<ProjectionFactor>(
            gtsam::Point2(observation.pixel.x, observation.pixel.y),
            robust_noise, gtsam::Symbol('x', observation.keyframe_id),
            landmark_key, calibration));
      }
    } else {
      const auto observation_it = std::find_if(
        point.observations.begin(), point.observations.end(),
        [&](const Observation & observation) {
          return observation.keyframe_id == keyframe.id;
        });
      if (observation_it == point.observations.end()) {
        continue;
      }
      new_factors_.add(
        gtsam::make_shared<ProjectionFactor>(
          gtsam::Point2(observation_it->pixel.x, observation_it->pixel.y),
          robust_noise, pose_key, landmark_key, calibration));
    }
  }

  last_keyframe_optical_pose_in_world_ = optical_pose_in_world;
  last_keyframe_id_ = keyframe.id;
  ++keyframes_since_optimize_;
  has_pending_updates_ = true;
}

void GlobalGraph::optimize(IMapStore & map_db)
{
  if (!params_.enabled || !has_pending_updates_) {
    return;
  }
  if (!force_next_optimize_ &&
    keyframes_since_optimize_ < static_cast<size_t>(params_.update_every_n_keyframes))
  {
    return;
  }

  try {
    const bool loop_correction = loop_pending_;
    // Pre-update estimate: reference for the world-frame delta each pose
    // receives from the loop closure. Keys new in this batch fall back to
    // their initial values (== the current map poses).
    gtsam::Values pre_estimate;
    gtsam::Values pending_values;
    if (loop_correction) {
      pre_estimate = isam2_.calculateEstimate();
      pending_values = new_values_;
    }

    isam2_.update(new_factors_, new_values_);
    if (loop_pending_) {
      // A loop closure moves poses far from their linearization points;
      // extra sweeps let iSAM2 relinearize until the correction settles.
      for (int i = 0; i < params_.loop_extra_update_iterations; ++i) {
        isam2_.update();
      }
    }
    new_factors_.resize(0);
    new_values_.clear();
    keyframes_since_optimize_ = 0;
    has_pending_updates_ = false;
    force_next_optimize_ = false;
    loop_pending_ = false;

    const gtsam::Values estimate = isam2_.calculateEstimate();

    if (!params_.use_projection_factors) {
      if (loop_correction) {
        applyPoseGraphCorrection(map_db, pre_estimate, pending_values, estimate);
      }
      return;
    }

    std::vector<Keyframe> updated_keyframes;
    updated_keyframes.reserve(keyframes_in_graph_.size());
    for (const size_t keyframe_id : keyframes_in_graph_) {
      const gtsam::Key pose_key = gtsam::Symbol('x', keyframe_id);
      if (!estimate.exists(pose_key)) {
        continue;
      }
      const gtsam::Pose3 optical_pose = estimate.at<gtsam::Pose3>(pose_key);
      if (!optical_pose.matrix().allFinite()) {
        continue;
      }
      Keyframe updated;
      updated.id = keyframe_id;
      updated.pose =
        util::pose_optimization::worldToCameraBodyPoseFromOpticalPoseInWorld(
        optical_pose).inverse();
      updated_keyframes.push_back(updated);
    }
    map_db.updateKeyframePoses(updated_keyframes);

    auto current_points = map_db.allMapPoints();
    std::vector<MapPoint> updated_points;
    updated_points.reserve(landmarks_in_graph_.size());
    for (auto & point : current_points) {
      if (landmarks_in_graph_.find(point.id) == landmarks_in_graph_.end()) {
        continue;
      }
      const gtsam::Key landmark_key = gtsam::Symbol('l', point.id);
      if (!estimate.exists(landmark_key)) {
        continue;
      }
      const gtsam::Point3 optimized_position = estimate.at<gtsam::Point3>(landmark_key);
      if (!optimized_position.allFinite()) {
        continue;
      }
      point.position = optimized_position;
      updated_points.push_back(std::move(point));
    }
    map_db.replaceMapPoints(updated_points);

    RCLCPP_INFO(
      logger(),
      "GlobalGraph optimize: keyframes=%zu landmarks=%zu updated_poses=%zu "
      "updated_landmarks=%zu",
      keyframes_in_graph_.size(), landmarks_in_graph_.size(),
      updated_keyframes.size(), updated_points.size());
  } catch (const std::exception & error) {
    RCLCPP_WARN(logger(), "GlobalGraph optimize failed: %s", error.what());
    new_factors_.resize(0);
    new_values_.clear();
    keyframes_since_optimize_ = 0;
    has_pending_updates_ = false;
    force_next_optimize_ = false;
    loop_pending_ = false;
  }
}

void GlobalGraph::applyPoseGraphCorrection(
  IMapStore & map_db, const gtsam::Values & pre_estimate,
  const gtsam::Values & pending_values, const gtsam::Values & estimate)
{
  // World-frame left-delta each keyframe pose received from the loop
  // closure. Optical and body poses share the same left-delta (they differ
  // by a right-multiplied constant), so it applies directly to map poses.
  std::unordered_map<size_t, Eigen::Isometry3d> delta_by_keyframe;
  delta_by_keyframe.reserve(keyframes_in_graph_.size());
  double max_delta_m = 0.0;
  for (const size_t keyframe_id : keyframes_in_graph_) {
    const gtsam::Key pose_key = gtsam::Symbol('x', keyframe_id);
    if (!estimate.exists(pose_key)) {
      continue;
    }
    const gtsam::Pose3 post = estimate.at<gtsam::Pose3>(pose_key);
    gtsam::Pose3 pre = post;
    if (pre_estimate.exists(pose_key)) {
      pre = pre_estimate.at<gtsam::Pose3>(pose_key);
    } else if (pending_values.exists(pose_key)) {
      pre = pending_values.at<gtsam::Pose3>(pose_key);
    }
    const Eigen::Isometry3d delta =
      util::pose_optimization::pose3ToEigenIsometry(post) *
      util::pose_optimization::pose3ToEigenIsometry(pre).inverse();
    if (!delta.matrix().allFinite()) {
      continue;
    }
    const double delta_m = delta.translation().norm();
    if (delta_m < 1e-6) {
      continue;
    }
    max_delta_m = std::max(max_delta_m, delta_m);
    delta_by_keyframe.emplace(keyframe_id, delta);
  }
  if (delta_by_keyframe.empty()) {
    return;
  }

  std::vector<Keyframe> updated_keyframes;
  updated_keyframes.reserve(delta_by_keyframe.size());
  for (const auto & keyframe : map_db.allKeyframes()) {
    const auto delta_it = delta_by_keyframe.find(keyframe.id);
    if (delta_it == delta_by_keyframe.end()) {
      continue;
    }
    Keyframe updated;
    updated.id = keyframe.id;
    updated.pose = delta_it->second * keyframe.pose;
    if (!updated.pose.matrix().allFinite()) {
      continue;
    }
    updated_keyframes.push_back(updated);
  }
  map_db.updateKeyframePoses(updated_keyframes);

  // Landmarks follow the keyframe that created them, which keeps every
  // map point consistent with its (corrected) observing poses.
  auto current_points = map_db.allMapPoints();
  std::vector<MapPoint> updated_points;
  for (auto & point : current_points) {
    const auto delta_it = delta_by_keyframe.find(point.source_keyframe_id);
    if (delta_it == delta_by_keyframe.end()) {
      continue;
    }
    const Eigen::Vector3d corrected = delta_it->second * point.position;
    if (!corrected.allFinite()) {
      continue;
    }
    point.position = corrected;
    updated_points.push_back(std::move(point));
  }
  map_db.replaceMapPoints(updated_points);

  // Everything derived from the newest pose before this correction (the
  // odometry-factor reference and any still-queued keyframe jobs) lives in
  // the pre-correction frame; expose the newest keyframe's delta so callers
  // can migrate them, and migrate our own reference here.
  const auto last_delta_it = delta_by_keyframe.find(last_keyframe_id_);
  if (last_delta_it != delta_by_keyframe.end()) {
    last_loop_world_delta_ = last_delta_it->second;
    if (last_keyframe_optical_pose_in_world_.has_value()) {
      last_keyframe_optical_pose_in_world_ =
        util::pose_optimization::eigenIsometryToPose3(
        last_delta_it->second *
        util::pose_optimization::pose3ToEigenIsometry(
          last_keyframe_optical_pose_in_world_.value()));
    }
  }

  RCLCPP_INFO(
    logger(),
    "Loop correction applied: keyframes=%zu map_points=%zu max_shift=%.2fm",
    updated_keyframes.size(), updated_points.size(), max_delta_m);
}

std::optional<Eigen::Isometry3d> GlobalGraph::consumeLastLoopCorrection()
{
  const auto delta = last_loop_world_delta_;
  last_loop_world_delta_.reset();
  return delta;
}

std::vector<size_t> GlobalGraph::keyframeNodeIds() const
{
  return std::vector<size_t>(keyframes_in_graph_.begin(), keyframes_in_graph_.end());
}

const std::vector<std::pair<size_t, size_t>> & GlobalGraph::poseEdges() const
{
  return pose_edges_;
}

const std::vector<std::pair<size_t, size_t>> & GlobalGraph::loopEdges() const
{
  return loop_edges_;
}

}  // namespace visual_slam::map
