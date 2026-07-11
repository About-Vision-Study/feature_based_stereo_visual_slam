#include "visual_slam/modules/refine/global_graph.hpp"

#include <algorithm>
#include <cmath>
#include <exception>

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
      const double rotation_sigma_rad =
        params_.odometry_rotation_sigma_deg * M_PI / 180.0;
      const gtsam::Vector6 odometry_sigmas(
        (gtsam::Vector6() << rotation_sigma_rad, rotation_sigma_rad,
        rotation_sigma_rad, params_.odometry_translation_sigma_m,
        params_.odometry_translation_sigma_m,
        params_.odometry_translation_sigma_m).finished());
      const auto odometry_noise =
        gtsam::noiseModel::Diagonal::Sigmas(odometry_sigmas);
      new_factors_.add(
        gtsam::BetweenFactor<gtsam::Pose3>(
          previous_pose_key, pose_key, relative_pose, odometry_noise));
      pose_edges_.emplace_back(last_keyframe_id_, keyframe.id);
    }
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
  if (keyframes_since_optimize_ < static_cast<size_t>(params_.update_every_n_keyframes)) {
    return;
  }

  try {
    isam2_.update(new_factors_, new_values_);
    new_factors_.resize(0);
    new_values_.clear();
    keyframes_since_optimize_ = 0;
    has_pending_updates_ = false;

    const gtsam::Values estimate = isam2_.calculateEstimate();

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
  }
}

std::vector<size_t> GlobalGraph::keyframeNodeIds() const
{
  return std::vector<size_t>(keyframes_in_graph_.begin(), keyframes_in_graph_.end());
}

const std::vector<std::pair<size_t, size_t>> & GlobalGraph::poseEdges() const
{
  return pose_edges_;
}

}  // namespace visual_slam::map
