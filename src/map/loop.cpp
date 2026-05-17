#include "visual_slam/map/loop.hpp"

#include <cmath>

#include <gtsam/inference/Symbol.h>
#include <gtsam/nonlinear/LevenbergMarquardtOptimizer.h>
#include <gtsam/nonlinear/NonlinearFactorGraph.h>
#include <gtsam/nonlinear/Values.h>
#include <gtsam/slam/BetweenFactor.h>

#include "visual_slam/map/global_map.hpp"

namespace visual_slam::map
{

Loop::Loop(int min_inliers, double candidate_distance_m, int lm_max_iterations)
: min_inliers_(min_inliers),
  candidate_distance_m_(candidate_distance_m),
  lm_max_iterations_(lm_max_iterations)
{
}

bool Loop::detectLoopCandidate(
  const Keyframe & latest, const std::vector<Keyframe> & all, Keyframe & candidate) const
{
  double best_score = 0.0;
  bool found = false;
  for (const auto & kf : all) {
    if (kf.id + 20 >= latest.id) {
      continue;
    }
    const double distance = (kf.pose.translation() - latest.pose.translation()).norm();
    const double descriptor_score = latest.descriptorSimilarity(kf);
    if (distance < candidate_distance_m_ && descriptor_score > min_descriptor_similarity_ &&
        descriptor_score > best_score) {
      candidate = kf;
      best_score = descriptor_score;
      found = true;
    }
  }
  return found;
}

std::vector<gtsam::Pose3> Loop::optimizePoseGraphLM(
  const std::vector<Keyframe> & keyframes, const std::vector<PoseGraphEdge> & edges, int max_iterations) const
{
  if (keyframes.empty()) {
    return {};
  }

  gtsam::NonlinearFactorGraph graph;
  gtsam::Values initial_values;
  std::vector<gtsam::Pose3> optimized;
  optimized.reserve(keyframes.size());

  auto prior_noise = gtsam::noiseModel::Diagonal::Sigmas(
    (gtsam::Vector(6) << 1e-4, 1e-4, 1e-4, 1e-3, 1e-3, 1e-3).finished());
  const auto & first = keyframes.front();
  graph.add(gtsam::PriorFactor<gtsam::Pose3>(
    gtsam::Symbol('x', first.id), gtsam::Pose3(first.pose.matrix()), prior_noise));

  for (const auto & kf : keyframes) {
    initial_values.insert(gtsam::Symbol('x', kf.id), gtsam::Pose3(kf.pose.matrix()));
  }

  auto between_noise = gtsam::noiseModel::Diagonal::Sigmas(
    (gtsam::Vector(6) << 0.03, 0.03, 0.03, 0.1, 0.1, 0.1).finished());
  for (const auto & edge : edges) {
    graph.add(gtsam::BetweenFactor<gtsam::Pose3>(
      gtsam::Symbol('x', edge.from), gtsam::Symbol('x', edge.to), edge.relative_pose, between_noise));
  }

  gtsam::LevenbergMarquardtParams params;
  params.maxIterations = max_iterations;
  gtsam::LevenbergMarquardtOptimizer optimizer(graph, initial_values, params);
  const gtsam::Values result = optimizer.optimize();

  for (const auto & kf : keyframes) {
    optimized.push_back(result.at<gtsam::Pose3>(gtsam::Symbol('x', kf.id)));
  }
  return optimized;
}

void Loop::runOnce(GlobalMap & map_db) const
{
  const auto latest_opt = map_db.latestKeyframe();
  if (!latest_opt.has_value()) {
    return;
  }

  const auto all = map_db.allKeyframes();
  if (all.size() < 30) {
    return;
  }

  Keyframe candidate;
  const Keyframe latest = latest_opt.value();
  if (!detectLoopCandidate(latest, all, candidate)) {
    return;
  }
  if (map_db.hasPoseGraphEdge(candidate.id, latest.id, true)) {
    return;
  }

  const int pseudo_inliers = static_cast<int>(latest.descriptorSimilarity(candidate) * 1000.0);
  if (pseudo_inliers < min_inliers_) {
    return;
  }

  PoseGraphEdge loop_edge;
  loop_edge.from = candidate.id;
  loop_edge.to = latest.id;
  loop_edge.relative_pose = gtsam::Pose3(candidate.pose.matrix().inverse() * latest.pose.matrix());
  loop_edge.is_loop = true;
  map_db.addPoseGraphEdge(loop_edge);

  const auto edges = map_db.poseGraphEdges();
  const auto optimized = optimizePoseGraphLM(all, edges, lm_max_iterations_);
  if (optimized.size() != all.size()) {
    return;
  }

  std::vector<Keyframe> updated = all;
  for (size_t i = 0; i < updated.size(); ++i) {
    updated[i].pose.matrix() = optimized[i].matrix();
  }
  map_db.updateKeyframePoses(updated);
}

}  // namespace visual_slam::map
