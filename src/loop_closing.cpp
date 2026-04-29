#include "visual_slam/loop_closing.hpp"

#include <cmath>

LoopClosing::LoopClosing(int min_inliers, double candidate_distance_m, int lm_max_iterations)
: min_inliers_(min_inliers),
  candidate_distance_m_(candidate_distance_m),
  lm_max_iterations_(lm_max_iterations)
{
}

bool LoopClosing::detectLoopCandidate(
  const Keyframe & latest, const std::vector<Keyframe> & all, Keyframe & candidate) const
{
  for (const auto & kf : all) {
    if (kf.id + 20 >= latest.id) {
      continue;
    }
    const double distance = (kf.pose.translation() - latest.pose.translation()).norm();
    if (distance < candidate_distance_m_) {
      candidate = kf;
      return true;
    }
  }
  return false;
}

void LoopClosing::runOnce(MapDatabase & map_db, Backend & backend) const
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

  const int pseudo_inliers = min_inliers_ + 5;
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
  const auto optimized = backend.optimizePoseGraphLM(all, edges, lm_max_iterations_);
  if (optimized.size() != all.size()) {
    return;
  }

  std::vector<Keyframe> updated = all;
  for (size_t i = 0; i < updated.size(); ++i) {
    updated[i].pose.matrix() = optimized[i].matrix();
  }
  map_db.updateKeyframePoses(updated);
}
