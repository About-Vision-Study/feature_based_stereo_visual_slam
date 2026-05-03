#pragma once

#include <gtsam/geometry/Pose3.h>
#include <vector>

#include "visual_slam/slam_types.hpp"

class LoopClosing
{
public:
  LoopClosing(int min_inliers, double candidate_distance_m, int lm_max_iterations);

  void runOnce(MapDatabase & map_db) const;

private:
  bool detectLoopCandidate(const Keyframe & latest, const std::vector<Keyframe> & all, Keyframe & candidate) const;

  std::vector<gtsam::Pose3> optimizePoseGraphLM(
    const std::vector<Keyframe> & keyframes, const std::vector<PoseGraphEdge> & edges, int max_iterations) const;

  int min_inliers_{30};
  double candidate_distance_m_{2.0};
  int lm_max_iterations_{30};
};
