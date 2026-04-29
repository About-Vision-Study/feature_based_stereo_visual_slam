#pragma once

#include "visual_slam/backend.hpp"
#include "visual_slam/slam_types.hpp"

class LoopClosing
{
public:
  LoopClosing(int min_inliers, double candidate_distance_m, int lm_max_iterations);

  void runOnce(MapDatabase & map_db, Backend & backend) const;

private:
  bool detectLoopCandidate(const Keyframe & latest, const std::vector<Keyframe> & all, Keyframe & candidate) const;

  int min_inliers_{30};
  double candidate_distance_m_{2.0};
  int lm_max_iterations_{30};
};
