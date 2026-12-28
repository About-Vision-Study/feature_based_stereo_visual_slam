#pragma once

#include <unordered_map>
#include <vector>

#include <Eigen/Dense>

namespace visual_slam
{

struct PoseGraphEdge
{
  size_t from{0};
  size_t to{0};
  bool is_loop{false};
};

/** Keyframe pose graph: odometry chain plus loop closures. Poses are camera body to world. */
class IPoseGraph
{
public:
  virtual ~IPoseGraph() = default;

  /** Adds a node, linked to the previously added one by an odometry edge. */
  virtual void addKeyframe(size_t keyframe_id, const Eigen::Isometry3d & pose) = 0;

  /** Adds a loop edge; `relative_pose` is the current camera expressed in the matched camera. */
  virtual bool addLoop(size_t matched_id, size_t current_id, const Eigen::Isometry3d & relative_pose) = 0;

  /** Solves the graph if a loop is pending; returns the world-frame delta of every node (empty = nothing changed). */
  virtual std::unordered_map<size_t, Eigen::Isometry3d> optimize() = 0;

  virtual std::vector<PoseGraphEdge> edges() const = 0;
};

}  // namespace visual_slam
