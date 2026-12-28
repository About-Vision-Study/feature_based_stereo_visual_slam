#pragma once

#include "visual_slam/interfaces/pose_graph.hpp"
#include "visual_slam/optimization/ceres_costs.hpp"

namespace visual_slam
{

/** Batch pose graph. Without loops the VIO chain is already optimal, so it only solves when a loop arrives. */
class CeresPoseGraph final : public IPoseGraph
{
public:
  struct Params
  {
    bool enabled{true};
    double vio_translation_sigma_m{0.05};
    double vio_rotation_sigma_deg{1.0};
    /** Widens a VIO edge that spans frames without vision. */
    double vio_imu_only_sigma_scale{10.0};
    double loop_translation_sigma_m{0.3};
    double loop_rotation_sigma_deg{2.0};
    /** Robust kernel width for loop edges (guards against a false closure). */
    double loop_huber_k{1.0};
    int max_iterations{50};
  };

  explicit CeresPoseGraph(const Params & params);

  void addKeyframe(size_t keyframe_id, const Eigen::Isometry3d & pose, bool imu_only) override;
  bool addLoop(size_t matched_id, size_t current_id, const Eigen::Isometry3d & relative_pose) override;
  std::unordered_map<size_t, Eigen::Isometry3d> optimize() override;
  std::vector<PoseGraphEdge> edges() const override;

private:
  struct Edge
  {
    size_t from_index{0};
    size_t to_index{0};
    Eigen::Isometry3d relative_pose{Eigen::Isometry3d::Identity()};
    double rotation_sigma_rad{0.0};
    double translation_sigma_m{0.0};
    bool is_loop{false};
  };

  Params params_;
  std::vector<size_t> node_ids_;
  std::vector<Eigen::Isometry3d> node_poses_;
  std::unordered_map<size_t, size_t> index_by_id_;
  std::vector<Edge> edges_;
  /** Loop edges added since the last solve sit at the back of edges_. */
  size_t pending_loops_{0};
};

}  // namespace visual_slam
