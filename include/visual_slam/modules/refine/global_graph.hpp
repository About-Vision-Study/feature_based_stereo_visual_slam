#pragma once

#include <optional>
#include <unordered_set>
#include <utility>
#include <vector>

#include <gtsam/geometry/Pose3.h>
#include <gtsam/nonlinear/ISAM2.h>
#include <gtsam/nonlinear/NonlinearFactorGraph.h>
#include <gtsam/nonlinear/Values.h>

#include "visual_slam/core/keyframe.hpp"
#include "visual_slam/core/types.hpp"

namespace visual_slam::map
{

class IMapStore;

/**
 * Incrementally maintained GTSAM iSAM2 pose+landmark graph mirroring
 * IMapStore. Runs alongside the local sliding-window BA (Submap) as an
 * additive global-consistency pass; it does not replace it. The factor
 * graph structure is deliberately loop-closure-ready (plain keyframe pose /
 * landmark graph with an odometry backbone) even though wiring an actual
 * loop-closure factor in is out of scope for now.
 */
class GlobalGraph
{
public:
  struct Params
  {
    bool enabled{true};
    double odometry_translation_sigma_m{0.05};
    double odometry_rotation_sigma_deg{1.0};
    double projection_sigma_px{2.0};
    double huber_k{4.0};
    double prior_sigma{1e-6};
    int update_every_n_keyframes{1};
  };

  explicit GlobalGraph(const Params & params);

  /**
   * Registers one accepted keyframe and the map points it observes.
   * `observed_points` must each carry an Observation for `keyframe.id`
   * (the pixel the projection factor is built from).
   */
  void addKeyframe(
    const Keyframe & keyframe,
    const std::vector<MapPoint> & observed_points,
    double fx, double fy, double cx, double cy,
    bool is_first_keyframe);

  /** Runs the batched-since-last-call iSAM2 update and writes the result back into map_db. */
  void optimize(IMapStore & map_db);

  /** Keyframe ids currently represented as pose nodes in the graph. */
  std::vector<size_t> keyframeNodeIds() const;

  /**
   * Undirected edges of the pose graph as keyframe-id pairs. Currently the
   * odometry backbone between consecutive keyframes; loop-closure edges will
   * be appended here once that stage lands.
   */
  const std::vector<std::pair<size_t, size_t>> & poseEdges() const;

private:
  Params params_;
  gtsam::ISAM2 isam2_;
  gtsam::NonlinearFactorGraph new_factors_;
  gtsam::Values new_values_;
  std::unordered_set<size_t> keyframes_in_graph_;
  std::unordered_set<size_t> landmarks_in_graph_;
  std::vector<std::pair<size_t, size_t>> pose_edges_;
  std::optional<gtsam::Pose3> last_keyframe_optical_pose_in_world_;
  size_t last_keyframe_id_{0};
  size_t keyframes_since_optimize_{0};
  bool has_pending_updates_{false};
};

}  // namespace visual_slam::map
