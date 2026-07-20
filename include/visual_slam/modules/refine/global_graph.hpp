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
 * additive global-consistency pass; it does not replace it. Keyframe poses
 * form an odometry backbone; verified loop closures add BetweenFactor edges
 * between revisited keyframes (addLoopFactor) and force the next optimize()
 * so the accumulated drift is redistributed immediately.
 */
class GlobalGraph
{
public:
  struct Params
  {
    bool enabled{true};
    /**
     * Also add landmark projection factors (full visual graph). Off by
     * default: near-degenerate landmarks (low parallax, culled observations)
     * regularly make iSAM2 throw IndeterminantLinearSystemException, and one
     * discarded batch leaves later factors referencing keys that never made
     * it into the solver — the graph is dead from then on. The pose-graph
     * (odometry + loop closures) is what loop closing actually needs, and
     * landmark refinement is already local BA's job.
     */
    bool use_projection_factors{false};
    double odometry_translation_sigma_m{0.05};
    double odometry_rotation_sigma_deg{1.0};
    /**
     * Consecutive-keyframe steps larger than this are treated as trajectory
     * discontinuities (relocalization jump, recovered loss) rather than real
     * motion; their odometry factor gets sigmas scaled by
     * `odometry_jump_sigma_scale` so the false "motion" cannot constrain the
     * graph. A later loop closure pins the revisited area properly.
     */
    double odometry_jump_threshold_m{10.0};
    double odometry_jump_sigma_scale{100.0};
    double projection_sigma_px{2.0};
    double huber_k{4.0};
    double prior_sigma{1e-6};
    int update_every_n_keyframes{1};
    double loop_translation_sigma_m{0.3};
    double loop_rotation_sigma_deg{2.0};
    /** Robust kernel width for loop factors (guards against a false closure). */
    double loop_huber_k{1.0};
    /** Extra iSAM2 update sweeps after a loop factor so the large correction
     *  relinearizes and converges instead of being applied half-way. */
    int loop_extra_update_iterations{5};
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

  /**
   * Adds a verified loop-closure BetweenFactor between two keyframes already
   * in the graph. `relative_pose_optical` is T_matched_optical ->
   * current_optical (LoopDetector::Result convention). Forces the next
   * optimize() call to run regardless of the keyframe batching cadence.
   * Returns false when either keyframe is unknown to the graph.
   */
  bool addLoopFactor(
    size_t matched_keyframe_id, size_t current_keyframe_id,
    const Eigen::Isometry3d & relative_pose_optical);

  /** Runs the batched-since-last-call iSAM2 update and writes the result back into map_db. */
  void optimize(IMapStore & map_db);

  /** Keyframe ids currently represented as pose nodes in the graph. */
  std::vector<size_t> keyframeNodeIds() const;

  /**
   * Undirected odometry-backbone edges of the pose graph as keyframe-id
   * pairs (consecutive keyframes). Loop closures are in loopEdges().
   */
  const std::vector<std::pair<size_t, size_t>> & poseEdges() const;

  /** Accepted loop-closure edges as keyframe-id pairs. */
  const std::vector<std::pair<size_t, size_t>> & loopEdges() const;

  /**
   * World-frame delta the most recent loop correction applied to the newest
   * keyframe, cleared on read. Callers use it to bring data created in the
   * pre-correction frame (e.g. queued keyframe jobs) into the corrected one.
   */
  std::optional<Eigen::Isometry3d> consumeLastLoopCorrection();

private:
  /** Pose-graph-mode loop write-back: applies each pose's world-frame delta
   *  to the map keyframes and to the landmarks they created. */
  void applyPoseGraphCorrection(
    IMapStore & map_db, const gtsam::Values & pre_estimate,
    const gtsam::Values & pending_values, const gtsam::Values & estimate);

  Params params_;
  gtsam::ISAM2 isam2_;
  gtsam::NonlinearFactorGraph new_factors_;
  gtsam::Values new_values_;
  std::unordered_set<size_t> keyframes_in_graph_;
  std::unordered_set<size_t> landmarks_in_graph_;
  std::vector<std::pair<size_t, size_t>> pose_edges_;
  std::vector<std::pair<size_t, size_t>> loop_edges_;
  std::optional<gtsam::Pose3> last_keyframe_optical_pose_in_world_;
  size_t last_keyframe_id_{0};
  size_t keyframes_since_optimize_{0};
  bool has_pending_updates_{false};
  bool force_next_optimize_{false};
  bool loop_pending_{false};
  std::optional<Eigen::Isometry3d> last_loop_world_delta_;
};

}  // namespace visual_slam::map
