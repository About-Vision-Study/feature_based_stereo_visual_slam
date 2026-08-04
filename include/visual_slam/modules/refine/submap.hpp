#pragma once

#include <memory>
#include <unordered_set>
#include <vector>

#include <Eigen/Dense>
#include <opencv2/core.hpp>
#include <opencv2/features2d.hpp>

#include "visual_slam/core/interfaces/local_refiner.hpp"
#include "visual_slam/core/interfaces/map_store.hpp"
#include "visual_slam/core/keyframe.hpp"
#include "visual_slam/core/types.hpp"

namespace visual_slam::map
{

/** Sliding-window ILocalRefiner: covisibility window + GTSAM local BA. */
class Submap : public ILocalRefiner
{
public:
  struct Params
  {
    int window_size{10};
    int min_observations{2};
    int min_landmarks{6};
    int min_active_poses{2};
    int max_descriptor_distance{64};
    double descriptor_ratio{0.8};
    double reprojection_gate_px{30.0};
    double reprojection_sigma_px{2.0};
    double huber_k{4.0};
    int max_iterations{30};
    double lambda_initial{1e-3};
    double anchor_sigma{1e-6};
    double orb_scale_factor{1.2};
    int orb_n_levels{8};
    double window_hysteresis_margin{1.0};
    // When true the local BA jointly optimizes keyframe poses AND landmark
    // positions (full BA); when false only poses move and landmarks are held
    // fixed (pose-only BA). Full BA fixes the two oldest window keyframes to
    // keep metric scale observable.
    bool optimize_landmarks{true};
    // Full BA only: landmarks farther than this from every observing window
    // keyframe stay FIXED in the graph (they still constrain rotation but
    // cannot be dragged around by their weak depth observability). <=0 lifts
    // the limit (all optimizable landmarks free).
    double max_optimized_landmark_depth_m{50.0};
    // Full BA only: weak position prior applied to each free landmark at its
    // current estimate, damping large per-iteration jumps. <=0 disables.
    double landmark_prior_sigma_m{0.5};
    // After a successful local BA, window observations whose squared
    // reprojection error normalized by reprojection_sigma_px exceeds this
    // chi-square value (2 DOF; 5.991 = 95%) are deleted from the map, so one
    // bad descriptor match cannot keep polluting later BA rounds and inflating
    // covisibility. <=0 disables the rejection pass.
    double outlier_chi2_threshold{5.991};
    // Found-ratio cull, applied at every keyframe insertion (unlike the BA
    // outlier gate above, which needs local BA enabled). A map point is
    // dropped once it has been offered to the matcher cull_min_visible times
    // and matched in fewer than cull_min_found_ratio of them. Set either to 0
    // to disable.
    int cull_min_visible{5};
    double cull_min_found_ratio{0.25};
    // Minimum shared map points for a covisibility edge to exist. Below this
    // the link is incidental (a handful of far points seen from both views)
    // and only clutters the graph.
    int covisibility_min_shared_points{15};
  };

  explicit Submap(
    const Params & params, double fx = 0.0, double fy = 0.0,
    double cx = 0.0, double cy = 0.0);

  bool runLocalBundleAdjustment(
    IMapStore & map_db,
    const std::unordered_set<size_t> & preferred_keyframe_ids = {}) const override;

  std::vector<Keyframe> localKeyframes(
    const IMapStore & map_db,
    const std::unordered_set<size_t> & preferred_keyframe_ids = {}) const override;

  ExistingMapPointMatches matchExistingMapPoints(
    const IMapStore & map_db,
    const std::vector<cv::KeyPoint> & keypoints, const cv::Mat & descriptors,
    const Eigen::Isometry3d & pose_world_to_camera, const cv::Mat & projection,
    const cv::Size & image_size, size_t keyframe_id) const override;

  KeyframeInsertResult insertKeyframe(
    IMapStore & map_db, const Keyframe & keyframe,
    const ExistingMapPointMatches & existing_matches,
    const std::vector<MapPoint> & new_map_points,
    size_t current_keyframe_id, double fusion_distance_m,
    int fusion_descriptor_distance,
    const std::unordered_set<size_t> & preferred_keyframe_ids = {}) const override;

  std::vector<MapPoint> activeMapPoints(const IMapStore & map_db) const override;

  std::vector<CovisibilityEdge> covisibilityEdges(
    const IMapStore & map_db) const override;

  static void transformLocalMapPointsToWorld(
    std::vector<MapPoint> & points,
    const Eigen::Isometry3d & pose_world_to_camera);

private:
  Params params_;
  double fx_{0.0};
  double fy_{0.0};
  double cx_{0.0};
  double cy_{0.0};
};

/** Builds Submap refiners from one fixed parameter set. */
class SubmapRefinerFactory : public ILocalRefinerFactory
{
public:
  explicit SubmapRefinerFactory(const Submap::Params & params)
  : params_(params) {}

  std::unique_ptr<ILocalRefiner> create(
    double fx = 0.0, double fy = 0.0, double cx = 0.0,
    double cy = 0.0) const override
  {
    return std::make_unique<Submap>(params_, fx, fy, cx, cy);
  }

private:
  Submap::Params params_;
};

}  // namespace visual_slam::map
