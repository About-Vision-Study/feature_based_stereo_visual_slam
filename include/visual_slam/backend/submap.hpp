#pragma once

#include <unordered_set>
#include <vector>

#include <Eigen/Dense>
#include <opencv2/core.hpp>
#include <opencv2/features2d.hpp>

#include "visual_slam/core/keyframe.hpp"
#include "visual_slam/core/map_store.hpp"
#include "visual_slam/core/types.hpp"

namespace visual_slam::map
{

/**
 * Local mapping / lightweight refinement over a sliding covisibility window:
 * existing-point matching, keyframe insertion (fusion/culling), and GTSAM
 * local BA. All methods are const and the class holds no per-call state, so
 * one instance is safely shared between the tracking and mapping threads.
 */
class Submap
{
public:
  struct Params
  {
    int window_size{5};
    int min_observations{2};
    int min_landmarks{6};
    int min_active_poses{2};
    int max_descriptor_distance{64};
    double descriptor_ratio{0.8};
    double reprojection_gate_px{40.0};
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
    bool optimize_landmarks{false};
    // Full BA only: landmarks farther than this from every observing window
    // keyframe stay FIXED in the graph (they still constrain rotation but
    // cannot be dragged around by their weak depth observability). <=0 lifts
    // the limit (all optimizable landmarks free).
    double max_optimized_landmark_depth_m{25.0};
    // Full BA only: weak position prior applied to each free landmark at its
    // current estimate, damping large per-iteration jumps. <=0 disables.
    double landmark_prior_sigma_m{0.5};
    // Full BA only: ORB-SLAM-style fixed second ring. Keyframes outside the
    // window that observe window landmarks join the BA as FIXED poses, so a
    // free landmark stays consistent with how the older map saw it instead of
    // drifting along with the window. Caps how many ring keyframes join
    // (strongest covisibility first); 0 disables the ring.
    int boundary_max_keyframes{6};
    // Minimum window landmarks a ring candidate must observe to join; below
    // this the link is incidental and only adds factors.
    int boundary_min_shared_points{10};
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
    int cull_min_visible{3};
    double cull_min_found_ratio{0.40};
    // Minimum shared map points for a covisibility edge to exist. Below this
    // the link is incidental (a handful of far points seen from both views)
    // and only clutters the graph.
    int covisibility_min_shared_points{15};
  };

  struct ExistingMapPointMatches
  {
    std::vector<MapPoint> updated_points;
    std::vector<uint8_t> unmatched_features;
    size_t matched_count{0};
    /**
     * Ids of every active map point that projected inside the image, matched
     * or not. insertKeyframe() folds these into MapPoint::visible_count so the
     * found ratio can be evaluated; the points that missed are exactly the
     * evidence the cull needs, and they are absent from updated_points.
     */
    std::vector<size_t> visible_point_ids;
  };

  struct KeyframeInsertResult
  {
    bool accepted{false};
    size_t existing_observations{0};
    size_t new_points{0};
    size_t culled_points{0};
    /** Subset of culled_points dropped by the found-ratio (alignment) rule. */
    size_t unaligned_culled_points{0};
    size_t fused_points{0};
    size_t total_points{0};
  };

  explicit Submap(const Params & params);

  /** Local BA over the active window. Camera intrinsics come from the
   *  keyframe's rectified projection matrix, passed per call. */
  bool runLocalBundleAdjustment(
    MapStore & map_db, double fx, double fy, double cx, double cy,
    const std::unordered_set<size_t> & preferred_keyframe_ids = {}) const;

  std::vector<Keyframe> localKeyframes(
    const MapStore & map_db,
    const std::unordered_set<size_t> & preferred_keyframe_ids = {}) const;

  ExistingMapPointMatches matchExistingMapPoints(
    const MapStore & map_db,
    const std::vector<cv::KeyPoint> & keypoints, const cv::Mat & descriptors,
    const Eigen::Isometry3d & pose_world_to_camera, const cv::Mat & projection,
    const cv::Size & image_size, size_t keyframe_id) const;

  KeyframeInsertResult insertKeyframe(
    MapStore & map_db, const Keyframe & keyframe,
    const ExistingMapPointMatches & existing_matches,
    const std::vector<MapPoint> & new_map_points,
    size_t current_keyframe_id, double fusion_distance_m,
    int fusion_descriptor_distance,
    const std::unordered_set<size_t> & preferred_keyframe_ids = {}) const;

  /**
   * Covisibility graph over the whole map, weighted by shared map points and
   * thresholded by covisibility_min_shared_points. Recomputed on demand
   * rather than maintained incrementally: culling and fusion both rewrite
   * observations, so a cached graph would drift out of sync with the map.
   */
  std::vector<CovisibilityEdge> covisibilityEdges(
    const MapStore & map_db) const;

  static void transformLocalMapPointsToWorld(
    std::vector<MapPoint> & points,
    const Eigen::Isometry3d & pose_world_to_camera);

private:
  Params params_;
};

}  // namespace visual_slam::map
