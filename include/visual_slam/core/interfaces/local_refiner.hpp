#pragma once

#include <memory>
#include <unordered_set>
#include <vector>

#include <Eigen/Dense>
#include <opencv2/core.hpp>

#include "visual_slam/core/interfaces/map_store.hpp"
#include "visual_slam/core/keyframe.hpp"
#include "visual_slam/core/types.hpp"

namespace visual_slam::map
{

/**
 * Local mapping / lightweight refinement over a sliding keyframe window:
 * existing-point matching, keyframe insertion (fusion/culling), and local BA.
 *
 * Swap point for the local-refinement stage. Instances are cheap, stateless
 * policy objects created per call through ILocalRefinerFactory, so concurrent
 * use from the tracking and mapping threads never shares mutable state.
 */
class ILocalRefiner
{
public:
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

  virtual ~ILocalRefiner() = default;

  virtual bool runLocalBundleAdjustment(
    IMapStore & map_db,
    const std::unordered_set<size_t> & preferred_keyframe_ids = {}) const = 0;

  virtual std::vector<Keyframe> localKeyframes(
    const IMapStore & map_db,
    const std::unordered_set<size_t> & preferred_keyframe_ids = {}) const = 0;

  virtual ExistingMapPointMatches matchExistingMapPoints(
    const IMapStore & map_db,
    const std::vector<cv::KeyPoint> & keypoints, const cv::Mat & descriptors,
    const Eigen::Isometry3d & pose_world_to_camera, const cv::Mat & projection,
    const cv::Size & image_size, size_t keyframe_id) const = 0;

  virtual KeyframeInsertResult insertKeyframe(
    IMapStore & map_db, const Keyframe & keyframe,
    const ExistingMapPointMatches & existing_matches,
    const std::vector<MapPoint> & new_map_points,
    size_t current_keyframe_id, double fusion_distance_m,
    int fusion_descriptor_distance,
    const std::unordered_set<size_t> & preferred_keyframe_ids = {}) const = 0;

  virtual std::vector<MapPoint> activeMapPoints(const IMapStore & map_db) const = 0;

  /**
   * Covisibility graph over the whole map, weighted by shared map points and
   * thresholded by the implementation's minimum. Recomputed on demand rather
   * than maintained incrementally: culling and fusion both rewrite
   * observations, so a cached graph would drift out of sync with the map.
   */
  virtual std::vector<CovisibilityEdge> covisibilityEdges(
    const IMapStore & map_db) const = 0;
};

/**
 * Creates refiner instances on demand. Camera intrinsics are per-creation
 * because tracking refreshes them from the rectified projections at runtime;
 * pass zeros when the caller only needs geometry-free queries.
 */
class ILocalRefinerFactory
{
public:
  virtual ~ILocalRefinerFactory() = default;

  virtual std::unique_ptr<ILocalRefiner> create(
    double fx = 0.0, double fy = 0.0, double cx = 0.0, double cy = 0.0) const = 0;
};

}  // namespace visual_slam::map
