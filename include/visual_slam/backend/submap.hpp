#pragma once

#include <unordered_set>
#include <vector>

#include "visual_slam/core/geometry.hpp"
#include "visual_slam/core/map_store.hpp"

namespace visual_slam
{

/** Sliding covisibility window: window selection, matching against it, and keyframe insertion with fusion/culling. */
class Submap
{
public:
  struct Params
  {
    int window_size{5};
    /** Extra shared points credited to keyframes already in the window. */
    double window_hysteresis_margin{1.0};
    int max_descriptor_distance{64};
    double descriptor_ratio{0.8};
    double reprojection_gate_px{40.0};
    double orb_scale_factor{1.2};
    int orb_n_levels{8};
    double merge_distance_m{0.20};
    int merge_max_descriptor_distance{100};
    int cull_min_visible{3};
    double cull_min_found_ratio{0.40};
    int covisibility_min_shared_points{15};
  };

  struct Matches
  {
    /** Matched map points with the new observation appended. */
    std::vector<MapPoint> updated_points;
    /** Per feature: true while no map point claimed it. */
    std::vector<bool> unmatched_features;
    /** Every active map point that projected inside the image, matched or not. */
    std::unordered_set<size_t> visible_point_ids;
  };

  struct InsertStats
  {
    size_t culled{0};
    size_t fused{0};
  };

  explicit Submap(const Params & params);

  Matches matchExistingMapPoints(const MapStore & map, const Features & features, const Eigen::Isometry3d & world_to_cam, const PinholeCamera & camera,
                                 const cv::Size & image_size, size_t keyframe_id) const;

  /** Stores the keyframe with its matched and new points, then culls and fuses the map. */
  InsertStats insertKeyframe(MapStore & map, const Keyframe & keyframe, const Matches & matches, const std::vector<MapPoint> & new_points) const;

  /** Newest keyframe plus the ones sharing most points with it, newest first on ties. */
  std::vector<size_t> selectWindow(const MapStore & map) const;

  /** Covisibility graph over the whole map, strongest edge first. */
  std::vector<CovisibilityEdge> covisibilityEdges(const MapStore & map) const;

private:
  std::vector<MapPoint> cullAndFuse(std::vector<MapPoint> points, const std::unordered_set<size_t> & window, const std::unordered_set<size_t> & visible_ids,
                                    size_t current_keyframe_id, InsertStats & stats) const;

  Params params_;
};

/** Sets the point's descriptor to the observed one with the lowest median distance to the others. */
void refreshDescriptor(MapPoint & point, const MapStore & map);

}  // namespace visual_slam
