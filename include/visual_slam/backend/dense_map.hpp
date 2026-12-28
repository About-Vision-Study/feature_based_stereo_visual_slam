#pragma once

#include <utility>
#include <vector>

#include "visual_slam/core/geometry.hpp"
#include "visual_slam/core/map_store.hpp"

namespace visual_slam
{

/** SGBM dense clouds kept per keyframe, so loop corrections move them (visualization only). */
class DenseMap
{
public:
  struct Params
  {
    bool enabled{false};
    size_t max_points_per_keyframe{20000};
    double min_depth_m{0.5};
    double max_depth_m{50.0};
    double voxel_size_m{0.15};
  };

  explicit DenseMap(const Params & params);

  bool enabled() const;
  void addKeyframe(size_t keyframe_id, const StereoFrame & frame, const CameraRig & rig);
  /** Voxel-thinned cloud in the world frame, newest keyframe first. */
  std::vector<ColorPoint> worldPoints(const MapStore & map) const;

private:
  /** Appends the points of one stereo pair in the body frame of the rig. */
  void addView(const StereoView & view, const RigCamera & camera, std::vector<ColorPoint> & points) const;

  Params params_;
  std::vector<std::pair<size_t, std::vector<ColorPoint>>> clouds_;
};

}  // namespace visual_slam
