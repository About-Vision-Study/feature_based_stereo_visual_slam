#pragma once

#include <vector>

#include "visual_slam/core/map_store.hpp"
#include "visual_slam/interfaces/bundle_adjuster.hpp"

namespace visual_slam
{

/** Builds the window BA problem from the map, solves it, writes it back and drops outlier observations. */
class LocalBundleAdjustment
{
public:
  struct Params
  {
    bool enabled{true};
    /** true = joint pose + landmark BA, false = poses only. */
    bool optimize_landmarks{false};
    /** Landmarks farther than this from every observing keyframe stay fixed; <= 0 = no limit. */
    double max_optimized_landmark_depth_m{25.0};
    double landmark_prior_sigma_m{0.5};
    /** Fixed ring: out-of-window keyframes sharing enough window landmarks join as pinned poses. */
    int boundary_max_keyframes{6};
    int boundary_min_shared_points{10};
    double outlier_chi2_threshold{5.991};
    double reprojection_sigma_px{2.0};
    double huber_k{4.0};
    int max_iterations{30};
    int min_landmarks{6};
  };

  LocalBundleAdjustment(const Params & params, const IBundleAdjuster & adjuster);

  bool run(MapStore & map, const std::vector<size_t> & window, const PinholeCamera & camera) const;

private:
  std::vector<size_t> selectBoundary(const std::vector<MapPoint> & points, const std::unordered_set<size_t> & window) const;
  BundleProblem buildProblem(const MapStore & map, const std::vector<MapPoint> & points, const std::unordered_set<size_t> & window,
                             const PinholeCamera & camera) const;
  /** Pins the oldest window poses until enough poses are fixed to remove the gauge freedom. */
  void fixGauge(BundleProblem & problem) const;
  /** Copies landmarks back into `points`, removes outlier observations, and returns the changed points. */
  std::vector<MapPoint> applyResult(const BundleProblem & problem, const std::vector<MapPoint> & points, const MapStore & map, size_t & removed) const;

  Params params_;
  const IBundleAdjuster & adjuster_;
};

}  // namespace visual_slam
