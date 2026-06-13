#pragma once

#include <vector>

#include "visual_slam/map/types.hpp"

namespace visual_slam::map
{

class GlobalMap;

/** Local mapping / lightweight refinement over a sliding keyframe window. */
class Submap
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
  };

  explicit Submap(
    const Params & params, double fx = 0.0, double fy = 0.0,
    double cx = 0.0, double cy = 0.0);

  bool runFullBundleAdjustment(GlobalMap & map_db) const;

  std::vector<MapPoint> activeMapPoints(const GlobalMap & map_db) const;

  std::vector<MapPoint> globalMapPoints(const GlobalMap & map_db) const;

private:
  Params params_;
  double fx_{0.0};
  double fy_{0.0};
  double cx_{0.0};
  double cy_{0.0};
};

}  // namespace visual_slam::map
