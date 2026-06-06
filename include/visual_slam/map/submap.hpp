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
  explicit Submap(int window_size);

  void runFullBundleAdjustment(GlobalMap & map_db) const;

  std::vector<MapPoint> activeMapPoints(const GlobalMap & map_db) const;

private:
  int window_size_{10};
};

}  // namespace visual_slam::map
