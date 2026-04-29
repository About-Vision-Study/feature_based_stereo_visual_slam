#pragma once

#include <vector>

#include "visual_slam/slam_types.hpp"

class Submapping
{
public:
  explicit Submapping(int window_size);

  void runFullBundleAdjustment(MapDatabase & map_db) const;

private:
  int window_size_{10};
};
