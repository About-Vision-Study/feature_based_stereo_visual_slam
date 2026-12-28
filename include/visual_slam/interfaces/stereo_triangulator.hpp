#pragma once

#include <vector>

#include "visual_slam/core/geometry.hpp"
#include "visual_slam/core/types.hpp"

namespace visual_slam
{

/** Matches a rectified stereo pair and triangulates each match, best match first. */
class IStereoTriangulator
{
public:
  virtual ~IStereoTriangulator() = default;

  virtual std::vector<StereoPoint> triangulate(const Features & left, const Features & right, const StereoCamera & camera) const = 0;
};

}  // namespace visual_slam
