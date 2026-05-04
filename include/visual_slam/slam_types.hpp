#pragma once

/** Compatibility shim: core SLAM types live under `visual_slam::map`. */
#include "visual_slam/map/global_map.hpp"
#include "visual_slam/map/keyframe.hpp"
#include "visual_slam/map/types.hpp"

namespace visual_slam
{
using map::Frame;
using map::GlobalMap;
using map::Keyframe;
using map::MapPoint;
using map::PoseGraphEdge;
}  // namespace visual_slam
