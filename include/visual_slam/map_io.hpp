#pragma once

#include <filesystem>
#include <string>

#include "visual_slam/map/global_map.hpp"

/** Writes pose-graph keyframes, edges, and map points into \p dir (created if missing). */
bool saveGlobalMapSnapshot(
  const visual_slam::map::GlobalMap & map_db, const std::filesystem::path & dir, std::string * error_out);
