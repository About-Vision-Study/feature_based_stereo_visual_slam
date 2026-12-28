#pragma once

#include <optional>

#include "visual_slam/core/geometry.hpp"
#include "visual_slam/core/map_store.hpp"

namespace visual_slam
{

struct LoopClosure
{
  size_t matched_id{0};
  size_t current_id{0};
  /** Current camera body expressed in the matched camera body. */
  Eigen::Isometry3d relative_pose{Eigen::Isometry3d::Identity()};
  size_t inliers{0};
  double correction_m{0.0};
};

struct Relocalization
{
  size_t matched_id{0};
  Eigen::Isometry3d world_to_cam{Eigen::Isometry3d::Identity()};
  size_t inliers{0};
};

/** Finds revisited places in the map. */
class ILoopDetector
{
public:
  virtual ~ILoopDetector() = default;

  /** Loop search for one new keyframe (mapping thread only). */
  virtual std::optional<LoopClosure> detect(const Keyframe & current, const MapStore & map, const PinholeCamera & camera) = 0;

  /** Pose of a lost camera from appearance alone; stateless, safe to call from the tracking thread. */
  virtual std::optional<Relocalization> relocalize(const Features & features, const MapStore & map, const PinholeCamera & camera) const = 0;
};

}  // namespace visual_slam
