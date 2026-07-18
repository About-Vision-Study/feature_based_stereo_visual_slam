#pragma once

#include <optional>
#include <unordered_set>
#include <vector>

#include <opencv2/core.hpp>

#include "visual_slam/core/keyframe.hpp"
#include "visual_slam/core/types.hpp"

namespace visual_slam::map
{

/**
 * Thread-safe store for keyframes and landmarks — the shared state between
 * the tracking (callback) thread and the LocalMapping thread.
 *
 * This is a swap point: tracking, local mapping, and output publishing only
 * ever see this interface, so a persistent or loop-closure-aware store can
 * replace the in-memory one without touching the pipeline. Implementations
 * must be safe to call from both threads concurrently.
 */
class IMapStore
{
public:
  virtual ~IMapStore() = default;

  virtual void addKeyframe(const Keyframe & kf) = 0;

  virtual std::optional<Keyframe> latestKeyframe() const = 0;

  /**
   * Current pose (cam-body-to-world) of one keyframe, or nullopt if unknown.
   * Cheap lookup for callers that only need the pose (e.g. the tracking
   * frontend re-anchoring after BA / loop-closure corrections).
   */
  virtual std::optional<Eigen::Isometry3d> keyframePose(size_t keyframe_id) const = 0;

  virtual std::vector<Keyframe> allKeyframes() const = 0;

  /**
   * Publish the covisibility window LocalMapping computed on the last
   * keyframe insertion. Single source of truth for "the active submap":
   * tracking, existing-point matching, and debug publishing all read this
   * instead of re-running the covisibility scan (and possibly disagreeing
   * about hysteresis).
   */
  virtual void setActiveWindow(const std::vector<size_t> & keyframe_ids) = 0;

  virtual std::unordered_set<size_t> activeWindowIds() const = 0;

  /** Window keyframes in stored order (empty until the first insertion). */
  virtual std::vector<Keyframe> activeWindowKeyframes() const = 0;

  /**
   * Descriptor matrix of one keyframe (empty Mat if unknown). May return a
   * shallow cv::Mat header: keyframe descriptors are immutable after
   * insertion, so sharing the buffer across threads is safe and avoids
   * copying the whole Keyframe (keypoints, BoW words) per lookup.
   */
  virtual cv::Mat keyframeDescriptors(size_t keyframe_id) const = 0;

  virtual void addMapPoints(const std::vector<MapPoint> & points) = 0;

  virtual void replaceMapPoints(const std::vector<MapPoint> & points) = 0;

  virtual void setMapPoints(const std::vector<MapPoint> & points) = 0;

  virtual std::vector<MapPoint> allMapPoints() const = 0;

  virtual void updateKeyframePoses(const std::vector<Keyframe> & keyframes) = 0;
};

} // namespace visual_slam::map
