#pragma once

#include <optional>
#include <vector>

#include "visual_slam/core/pnp.hpp"
#include "visual_slam/interfaces/loop_detector.hpp"

namespace visual_slam
{

/** Descriptor matching against the map points of old keyframes, verified by PnP-RANSAC. */
class PnpLoopDetector final : public ILoopDetector
{
public:
  struct Params
  {
    bool enabled{true};
    /** Candidate must be at least this many keyframe ids older than the query. */
    int min_keyframe_gap{50};
    double search_radius_m{40.0};
    int max_candidates{3};
    int max_descriptor_distance{64};
    double descriptor_ratio{0.85};
    int min_matches{20};
    double pnp_reprojection_error_px{4.0};
    int pnp_iterations{200};
    int pnp_min_inliers{25};
    double pnp_min_inlier_ratio{0.4};
    /** Closures implying a larger correction are rejected as false matches. */
    double max_correction_m{40.0};
    double max_correction_deg{45.0};
    /** Keyframes to skip after an accepted closure. */
    int cooldown_keyframes{15};
    bool relocalization_enabled{true};
    int reloc_min_inliers{20};
    double reloc_max_distance_from_candidate_m{40.0};
  };

  explicit PnpLoopDetector(const Params & params);

  /** Nearby keyframes first; every few keyframes also by appearance, for when drift hides the right candidate. */
  std::optional<LoopClosure> detect(const Keyframe & current, const MapStore & map, const PinholeCamera & camera) override;

  std::optional<Relocalization> relocalize(const Features & features, const MapStore & map, const PinholeCamera & camera) const override;

private:
  std::optional<LoopClosure> detectNearby(const Keyframe & current, const MapStore & map, const PinholeCamera & camera) const;
  std::optional<LoopClosure> detectByAppearance(const Keyframe & current, const MapStore & map, const PinholeCamera & camera) const;

  /** Matches the features against all points, lets them vote for keyframes with id <= max_id, and verifies the top voted ones. */
  std::optional<Relocalization> searchByVotes(const Features & features, const MapStore & map, const PinholeCamera & camera, size_t max_id) const;

  /** Turns a verified camera pose into a closure unless the implied correction is implausible. */
  std::optional<LoopClosure> makeClosure(const Keyframe & current, const KeyframePose & matched, const PnpResult & pnp) const;

  Params params_;
  std::optional<size_t> last_closure_id_;
  std::optional<size_t> last_appearance_id_;
};

}  // namespace visual_slam
