#pragma once

#include <optional>
#include <vector>

#include <Eigen/Dense>
#include <opencv2/core.hpp>

#include "visual_slam/core/keyframe.hpp"
#include "visual_slam/core/types.hpp"

namespace visual_slam::map
{

class MapStore;

/**
 * Loop-closure detection against the keyframe/map-point database.
 *
 * Candidates are past keyframes that are (a) at least `min_keyframe_gap`
 * keyframes older than the query and (b) within `search_radius_m` of the
 * current pose estimate (the radius therefore bounds the drift a loop can
 * recover from). Each candidate is verified by matching the map points it
 * observes against the query keyframe's ORB descriptors and solving
 * PnP-RANSAC on the matches; the PnP pose is drift-free relative to the
 * candidate because the candidate's landmarks and pose carry the same local
 * drift. The accepted result is the optical-frame relative pose
 * T_candidate_optical -> current_optical, ready to become a BetweenFactor.
 */
class LoopDetector
{
public:
  struct Params
  {
    bool enabled{true};
    /** Candidate must be at least this many keyframe ids older than the query. */
    int min_keyframe_gap{50};
    /** Max distance between candidate and current pose estimate (bounds recoverable drift). */
    double search_radius_m{40.0};
    int max_candidates{3};
    int max_descriptor_distance{64};
    // Soft on purpose: a minutes-old revisit has enough appearance change
    // that 0.75 starves genuine matches; PnP consensus is the real arbiter.
    double descriptor_ratio{0.85};
    int min_matches{20};
    double pnp_reprojection_error_px{4.0};
    int pnp_iterations{200};
    int pnp_min_inliers{25};
    double pnp_min_inlier_ratio{0.4};
    /** Reject closures implying a position correction larger than this (likely a false match). */
    double max_correction_m{40.0};
    /** Reject closures implying a rotation correction larger than this. */
    double max_correction_deg{45.0};
    /** Keyframes to skip after an accepted closure before searching again. */
    int cooldown_keyframes{15};

    /** Global relocalization (appearance-only, no pose prior). */
    bool relocalization_enabled{true};
    /** Consensus required to re-adopt a pose with no prior to sanity-check
     *  against; stricter than the loop-closure PnP gate. */
    int reloc_min_inliers{20};
    /** Reject relocalized poses implausibly far from the keyframe whose
     *  landmarks produced them. */
    double reloc_max_distance_from_candidate_m{40.0};
  };

  struct Result
  {
    size_t matched_keyframe_id{0};
    size_t current_keyframe_id{0};
    /** T_matched_optical -> current_optical (relative pose in optical convention). */
    Eigen::Isometry3d relative_pose_optical{Eigen::Isometry3d::Identity()};
    int inliers{0};
    int matches{0};
    double correction_m{0.0};
  };

  explicit LoopDetector(const Params & params);

  /**
   * Runs candidate search + geometric verification for one new keyframe.
   * `current` must already carry its post-local-BA pose (cam-body-to-world).
   */
  std::optional<Result> detect(
    const Keyframe & current, const MapStore & map_db,
    double fx, double fy, double cx, double cy);

  struct RelocalizationResult
  {
    size_t matched_keyframe_id{0};
    /** Recovered pose in the tracking convention (world -> cam-body). */
    Eigen::Isometry3d pose_world_to_cam{Eigen::Isometry3d::Identity()};
    int inliers{0};
    int matches{0};
  };

  /**
   * Global relocalization for a lost tracker: the current frame's ORB
   * descriptors are matched against every map point (no pose prior, unlike
   * detect()), matched points vote for the keyframes observing them, and the
   * top-voted keyframes are verified with PnP-RANSAC. Stateless with respect
   * to the loop-closure cooldown.
   */
  /**
   * `max_candidate_keyframe_id` restricts voting/verification to keyframes
   * with id <= the bound. Needed when the query frame's own features are
   * already in the map (loop detection on a keyframe): without it the query
   * trivially matches itself and its recent neighbors win every vote.
   */
  std::optional<RelocalizationResult> relocalize(
    const std::vector<cv::KeyPoint> & keypoints, const cv::Mat & descriptors,
    const MapStore & map_db,
    double fx, double fy, double cx, double cy,
    std::optional<size_t> max_candidate_keyframe_id = std::nullopt) const;

  /**
   * Appearance-first loop detection, for when the radius search fails: the
   * drifted pose estimate can rank wrong-viewpoint keyframes as "nearest"
   * while the truly co-visible ones sit outside the radius. Candidates come
   * from relocalize()'s keyframe voting instead, then the same gap /
   * correction / cooldown gates as detect() apply.
   */
  std::optional<Result> detectByAppearance(
    const Keyframe & current, const MapStore & map_db,
    double fx, double fy, double cx, double cy);

private:
  Params params_;
  long last_accepted_keyframe_id_{-1000000};
  long last_appearance_attempt_keyframe_id_{-1000000};
};

}  // namespace visual_slam::map
