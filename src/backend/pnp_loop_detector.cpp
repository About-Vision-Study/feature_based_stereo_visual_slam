#include "visual_slam/backend/pnp_loop_detector.hpp"

#include <algorithm>
#include <limits>
#include <map>

#include <rclcpp/logging.hpp>

#include "visual_slam/core/matching.hpp"

namespace visual_slam
{

namespace
{

constexpr size_t kAppearanceEveryNKeyframes = 3;

rclcpp::Logger logger()
{
  return rclcpp::get_logger("visual_slam.loop_detector");
}

/** Matches descriptors of `points` to the features; query indices refer to `points`. */
std::vector<cv::DMatch> matchPoints(const std::vector<const MapPoint *> & points, const Features & features, double max_distance, double ratio)
{
  std::vector<const Descriptor *> descriptors;
  for(const MapPoint * point : points)
  {
    descriptors.push_back(&point->descriptor);
  }
  return points.empty() ? std::vector<cv::DMatch>{} : matchDescriptors(descriptorsToMat(descriptors), features.descriptors, max_distance, ratio);
}

/** PnP over the given matches. */
std::optional<PnpResult> solveMatches(const std::vector<const MapPoint *> & points, const Features & features, const std::vector<cv::DMatch> & matches,
                                      const PinholeCamera & camera, const PnpOptions & options)
{
  std::vector<Eigen::Vector3d> positions;
  std::vector<cv::Point2f> pixels;
  for(const auto & match : matches)
  {
    positions.push_back(points[static_cast<size_t>(match.queryIdx)]->position);
    pixels.push_back(features.keypoints[static_cast<size_t>(match.trainIdx)].pt);
  }
  return solvePnp(positions, pixels, camera, options);
}

}  // namespace

PnpLoopDetector::PnpLoopDetector(const Params & params)
: params_(params)
{
  params_.min_keyframe_gap = std::max(1, params_.min_keyframe_gap);
  params_.max_candidates = std::max(1, params_.max_candidates);
  params_.min_matches = std::max(4, params_.min_matches);
  params_.pnp_min_inliers = std::max(4, params_.pnp_min_inliers);
}

std::optional<LoopClosure> PnpLoopDetector::detect(const Keyframe & current, const MapStore & map, const PinholeCamera & camera)
{
  const bool cooling_down = last_closure_id_ && current.id < *last_closure_id_ + static_cast<size_t>(std::max(0, params_.cooldown_keyframes));
  if(!params_.enabled || cooling_down || !camera.valid() || !current.features || current.features->empty() || !isFinite(current.pose) ||
     current.id < static_cast<size_t>(params_.min_keyframe_gap))
  {
    return std::nullopt;
  }

  auto closure = detectNearby(current, map, camera);
  if(!closure && (!last_appearance_id_ || current.id >= *last_appearance_id_ + kAppearanceEveryNKeyframes))
  {
    last_appearance_id_ = current.id;
    closure = detectByAppearance(current, map, camera);
  }
  if(closure)
  {
    last_closure_id_ = current.id;
  }
  return closure;
}

std::optional<LoopClosure> PnpLoopDetector::detectNearby(const Keyframe & current, const MapStore & map, const PinholeCamera & camera) const
{
  const size_t max_id = current.id - static_cast<size_t>(params_.min_keyframe_gap);
  const auto distance = [&](const KeyframePose & keyframe) { return (keyframe.second.translation() - current.pose.translation()).norm(); };
  auto candidates = map.keyframePoses();
  candidates.erase(std::remove_if(candidates.begin(), candidates.end(),
                                  [&](const KeyframePose & keyframe) { return keyframe.first > max_id || distance(keyframe) > params_.search_radius_m; }),
                   candidates.end());
  std::sort(candidates.begin(), candidates.end(), [&](const KeyframePose & a, const KeyframePose & b) { return distance(a) < distance(b); });
  if(candidates.empty())
  {
    return std::nullopt;
  }
  candidates.resize(std::min(candidates.size(), static_cast<size_t>(params_.max_candidates)));

  PnpOptions options;
  options.iterations = params_.pnp_iterations;
  options.reprojection_px = params_.pnp_reprojection_error_px;
  options.min_inliers = static_cast<size_t>(params_.pnp_min_inliers);
  options.min_inlier_ratio = params_.pnp_min_inlier_ratio;
  options.refine = true;

  const auto all_points = map.allMapPoints();
  for(const auto & candidate : candidates)
  {
    std::vector<const MapPoint *> points;
    for(const auto & point : all_points)
    {
      if(point.position.allFinite() && observedByAny(point, {candidate.first}))
      {
        points.push_back(&point);
      }
    }
    const auto matches = matchPoints(points, *current.features, params_.max_descriptor_distance, params_.descriptor_ratio);
    if(matches.size() < static_cast<size_t>(params_.min_matches))
    {
      continue;
    }
    const auto pnp = solveMatches(points, *current.features, matches, camera, options);
    const auto closure = pnp ? makeClosure(current, candidate, *pnp) : std::nullopt;
    if(closure)
    {
      return closure;
    }
  }
  return std::nullopt;
}

std::optional<LoopClosure> PnpLoopDetector::detectByAppearance(const Keyframe & current, const MapStore & map, const PinholeCamera & camera) const
{
  if(!params_.relocalization_enabled)
  {
    return std::nullopt;
  }
  const auto found = searchByVotes(*current.features, map, camera, current.id - static_cast<size_t>(params_.min_keyframe_gap));
  const auto matched_pose = found ? map.keyframePose(found->matched_id) : std::nullopt;
  if(!matched_pose)
  {
    return std::nullopt;
  }
  return makeClosure(current, {found->matched_id, *matched_pose}, {found->world_to_cam, std::vector<int>(found->inliers)});
}

std::optional<LoopClosure> PnpLoopDetector::makeClosure(const Keyframe & current, const KeyframePose & matched, const PnpResult & pnp) const
{
  const Eigen::Isometry3d pose = pnp.world_to_cam.inverse();
  const Eigen::Isometry3d correction = current.pose.inverse() * pose;
  const double correction_m = correction.translation().norm();
  const double correction_deg = rotationAngleDeg(correction.linear());
  if(correction_m > params_.max_correction_m || correction_deg > params_.max_correction_deg)
  {
    RCLCPP_WARN(logger(), "Loop rejected (correction gate): current=%zu matched=%zu correction=%.2fm %.1fdeg inliers=%zu", current.id, matched.first,
                correction_m, correction_deg, pnp.inliers.size());
    return std::nullopt;
  }
  RCLCPP_INFO(logger(), "Loop closure detected: current=%zu matched=%zu inliers=%zu correction=%.2fm %.1fdeg", current.id, matched.first, pnp.inliers.size(),
              correction_m, correction_deg);
  return LoopClosure{matched.first, current.id, matched.second.inverse() * pose, pnp.inliers.size(), correction_m};
}

std::optional<Relocalization> PnpLoopDetector::relocalize(const Features & features, const MapStore & map, const PinholeCamera & camera) const
{
  if(!params_.enabled || !params_.relocalization_enabled || features.empty() || !camera.valid())
  {
    return std::nullopt;
  }
  return searchByVotes(features, map, camera, std::numeric_limits<size_t>::max());
}

std::optional<Relocalization> PnpLoopDetector::searchByVotes(const Features & features, const MapStore & map, const PinholeCamera & camera, size_t max_id) const
{
  const auto all_points = map.allMapPoints();
  std::vector<const MapPoint *> points;
  for(const auto & point : all_points)
  {
    if(point.position.allFinite())
    {
      points.push_back(&point);
    }
  }
  const auto matches = matchPoints(points, features, params_.max_descriptor_distance, params_.descriptor_ratio);

  std::map<size_t, std::vector<cv::DMatch>> votes;
  for(const auto & match : matches)
  {
    for(const auto & observation : points[static_cast<size_t>(match.queryIdx)]->observations)
    {
      if(observation.keyframe_id <= max_id)
      {
        votes[observation.keyframe_id].push_back(match);
      }
    }
  }
  std::vector<std::pair<size_t, size_t>> ranked;
  for(const auto & [id, supporters] : votes)
  {
    if(supporters.size() >= static_cast<size_t>(params_.min_matches))
    {
      ranked.emplace_back(supporters.size(), id);
    }
  }
  std::sort(ranked.rbegin(), ranked.rend());
  ranked.resize(std::min(ranked.size(), static_cast<size_t>(params_.max_candidates)));

  PnpOptions options;
  options.iterations = params_.pnp_iterations;
  options.reprojection_px = params_.pnp_reprojection_error_px;
  options.min_inliers = static_cast<size_t>(std::max(params_.pnp_min_inliers, params_.reloc_min_inliers));
  options.refine = true;
  for(const auto & entry : ranked)
  {
    const size_t id = entry.second;
    const auto pnp = solveMatches(points, features, votes[id], camera, options);
    const auto candidate_pose = map.keyframePose(id);
    if(!pnp || !candidate_pose)
    {
      continue;
    }
    const double distance_m = (pnp->world_to_cam.inverse().translation() - candidate_pose->translation()).norm();
    if(distance_m > params_.reloc_max_distance_from_candidate_m)
    {
      RCLCPP_WARN(logger(), "Appearance match rejected (distance gate): keyframe=%zu distance=%.1fm", id, distance_m);
      continue;
    }
    return Relocalization{id, pnp->world_to_cam, pnp->inliers.size()};
  }
  return std::nullopt;
}

}  // namespace visual_slam
