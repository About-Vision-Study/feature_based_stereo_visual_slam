#include "visual_slam/backend/pnp_loop_detector.hpp"

#include <algorithm>
#include <iterator>
#include <map>
#include <numeric>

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

/** Descriptor rows of the features with the strongest response. */
cv::Mat strongestDescriptors(const Features & features, size_t count)
{
  std::vector<int> order(features.keypoints.size());
  std::iota(order.begin(), order.end(), 0);
  count = std::min(count, order.size());
  std::partial_sort(order.begin(), order.begin() + static_cast<long>(count), order.end(),
                    [&](int a, int b) { return features.keypoints[static_cast<size_t>(a)].response > features.keypoints[static_cast<size_t>(b)].response; });
  cv::Mat descriptors(0, features.descriptors.cols, features.descriptors.type());
  for(size_t i = 0; i < count; ++i)
  {
    descriptors.push_back(features.descriptors.row(order[i]));
  }
  return descriptors;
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

std::optional<LoopClosure> PnpLoopDetector::detect(const Keyframe & current, const MapStore & map, const CameraRig & rig, bool caught_up)
{
  const bool cooling_down = last_closure_id_ && current.id < *last_closure_id_ + static_cast<size_t>(std::max(0, params_.cooldown_keyframes));
  if(!params_.enabled || cooling_down || !current.features || !isFinite(current.pose) || current.id < static_cast<size_t>(params_.min_keyframe_gap))
  {
    return std::nullopt;
  }

  auto closure = detectNearby(current, map, rig);
  if(!closure && caught_up && (!last_appearance_id_ || current.id >= *last_appearance_id_ + kAppearanceEveryNKeyframes))
  {
    last_appearance_id_ = current.id;
    closure = detectByAppearance(current, map, rig);
  }
  if(closure)
  {
    last_closure_id_ = current.id;
  }
  return closure;
}

std::optional<LoopClosure> PnpLoopDetector::detectNearby(const Keyframe & current, const MapStore & map, const CameraRig & rig) const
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

  for(const auto & candidate : candidates)
  {
    const auto pnp = locate(current, candidate.first, map, rig, options);
    const auto closure = pnp ? makeClosure(current, candidate, *pnp) : std::nullopt;
    if(closure)
    {
      return closure;
    }
  }
  return std::nullopt;
}

std::optional<PnpResult> PnpLoopDetector::locate(const Keyframe & current, size_t candidate_id, const MapStore & map, const CameraRig & rig,
                                                 const PnpOptions & options) const
{
  const auto points = map.mapPointsOf(candidate_id);
  std::vector<const Descriptor *> descriptors;
  std::transform(points.begin(), points.end(), std::back_inserter(descriptors), [](const MapPoint & point) { return &point.descriptor; });
  const cv::Mat point_descriptors = descriptorsToMat(descriptors);

  std::optional<PnpResult> best;
  for(size_t view = 0; view < current.features->size(); ++view)
  {
    const Features & features = (*current.features)[view];
    const auto matches = matchDescriptors(point_descriptors, features.descriptors, params_.max_descriptor_distance, params_.descriptor_ratio);
    if(matches.size() < static_cast<size_t>(params_.min_matches))
    {
      continue;
    }
    std::vector<Eigen::Vector3d> positions;
    std::vector<cv::Point2f> pixels;
    for(const auto & match : matches)
    {
      positions.push_back(points[static_cast<size_t>(match.queryIdx)].position);
      pixels.push_back(features.keypoints[static_cast<size_t>(match.trainIdx)].pt);
    }
    auto pnp = solvePnp(positions, pixels, rig[view].stereo.left, options);
    if(pnp && (!best || pnp->inliers.size() > best->inliers.size()))
    {
      pnp->world_to_cam = rig[view].from_body.inverse() * pnp->world_to_cam;
      best = std::move(pnp);
    }
  }
  return best;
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

std::optional<LoopClosure> PnpLoopDetector::detectByAppearance(const Keyframe & current, const MapStore & map, const CameraRig & rig)
{
  constexpr size_t kVotingFeatures = 500;
  constexpr size_t kMinVotes = 8;
  if(!params_.appearance_enabled)
  {
    return std::nullopt;
  }
  const Features & features = (*current.features)[searches_++ % current.features->size()];
  const size_t max_id = current.id - static_cast<size_t>(params_.min_keyframe_gap);
  std::map<size_t, size_t> votes;
  for(const auto & match :
      matchDescriptors(map.mapPointDescriptors(), strongestDescriptors(features, kVotingFeatures), params_.max_descriptor_distance, params_.descriptor_ratio))
  {
    for(const size_t id : map.observersOf(static_cast<size_t>(match.queryIdx)))
    {
      if(id <= max_id)
      {
        ++votes[id];
      }
    }
  }
  std::vector<std::pair<size_t, size_t>> ranked;
  for(const auto & [id, count] : votes)
  {
    if(count >= kMinVotes)
    {
      ranked.emplace_back(count, id);
    }
  }
  std::sort(ranked.rbegin(), ranked.rend());
  ranked.resize(std::min(ranked.size(), static_cast<size_t>(params_.max_candidates)));

  PnpOptions options;
  options.iterations = params_.pnp_iterations;
  options.reprojection_px = params_.pnp_reprojection_error_px;
  options.min_inliers = static_cast<size_t>(std::max(params_.pnp_min_inliers, params_.appearance_min_inliers));
  options.refine = true;
  for(const auto & entry : ranked)
  {
    const size_t id = entry.second;
    const auto pnp = locate(current, id, map, rig, options);
    const auto candidate_pose = map.keyframePose(id);
    if(!pnp || !candidate_pose)
    {
      continue;
    }
    const double distance_m = (pnp->world_to_cam.inverse().translation() - candidate_pose->translation()).norm();
    if(distance_m > params_.appearance_max_distance_from_candidate_m)
    {
      RCLCPP_WARN(logger(), "Appearance match rejected (distance gate): keyframe=%zu distance=%.1fm", id, distance_m);
      continue;
    }
    const auto closure = makeClosure(current, {id, *candidate_pose}, *pnp);
    if(closure)
    {
      return closure;
    }
  }
  return std::nullopt;
}

}  // namespace visual_slam
