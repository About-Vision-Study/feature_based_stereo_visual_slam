#include "visual_slam/frontend/pose_tracker.hpp"

#include <algorithm>
#include <cmath>

#include <opencv2/features2d.hpp>
#include <rclcpp/logging.hpp>

#include "visual_slam/core/matching.hpp"
#include "visual_slam/core/pnp.hpp"

namespace visual_slam
{

namespace
{

constexpr int kRecoveryAfterFailures = 5;

rclcpp::Logger logger()
{
  return rclcpp::get_logger("visual_slam.pose_tracker");
}

}  // namespace

size_t PoseTracker::Correspondences::size() const
{
  return points.size();
}

void PoseTracker::Correspondences::keep(const std::vector<int> & indices)
{
  Correspondences kept;
  for(const int index : indices)
  {
    kept.points.push_back(points[static_cast<size_t>(index)]);
    kept.pixels.push_back(pixels[static_cast<size_t>(index)]);
  }
  *this = std::move(kept);
}

PoseTracker::PoseTracker(const Params & params, const IPoseSolver & solver)
: params_(params),
  solver_(solver)
{
  params_.min_correspondences = std::max(6, params_.min_correspondences);
  params_.coarse.spatial_gate_m = std::max(1e-6, params_.coarse.spatial_gate_m);
  params_.coarse.minimum_correspondences = std::max(3, params_.coarse.minimum_correspondences);
  params_.coarse.minimum_inliers = std::max(3, params_.coarse.minimum_inliers);
}

TrackResult PoseTracker::track(const Features & features, const std::vector<StereoPoint> & stereo_points, const Eigen::Isometry3d & prior,
                               const std::optional<RotationPrior> & rotation_prior, const MapStore & map, const PinholeCamera & camera)
{
  const std::vector<MapPoint> map_points = map.activeMapPoints();
  const Context context{features, stereo_points, map_points, prior, rotation_prior, camera};

  TrackResult result;
  result.pose = prior;
  result.accepted = trackCoarse(context, result) || trackByProjection(context, result) || trackFrameToFrame(context, result);
  consecutive_failures_ = result.accepted ? 0 : consecutive_failures_ + 1;

  // A single miss, or a map that is still bootstrapping, may seed frame-to-frame VO from the prior.
  const bool trust_pose = result.accepted || consecutive_failures_ <= 1 || map.keyframeCount() <= 2;
  updateReference(trust_pose ? stereo_points : std::vector<StereoPoint>{}, result.pose);
  return result;
}

bool PoseTracker::trackCoarse(const Context & context, TrackResult & result) const
{
  if(!params_.coarse.enabled)
  {
    return false;
  }
  Correspondences correspondences;
  const auto pairs = matchStereoPoints(context, correspondences);
  if(pairs.size() < static_cast<size_t>(params_.coarse.minimum_correspondences))
  {
    return false;
  }
  result.correspondences = static_cast<int>(pairs.size());

  const auto aligned = alignCoarse(context.prior, pairs);
  const auto refined = aligned ? refine(context, *aligned, correspondences) : std::nullopt;
  if(!refined)
  {
    return false;
  }
  result.pose = *refined;
  result.stage = "coarse_3d_motion_only_ba";
  return true;
}

bool PoseTracker::trackByProjection(const Context & context, TrackResult & result) const
{
  // Recovery: widen the association gate, but demand a RANSAC consensus in return.
  const bool recovery = consecutive_failures_ >= kRecoveryAfterFailures;
  Correspondences correspondences = matchByProjection(context, recovery ? 3.0 : 1.0);
  if(correspondences.size() < static_cast<size_t>(params_.min_correspondences))
  {
    result.stage = "not_enough_submap_matches";
    result.correspondences = 0;
    return false;
  }

  PnpOptions options;
  options.min_inliers = static_cast<size_t>(recovery ? 12 : params_.min_correspondences);
  options.min_inlier_ratio = 0.35;
  const auto pnp = solvePnp(correspondences.points, correspondences.pixels, context.camera, options);
  if(pnp)
  {
    correspondences.keep(pnp->inliers);
  }
  std::optional<Eigen::Isometry3d> refined;
  if(pnp || !recovery)
  {
    refined = refine(context, pnp ? pnp->world_to_cam : context.prior, correspondences, recovery && correspondences.size() >= 20);
  }
  if(!refined)
  {
    result.stage = recovery && !pnp ? "recovery_pnp_failed" : "submap_pnp_failed";
    result.correspondences = static_cast<int>(correspondences.size());
    return false;
  }
  result.pose = *refined;
  result.stage = "submap_motion_only_ba";
  return true;
}

bool PoseTracker::trackFrameToFrame(const Context & context, TrackResult & result) const
{
  PnpOptions options;
  options.min_inliers = 25;
  options.min_inlier_ratio = 0.4;
  if(reference_points_.empty())
  {
    return false;
  }

  Correspondences correspondences;
  for(const auto & match : matchDescriptors(reference_descriptors_, context.features.descriptors, 60.0, 0.75))
  {
    correspondences.points.push_back(reference_points_[static_cast<size_t>(match.queryIdx)]);
    correspondences.pixels.push_back(context.features.keypoints[static_cast<size_t>(match.trainIdx)].pt);
  }
  const auto pnp = solvePnp(correspondences.points, correspondences.pixels, context.camera, options);
  if(!pnp)
  {
    return false;
  }
  correspondences.keep(pnp->inliers);
  const auto refined = refine(context, pnp->world_to_cam, correspondences);
  if(!refined)
  {
    return false;
  }
  result.pose = *refined;
  result.stage = "frame_to_frame_vo";
  return true;
}

std::vector<PointPair> PoseTracker::matchStereoPoints(const Context & context, Correspondences & correspondences) const
{
  struct Candidate
  {
    size_t stereo_index;
    BestMatch match;
  };
  const auto & coarse = params_.coarse;
  const Eigen::Isometry3d cam_to_world = context.prior.inverse();
  const double gate_sq = coarse.spatial_gate_m * coarse.spatial_gate_m;

  std::vector<Candidate> candidates;
  for(size_t i = 0; i < context.stereo_points.size(); ++i)
  {
    const Eigen::Vector3d predicted = cam_to_world * context.stereo_points[i].position;
    BestMatch best;
    for(size_t j = 0; j < context.map_points.size(); ++j)
    {
      const double distance_sq = (predicted - context.map_points[j].position).squaredNorm();
      if(!(distance_sq <= gate_sq))
      {
        continue;
      }
      const int descriptor_distance = hammingDistance(context.stereo_points[i].descriptor, context.map_points[j].descriptor);
      if(descriptor_distance <= coarse.max_descriptor_distance)
      {
        best.offer(j, descriptor_distance, descriptor_distance + 20.0 * std::sqrt(distance_sq) / coarse.spatial_gate_m);
      }
    }
    if(best.passesRatio(coarse.descriptor_ratio))
    {
      candidates.push_back({i, best});
    }
  }
  std::sort(candidates.begin(), candidates.end(), [](const Candidate & a, const Candidate & b) { return a.match.score < b.match.score; });

  std::vector<PointPair> pairs;
  std::vector<bool> used(context.map_points.size(), false);
  for(const auto & candidate : candidates)
  {
    if(used[candidate.match.index])
    {
      continue;
    }
    used[candidate.match.index] = true;
    const StereoPoint & stereo_point = context.stereo_points[candidate.stereo_index];
    const Eigen::Vector3d & world = context.map_points[candidate.match.index].position;
    pairs.push_back({stereo_point.position, world, coarse.noise_sigma_m * depthSigmaScale(stereo_point.position.x())});
    correspondences.points.push_back(world);
    correspondences.pixels.push_back(stereo_point.left_pixel);
  }
  return pairs;
}

PoseTracker::Correspondences PoseTracker::matchByProjection(const Context & context, double gate_scale) const
{
  constexpr double kGatePx = 50.0;
  constexpr float kMaxDescriptorDistance = 70.0F;
  constexpr double kDescriptorRatio = 0.85;
  constexpr int kNeighbors = 8;

  Correspondences correspondences;
  if(context.features.empty() || context.map_points.empty())
  {
    return correspondences;
  }
  std::vector<const Descriptor *> descriptors;
  for(const auto & point : context.map_points)
  {
    descriptors.push_back(&point.descriptor);
  }
  std::vector<std::vector<cv::DMatch>> knn_matches;
  cv::BFMatcher(cv::NORM_HAMMING).knnMatch(descriptorsToMat(descriptors), context.features.descriptors, knn_matches, kNeighbors);

  struct Candidate
  {
    size_t point_index;
    BestMatch match;
  };
  std::vector<Candidate> candidates;
  for(size_t i = 0; i < knn_matches.size(); ++i)
  {
    const auto projected = context.camera.project(context.prior * context.map_points[i].position);
    if(!projected)
    {
      continue;
    }
    BestMatch best;
    for(const auto & match : knn_matches[i])
    {
      const cv::Point2f & pixel = context.features.keypoints[static_cast<size_t>(match.trainIdx)].pt;
      const double distance_px = (*projected - Eigen::Vector2d(pixel.x, pixel.y)).norm();
      if(match.distance <= kMaxDescriptorDistance && distance_px <= kGatePx * gate_scale)
      {
        best.offer(static_cast<size_t>(match.trainIdx), static_cast<int>(match.distance), match.distance + 0.25 * distance_px);
      }
    }
    if(best.passesRatio(kDescriptorRatio))
    {
      candidates.push_back({i, best});
    }
  }
  std::sort(candidates.begin(), candidates.end(), [](const Candidate & a, const Candidate & b) { return a.match.score < b.match.score; });

  const size_t max_correspondences = static_cast<size_t>(std::max(params_.min_feature_count, params_.min_correspondences * 4));
  std::vector<bool> used(context.features.keypoints.size(), false);
  for(const auto & candidate : candidates)
  {
    if(used[candidate.match.index])
    {
      continue;
    }
    used[candidate.match.index] = true;
    correspondences.points.push_back(context.map_points[candidate.point_index].position);
    correspondences.pixels.push_back(context.features.keypoints[candidate.match.index].pt);
    if(correspondences.size() >= max_correspondences)
    {
      break;
    }
  }
  return correspondences;
}

std::optional<Eigen::Isometry3d> PoseTracker::alignCoarse(const Eigen::Isometry3d & prior, const std::vector<PointPair> & pairs) const
{
  const auto & coarse = params_.coarse;
  const auto first_pose = solver_.alignPoints(prior, pairs);
  if(!first_pose)
  {
    return std::nullopt;
  }

  // Residual in units of the depth-dependent sigma scale, so far points are gated by their own uncertainty.
  const auto scaled_residual = [this](const Eigen::Isometry3d & pose, const PointPair & pair) {
    return (pose.inverse() * pair.camera - pair.world).norm() / depthSigmaScale(pair.camera.x());
  };
  std::vector<PointPair> inliers;
  std::copy_if(pairs.begin(), pairs.end(), std::back_inserter(inliers),
               [&](const PointPair & pair) { return scaled_residual(*first_pose, pair) <= coarse.inlier_residual_m; });
  if(inliers.size() < static_cast<size_t>(coarse.minimum_inliers) || inliers.size() < coarse.minimum_inlier_ratio * static_cast<double>(pairs.size()))
  {
    RCLCPP_DEBUG(logger(), "Coarse alignment rejected: inliers=%zu of %zu", inliers.size(), pairs.size());
    return std::nullopt;
  }

  const auto pose = solver_.alignPoints(*first_pose, inliers);
  if(!pose)
  {
    return std::nullopt;
  }
  double mean_residual = 0.0;
  for(const auto & pair : inliers)
  {
    mean_residual += scaled_residual(*pose, pair) / static_cast<double>(inliers.size());
  }
  if(mean_residual > coarse.maximum_mean_residual_m || !plausibleIncrement(*pose, prior))
  {
    RCLCPP_DEBUG(logger(), "Coarse alignment rejected: mean_residual=%.3f inliers=%zu", mean_residual, inliers.size());
    return std::nullopt;
  }
  return pose;
}

std::optional<Eigen::Isometry3d> PoseTracker::refine(const Context & context, const Eigen::Isometry3d & initial, const Correspondences & correspondences,
                                                     bool allow_large_increment) const
{
  constexpr double kInlierRadiusPx = 10.0;
  constexpr size_t kMinInliers = 6;
  if(correspondences.size() < kMinInliers)
  {
    return std::nullopt;
  }
  const auto pose = solver_.refineReprojection(initial, correspondences.points, correspondences.pixels, context.camera, context.rotation_prior);
  if(!pose || (!allow_large_increment && !plausibleIncrement(*pose, initial)))
  {
    RCLCPP_DEBUG(logger(), "Motion-only BA rejected: correspondences=%zu solved=%d", correspondences.size(), pose.has_value());
    return std::nullopt;
  }

  size_t inliers = 0;
  for(size_t i = 0; i < correspondences.size(); ++i)
  {
    const auto projected = context.camera.project(*pose * correspondences.points[i]);
    const cv::Point2f & pixel = correspondences.pixels[i];
    inliers += projected && (*projected - Eigen::Vector2d(pixel.x, pixel.y)).norm() <= kInlierRadiusPx;
  }
  if(inliers < kMinInliers || 2 * inliers < correspondences.size())
  {
    RCLCPP_DEBUG(logger(), "Motion-only BA rejected: inliers=%zu of %zu", inliers, correspondences.size());
    return std::nullopt;
  }
  return pose;
}

double PoseTracker::depthSigmaScale(double depth_m) const
{
  if(params_.coarse.depth_uncertainty_ref_m <= 1e-6)
  {
    return 1.0;
  }
  const double ratio = std::max(0.1, depth_m) / params_.coarse.depth_uncertainty_ref_m;
  return 1.0 + ratio * ratio;
}

bool PoseTracker::plausibleIncrement(const Eigen::Isometry3d & pose, const Eigen::Isometry3d & reference) const
{
  const Eigen::Isometry3d increment = pose * reference.inverse();
  return increment.translation().norm() <= params_.coarse.maximum_translation_increment_m &&
         rotationAngleDeg(increment.linear()) <= params_.coarse.maximum_rotation_increment_deg;
}

void PoseTracker::updateReference(const std::vector<StereoPoint> & stereo_points, const Eigen::Isometry3d & pose)
{
  constexpr size_t kMinReferencePoints = 30;
  reference_points_.clear();
  if(stereo_points.size() < kMinReferencePoints || !isFinite(pose))
  {
    return;
  }
  const Eigen::Isometry3d cam_to_world = pose.inverse();
  std::vector<const Descriptor *> descriptors;
  for(const auto & point : stereo_points)
  {
    reference_points_.push_back(cam_to_world * point.position);
    descriptors.push_back(&point.descriptor);
  }
  reference_descriptors_ = descriptorsToMat(descriptors);
}

}  // namespace visual_slam
