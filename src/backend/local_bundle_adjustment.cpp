#include "visual_slam/backend/local_bundle_adjustment.hpp"

#include <algorithm>
#include <cmath>
#include <map>
#include <unordered_map>

#include <rclcpp/logging.hpp>

#include "visual_slam/backend/submap.hpp"

namespace visual_slam
{

namespace
{

rclcpp::Logger logger()
{
  return rclcpp::get_logger("visual_slam.local_ba");
}

}  // namespace

LocalBundleAdjustment::LocalBundleAdjustment(const Params & params, const IBundleAdjuster & adjuster)
: params_(params),
  adjuster_(adjuster)
{}

bool LocalBundleAdjustment::run(MapStore & map, const std::vector<size_t> & window, const PinholeCamera & camera) const
{
  if(!params_.enabled || window.size() < 2 || !camera.valid())
  {
    return false;
  }
  const std::unordered_set<size_t> window_ids(window.begin(), window.end());
  std::vector<MapPoint> points = map.allMapPoints();
  points.erase(std::remove_if(points.begin(), points.end(), [&](const MapPoint & point) { return !observedByAny(point, window_ids); }), points.end());

  BundleProblem problem = buildProblem(map, points, window_ids, camera);
  if(problem.landmarks.size() < static_cast<size_t>(params_.min_landmarks) || problem.poses.size() < 2)
  {
    return false;
  }
  const auto summary = adjuster_.solve(problem);
  if(!summary || summary->final_cost > summary->initial_cost)
  {
    RCLCPP_WARN(logger(), "Local BA rejected: solved=%d", summary.has_value());
    return false;
  }

  std::vector<KeyframePose> poses;
  for(const auto & pose : problem.poses)
  {
    if(!pose.fixed)
    {
      poses.emplace_back(pose.keyframe_id, pose.pose);
    }
  }
  map.updateKeyframePoses(poses);
  size_t removed = 0;
  map.replaceMapPoints(applyResult(problem, points, map, removed));

  const auto free_landmarks = std::count_if(problem.landmarks.begin(), problem.landmarks.end(), [](const auto & landmark) { return !landmark.fixed; });
  RCLCPP_INFO(logger(), "Local %s BA: poses=%zu free_poses=%zu landmarks=%zu free_landmarks=%zu factors=%zu removed_obs=%zu error=%.3f->%.3f",
              params_.optimize_landmarks ? "full" : "pose-only", problem.poses.size(), poses.size(), problem.landmarks.size(),
              static_cast<size_t>(free_landmarks), problem.observations.size(), removed, summary->initial_cost, summary->final_cost);
  return true;
}

std::vector<size_t> LocalBundleAdjustment::selectBoundary(const std::vector<MapPoint> & points, const std::unordered_set<size_t> & window) const
{
  if(!params_.optimize_landmarks || params_.boundary_max_keyframes <= 0)
  {
    return {};
  }
  std::map<size_t, int> shared_points;
  for(const auto & point : points)
  {
    for(const auto & observation : point.observations)
    {
      shared_points[observation.keyframe_id] += window.count(observation.keyframe_id) == 0;
    }
  }
  std::vector<std::pair<int, size_t>> ranked;
  for(const auto & [id, count] : shared_points)
  {
    if(count >= std::max(1, params_.boundary_min_shared_points))
    {
      ranked.emplace_back(count, id);
    }
  }
  std::sort(ranked.rbegin(), ranked.rend());
  ranked.resize(std::min(ranked.size(), static_cast<size_t>(params_.boundary_max_keyframes)));

  std::vector<size_t> boundary;
  for(const auto & entry : ranked)
  {
    boundary.push_back(entry.second);
  }
  return boundary;
}

BundleProblem LocalBundleAdjustment::buildProblem(const MapStore & map, const std::vector<MapPoint> & points, const std::unordered_set<size_t> & window,
                                                  const PinholeCamera & camera) const
{
  BundleProblem problem;
  problem.camera = camera;
  problem.reprojection_sigma_px = params_.reprojection_sigma_px;
  problem.huber_k = params_.huber_k;
  problem.landmark_prior_sigma_m = params_.landmark_prior_sigma_m;
  problem.max_iterations = params_.max_iterations;

  const auto boundary = selectBoundary(points, window);
  std::unordered_map<size_t, BundleProblem::Pose> candidates;
  for(const auto & [id, pose] : map.keyframePoses())
  {
    const bool is_boundary = std::find(boundary.begin(), boundary.end(), id) != boundary.end();
    if(is_boundary || window.count(id) > 0)
    {
      candidates.emplace(id, BundleProblem::Pose{id, pose, is_boundary});
    }
  }

  // Poses enter the problem with their first usable observation, so none is left unconstrained.
  std::unordered_map<size_t, size_t> pose_index_by_id;
  for(const auto & point : points)
  {
    std::vector<const Observation *> observations;
    bool near = params_.max_optimized_landmark_depth_m <= 0.0;
    for(const auto & observation : point.observations)
    {
      const auto it = candidates.find(observation.keyframe_id);
      if(it != candidates.end())
      {
        observations.push_back(&observation);
        near = near || (point.position - it->second.pose.translation()).norm() <= params_.max_optimized_landmark_depth_m;
      }
    }
    if(observations.size() < kMinObservations || !point.position.allFinite())
    {
      continue;
    }
    for(const Observation * observation : observations)
    {
      const auto [it, inserted] = pose_index_by_id.emplace(observation->keyframe_id, problem.poses.size());
      if(inserted)
      {
        problem.poses.push_back(candidates.at(observation->keyframe_id));
      }
      problem.observations.push_back({it->second, problem.landmarks.size(), {observation->pixel.x, observation->pixel.y}});
    }
    problem.landmarks.push_back({point.id, point.position, !(params_.optimize_landmarks && near)});
  }
  fixGauge(problem);
  return problem;
}

void LocalBundleAdjustment::fixGauge(BundleProblem & problem) const
{
  const long required = params_.optimize_landmarks ? 2 : 1;
  std::vector<BundleProblem::Pose *> free_poses;
  for(auto & pose : problem.poses)
  {
    if(!pose.fixed)
    {
      free_poses.push_back(&pose);
    }
  }
  std::sort(free_poses.begin(), free_poses.end(), [](const auto * a, const auto * b) { return a->keyframe_id < b->keyframe_id; });
  const long already_fixed = static_cast<long>(problem.poses.size() - free_poses.size());
  for(long i = 0; i < std::min<long>(required - already_fixed, static_cast<long>(free_poses.size())); ++i)
  {
    free_poses[static_cast<size_t>(i)]->fixed = true;
  }
}

std::vector<MapPoint> LocalBundleAdjustment::applyResult(const BundleProblem & problem, const std::vector<MapPoint> & points, const MapStore & map,
                                                         size_t & removed) const
{
  std::unordered_map<size_t, Eigen::Isometry3d> world_to_cam;
  for(const auto & pose : problem.poses)
  {
    world_to_cam.emplace(pose.keyframe_id, pose.pose.inverse());
  }
  const double max_error_px = std::sqrt(std::max(0.0, params_.outlier_chi2_threshold)) * params_.reprojection_sigma_px;
  const auto is_outlier = [&](const Eigen::Vector3d & position, const Observation & observation) {
    const auto pose = world_to_cam.find(observation.keyframe_id);
    if(max_error_px <= 0.0 || pose == world_to_cam.end())
    {
      return false;
    }
    const auto projected = problem.camera.project(pose->second * position);
    return !projected || (*projected - Eigen::Vector2d(observation.pixel.x, observation.pixel.y)).norm() > max_error_px;
  };

  std::vector<MapPoint> changed;
  size_t point_index = 0;
  for(const auto & landmark : problem.landmarks)
  {
    // Landmarks were created in point order, so one forward scan finds each source point.
    while(points[point_index].id != landmark.point_id)
    {
      ++point_index;
    }
    MapPoint point = points[point_index];
    point.position = landmark.position;
    const size_t before = point.observations.size();
    point.observations.erase(std::remove_if(point.observations.begin(), point.observations.end(),
                                            [&](const Observation & observation) { return is_outlier(point.position, observation); }),
                             point.observations.end());
    const size_t dropped = before - point.observations.size();
    if(dropped > 0)
    {
      refreshDescriptor(point, map);
      removed += dropped;
    }
    if(dropped > 0 || !landmark.fixed)
    {
      changed.push_back(std::move(point));
    }
  }
  return changed;
}

}  // namespace visual_slam
