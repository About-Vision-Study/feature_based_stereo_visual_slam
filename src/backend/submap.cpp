#include "visual_slam/backend/submap.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <exception>
#include <limits>
#include <memory>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#include <gtsam/geometry/Cal3_S2.h>
#include <gtsam/geometry/Pose3.h>
#include <gtsam/inference/Symbol.h>
#include <gtsam/nonlinear/LevenbergMarquardtOptimizer.h>
#include <gtsam/nonlinear/NonlinearFactorGraph.h>
#include <gtsam/nonlinear/Values.h>
#include <gtsam/base/make_shared.h>
#include <gtsam/slam/PriorFactor.h>
#include <gtsam/slam/ProjectionFactor.h>

#include "visual_slam/core/map_store.hpp"
#include "visual_slam/core/feature_utils.hpp"
#include "visual_slam/core/gtsam_utils.hpp"

namespace visual_slam::util::submap
{

struct BundleAdjustmentObservation
{
  size_t keyframe_index{0};
  size_t map_point_index{0};
  cv::Point2f pixel;
};

inline rclcpp::Logger logger()
{
  return rclcpp::get_logger("visual_slam.submap");
}

inline std::vector<BundleAdjustmentObservation>
buildObservations(
  const std::vector<map::Keyframe> & keyframes,
  const std::vector<map::MapPoint> & map_points)
{
  std::vector<BundleAdjustmentObservation> observations;
  if (map_points.empty()) {
    return observations;
  }

  std::unordered_map<size_t, size_t> keyframe_indices;
  keyframe_indices.reserve(keyframes.size());
  for (size_t keyframe_index = 0; keyframe_index < keyframes.size();
    ++keyframe_index)
  {
    keyframe_indices.emplace(keyframes[keyframe_index].id, keyframe_index);
  }

  for (size_t map_point_index = 0; map_point_index < map_points.size();
    ++map_point_index)
  {
    for (const auto & observation : map_points[map_point_index].observations) {
      const auto keyframe_it = keyframe_indices.find(observation.keyframe_id);
      if (keyframe_it == keyframe_indices.end()) {
        continue;
      }
      observations.push_back(
        BundleAdjustmentObservation{
          keyframe_it->second, map_point_index, observation.pixel});
    }
  }
  return observations;
}

/**
 * Uniform-cell spatial index over a frame's keypoints. Lets map-point
 * projection search restrict descriptor matching to keypoints near the
 * projected pixel instead of brute-forcing the whole frame.
 */
class PixelGrid
{
public:
  explicit PixelGrid(
    const std::vector<cv::KeyPoint> & keypoints,
    float cell_size_px = 30.0F)
  : cell_size_px_(std::max(1.0F, cell_size_px))
  {
    cells_.reserve(keypoints.size());
    for (size_t i = 0; i < keypoints.size(); ++i) {
      cells_[cellKey(keypoints[i].pt)].push_back(i);
    }
  }

  std::vector<size_t> queryRadius(const cv::Point2f & center, float radius) const
  {
    std::vector<size_t> candidates;
    const int min_cx = cellIndex(center.x - radius);
    const int max_cx = cellIndex(center.x + radius);
    const int min_cy = cellIndex(center.y - radius);
    const int max_cy = cellIndex(center.y + radius);
    for (int cy = min_cy; cy <= max_cy; ++cy) {
      for (int cx = min_cx; cx <= max_cx; ++cx) {
        const auto it = cells_.find(cellKeyFromIndices(cx, cy));
        if (it == cells_.end()) {
          continue;
        }
        candidates.insert(candidates.end(), it->second.begin(), it->second.end());
      }
    }
    return candidates;
  }

private:
  int cellIndex(float value) const
  {
    return static_cast<int>(std::floor(value / cell_size_px_));
  }

  static int64_t cellKeyFromIndices(int cx, int cy)
  {
    return (static_cast<int64_t>(cx) << 32) ^ static_cast<uint32_t>(cy);
  }

  int64_t cellKey(const cv::Point2f & pt) const
  {
    return cellKeyFromIndices(cellIndex(pt.x), cellIndex(pt.y));
  }

  float cell_size_px_;
  std::unordered_map<int64_t, std::vector<size_t>> cells_;
};

} // namespace visual_slam::util::submap

namespace visual_slam::map
{

namespace
{

Eigen::Vector3d mapToOptical(const Eigen::Vector3d & point_map_frame)
{
  return Eigen::Vector3d(
    -point_map_frame.y(), -point_map_frame.z(),
    point_map_frame.x());
}

bool projectMapPointToPixel(
  const MapPoint & point, const Eigen::Isometry3d & pose_world_to_camera,
  const cv::Mat & projection, const cv::Size & image_size, cv::Point2f & pixel)
{
  if (
    projection.empty() || projection.rows != 3 || projection.cols != 4 ||
    projection.type() != CV_64F || image_size.empty())
  {
    return false;
  }

  const Eigen::Vector3d point_camera_body =
    pose_world_to_camera * point.position;
  const Eigen::Vector3d point_camera_optical = mapToOptical(point_camera_body);
  if (!point_camera_optical.allFinite() || point_camera_optical.z() <= 1e-6) {
    return false;
  }

  const double fx = projection.at<double>(0, 0);
  const double fy = projection.at<double>(1, 1);
  const double cx = projection.at<double>(0, 2);
  const double cy = projection.at<double>(1, 2);
  const double u = fx * point_camera_optical.x() / point_camera_optical.z() + cx;
  const double v = fy * point_camera_optical.y() / point_camera_optical.z() + cy;
  if (
    !std::isfinite(u) || !std::isfinite(v) || u < 0.0 || v < 0.0 ||
    u >= image_size.width || v >= image_size.height)
  {
    return false;
  }

  pixel = cv::Point2f(static_cast<float>(u), static_cast<float>(v));
  return true;
}

bool finitePose(const gtsam::Pose3 & pose)
{
  const Eigen::Matrix4d matrix = pose.matrix();
  return matrix.allFinite();
}

int descriptorHammingDistance(
  const std::array<uint8_t, 32> & lhs,
  const std::array<uint8_t, 32> & rhs)
{
  int distance = 0;
  for (size_t i = 0; i < lhs.size(); ++i) {
    distance += __builtin_popcount(static_cast<unsigned>(lhs[i] ^ rhs[i]));
  }
  return distance;
}

/**
 * Lazily fetches keyframe descriptor matrices from the map DB, one lock per
 * keyframe instead of one per observation.
 */
class KeyframeDescriptorCache
{
public:
  explicit KeyframeDescriptorCache(const MapStore & map_db)
  : map_db_(map_db) {}

  const cv::Mat & get(size_t keyframe_id)
  {
    auto it = descriptors_by_id_.find(keyframe_id);
    if (it == descriptors_by_id_.end()) {
      it = descriptors_by_id_
        .emplace(keyframe_id, map_db_.keyframeDescriptors(keyframe_id))
        .first;
    }
    return it->second;
  }

private:
  const MapStore & map_db_;
  std::unordered_map<size_t, cv::Mat> descriptors_by_id_;
};

/**
 * ORB-SLAM-style representative descriptor: among all descriptors this point
 * was observed with, keep the one with minimal median Hamming distance to the
 * others. All matching runs against MapPoint::descriptor, so leaving it
 * pinned to the first-ever observation makes matches decay as the viewpoint
 * drifts away from the source keyframe. Returns true if the descriptor
 * changed.
 */
bool refreshRepresentativeDescriptor(
  MapPoint & point, KeyframeDescriptorCache & descriptor_cache)
{
  if (point.observations.size() < 2) {
    return false;
  }

  std::vector<std::array<uint8_t, 32>> observed_descriptors;
  observed_descriptors.reserve(point.observations.size());
  for (const auto & observation : point.observations) {
    const cv::Mat & keyframe_descriptors =
      descriptor_cache.get(observation.keyframe_id);
    if (keyframe_descriptors.empty() || keyframe_descriptors.type() != CV_8U ||
      observation.feature_index >=
      static_cast<size_t>(keyframe_descriptors.rows))
    {
      continue;
    }
    observed_descriptors.push_back(
      util::feature::descriptorFromRow(
        keyframe_descriptors, static_cast<int>(observation.feature_index)));
  }
  if (observed_descriptors.size() < 2) {
    return false;
  }

  size_t best_index = 0;
  int best_median = std::numeric_limits<int>::max();
  std::vector<int> distances;
  for (size_t i = 0; i < observed_descriptors.size(); ++i) {
    distances.clear();
    distances.reserve(observed_descriptors.size() - 1);
    for (size_t j = 0; j < observed_descriptors.size(); ++j) {
      if (j != i) {
        distances.push_back(
          descriptorHammingDistance(
            observed_descriptors[i], observed_descriptors[j]));
      }
    }
    std::nth_element(
      distances.begin(),
      distances.begin() + static_cast<long>(distances.size() / 2),
      distances.end());
    const int median = distances[distances.size() / 2];
    if (median < best_median) {
      best_median = median;
      best_index = i;
    }
  }

  if (point.descriptor == observed_descriptors[best_index]) {
    return false;
  }
  point.descriptor = observed_descriptors[best_index];
  return true;
}

bool isSameMapPoint(
  const MapPoint & lhs, const MapPoint & rhs,
  double max_distance_m, int max_descriptor_distance)
{
  if ((lhs.position - rhs.position).squaredNorm() >
    max_distance_m * max_distance_m)
  {
    return false;
  }
  return descriptorHammingDistance(lhs.descriptor, rhs.descriptor) <=
         max_descriptor_distance;
}

bool hasObservationInKeyframes(
  const MapPoint & point, const std::unordered_set<size_t> & keyframe_ids)
{
  return std::any_of(
    point.observations.begin(), point.observations.end(),
    [&](const Observation & observation) {
      return keyframe_ids.find(observation.keyframe_id) != keyframe_ids.end();
    });
}

void mergeObservations(MapPoint & target, const MapPoint & source)
{
  for (const auto & observation : source.observations) {
    const bool already_present =
      std::any_of(
      target.observations.begin(), target.observations.end(),
      [&](const Observation & existing) {
        return existing.keyframe_id == observation.keyframe_id;
      });
    if (!already_present) {
      target.observations.push_back(observation);
    }
  }
  target.observation_count = static_cast<int>(target.observations.size());
}

std::vector<MapPoint> cullAndFuseMapPoints(
  const std::vector<MapPoint> & all_points,
  const std::unordered_set<size_t> & active_keyframe_ids,
  const std::unordered_set<size_t> & visible_point_ids,
  size_t current_keyframe_id, int min_observations,
  size_t grace_keyframes, double max_distance_m,
  int max_descriptor_distance, int cull_min_visible,
  double cull_min_found_ratio, size_t & culled_count,
  size_t & fused_count, size_t & unaligned_culled_count)
{
  culled_count = 0;
  fused_count = 0;
  unaligned_culled_count = 0;
  std::vector<MapPoint> maintained;
  maintained.reserve(all_points.size());

  for (auto point : all_points) {
    point.observation_count = static_cast<int>(point.observations.size());
    if (visible_point_ids.find(point.id) != visible_point_ids.end()) {
      ++point.visible_count;
    }
    const bool old_enough =
      current_keyframe_id >= point.source_keyframe_id + grace_keyframes;
    if (!point.position.allFinite() || point.observations.empty() ||
      (old_enough && point.observation_count < min_observations))
    {
      ++culled_count;
      continue;
    }

    // Found-ratio cull. A point whose 3D position is wrong (bad disparity,
    // a stale association, or a pose the map was seeded from that has since
    // been corrected) keeps landing inside the image but never lines up with
    // a real feature, so it survives the observation-count test above while
    // contributing nothing but wrong correspondences to tracking. Only
    // applied once the point has had cull_min_visible chances, so genuinely
    // new points are never judged on one or two frames.
    if (cull_min_visible > 0 && cull_min_found_ratio > 0.0 &&
      point.visible_count >= cull_min_visible)
    {
      const double found_ratio = static_cast<double>(point.observation_count) /
        static_cast<double>(point.visible_count);
      if (found_ratio < cull_min_found_ratio) {
        ++culled_count;
        ++unaligned_culled_count;
        continue;
      }
    }

    bool fused = false;
    if (hasObservationInKeyframes(point, active_keyframe_ids)) {
      for (auto & existing : maintained) {
        if (!hasObservationInKeyframes(existing, active_keyframe_ids) ||
          !isSameMapPoint(
            existing, point, max_distance_m,
            max_descriptor_distance))
        {
          continue;
        }
        const double existing_weight =
          static_cast<double>(std::max(1, existing.observation_count));
        const double point_weight =
          static_cast<double>(std::max(1, point.observation_count));
        existing.position = (existing_weight * existing.position +
          point_weight * point.position) /
          (existing_weight + point_weight);
        // The merged point keeps both histories, so its found ratio stays
        // comparable with unfused points instead of resetting to 1.0.
        existing.visible_count =
          std::max(existing.visible_count + point.visible_count, 1);
        mergeObservations(existing, point);
        fused = true;
        ++fused_count;
        break;
      }
    }
    if (!fused) {
      maintained.push_back(std::move(point));
    }
  }
  return maintained;
}

}  // namespace

Submap::Submap(const Params & params)
: params_(params)
{
  params_.window_size = std::max(1, params_.window_size);
  params_.min_observations = std::max(2, params_.min_observations);
  params_.min_landmarks = std::max(1, params_.min_landmarks);
  params_.min_active_poses = std::max(2, params_.min_active_poses);
  params_.max_descriptor_distance =
    std::max(0, params_.max_descriptor_distance);
  params_.descriptor_ratio = std::clamp(params_.descriptor_ratio, 0.0, 1.0);
  params_.reprojection_gate_px = std::max(0.1, params_.reprojection_gate_px);
  params_.reprojection_sigma_px = std::max(1e-6, params_.reprojection_sigma_px);
  params_.huber_k = std::max(1e-6, params_.huber_k);
  params_.max_iterations = std::max(1, params_.max_iterations);
  params_.lambda_initial = std::max(1e-9, params_.lambda_initial);
  params_.anchor_sigma = std::max(1e-12, params_.anchor_sigma);
  params_.orb_scale_factor = std::max(1.001, params_.orb_scale_factor);
  params_.orb_n_levels = std::max(1, params_.orb_n_levels);
  params_.window_hysteresis_margin =
    std::max(0.0, params_.window_hysteresis_margin);
  params_.boundary_max_keyframes = std::max(0, params_.boundary_max_keyframes);
  params_.boundary_min_shared_points =
    std::max(1, params_.boundary_min_shared_points);
}

Submap::ExistingMapPointMatches Submap::matchExistingMapPoints(
  const MapStore & map_db,
  const std::vector<cv::KeyPoint> & keypoints, const cv::Mat & descriptors,
  const Eigen::Isometry3d & pose_world_to_camera, const cv::Mat & projection,
  const cv::Size & image_size, size_t keyframe_id) const
{
  ExistingMapPointMatches result;
  result.unmatched_features.assign(keypoints.size(), 1);

  const auto map_points = map_db.activeMapPoints();
  if (
    map_points.empty() || keypoints.empty() || descriptors.empty() ||
    descriptors.type() != CV_8U)
  {
    return result;
  }

  struct Candidate
  {
    size_t map_point_index{0};
    size_t feature_index{0};
    float descriptor_distance{0.0F};
    double reprojection_distance_sq{0.0};
  };

  // Bucket the frame's keypoints once, then for each map point only test
  // keypoints near its projection instead of brute-force matching against
  // every keypoint in the frame. The query radius uses the coarsest
  // possible ORB pyramid scale so no valid coarse-octave candidate is
  // missed; the per-keypoint gate below then tightens back down using that
  // keypoint's actual octave.
  const util::submap::PixelGrid pixel_grid(keypoints);
  const double max_scale =
    std::pow(params_.orb_scale_factor, params_.orb_n_levels - 1);
  const float max_query_radius_px =
    static_cast<float>(params_.reprojection_gate_px * max_scale);

  std::vector<Candidate> candidates;
  candidates.reserve(map_points.size());
  for (size_t map_point_index = 0; map_point_index < map_points.size();
    ++map_point_index)
  {
    cv::Point2f projected;
    if (!projectMapPointToPixel(
        map_points[map_point_index], pose_world_to_camera,
        projection, image_size, projected))
    {
      continue;
    }
    // Counted as "offered to the matcher" here, before any gate below can
    // reject it — a point that projects into view and then fails every gate
    // is precisely what the found-ratio cull is looking for.
    result.visible_point_ids.push_back(map_points[map_point_index].id);

    const std::vector<size_t> neighbor_indices =
      pixel_grid.queryRadius(projected, max_query_radius_px);
    if (neighbor_indices.empty()) {
      continue;
    }

    Candidate best_candidate;
    best_candidate.descriptor_distance = std::numeric_limits<float>::max();
    float second_valid_descriptor_distance = std::numeric_limits<float>::max();

    for (const size_t feature_index : neighbor_indices) {
      if (feature_index >= keypoints.size()) {
        continue;
      }
      const cv::KeyPoint & keypoint = keypoints[feature_index];
      const double gate_px = params_.reprojection_gate_px *
        std::pow(params_.orb_scale_factor, std::max(0, keypoint.octave));
      const double dx = static_cast<double>(projected.x - keypoint.pt.x);
      const double dy = static_cast<double>(projected.y - keypoint.pt.y);
      const double reprojection_distance_sq = dx * dx + dy * dy;
      if (reprojection_distance_sq > gate_px * gate_px) {
        continue;
      }

      const std::array<uint8_t, 32> feature_descriptor =
        util::feature::descriptorFromRow(descriptors, static_cast<int>(feature_index));
      const float descriptor_distance = static_cast<float>(
        descriptorHammingDistance(
          map_points[map_point_index].descriptor, feature_descriptor));
      if (descriptor_distance > static_cast<float>(params_.max_descriptor_distance)) {
        continue;
      }

      const double score =
        static_cast<double>(descriptor_distance) +
        0.25 * std::sqrt(reprojection_distance_sq);
      if (best_candidate.descriptor_distance == std::numeric_limits<float>::max() ||
        score < static_cast<double>(best_candidate.descriptor_distance) +
        0.25 * std::sqrt(best_candidate.reprojection_distance_sq))
      {
        if (best_candidate.descriptor_distance !=
          std::numeric_limits<float>::max())
        {
          second_valid_descriptor_distance =
            std::min(
            second_valid_descriptor_distance,
            best_candidate.descriptor_distance);
        }
        best_candidate = Candidate{
          map_point_index, feature_index,
          descriptor_distance, reprojection_distance_sq};
      } else {
        second_valid_descriptor_distance =
          std::min(second_valid_descriptor_distance, descriptor_distance);
      }
    }

    if (best_candidate.descriptor_distance == std::numeric_limits<float>::max()) {
      continue;
    }
    if (second_valid_descriptor_distance != std::numeric_limits<float>::max() &&
      best_candidate.descriptor_distance >
      static_cast<float>(params_.descriptor_ratio) * second_valid_descriptor_distance)
    {
      continue;
    }
    candidates.push_back(best_candidate);
  }

  std::sort(
    candidates.begin(), candidates.end(),
    [](const Candidate & lhs, const Candidate & rhs) {
      if (lhs.descriptor_distance != rhs.descriptor_distance) {
        return lhs.descriptor_distance < rhs.descriptor_distance;
      }
      return lhs.reprojection_distance_sq < rhs.reprojection_distance_sq;
    });

  std::vector<uint8_t> used_map_points(map_points.size(), 0);
  for (const Candidate & candidate : candidates) {
    if (used_map_points[candidate.map_point_index] ||
      !result.unmatched_features[candidate.feature_index])
    {
      continue;
    }

    MapPoint point = map_points[candidate.map_point_index];
    const cv::Point2f & pixel = keypoints[candidate.feature_index].pt;
    point.observations.push_back(
      Observation{keyframe_id, candidate.feature_index, pixel});
    point.observation_count = static_cast<int>(point.observations.size());
    result.updated_points.push_back(std::move(point));
    used_map_points[candidate.map_point_index] = 1;
    result.unmatched_features[candidate.feature_index] = 0;
    ++result.matched_count;
  }
  return result;
}

Submap::KeyframeInsertResult Submap::insertKeyframe(
  MapStore & map_db, const Keyframe & keyframe,
  const ExistingMapPointMatches & existing_matches,
  const std::vector<MapPoint> & new_map_points,
  size_t current_keyframe_id, double fusion_distance_m,
  int fusion_descriptor_distance,
  const std::unordered_set<size_t> & preferred_keyframe_ids) const
{
  KeyframeInsertResult result;
  result.existing_observations = existing_matches.matched_count;
  result.new_points = new_map_points.size();
  if (existing_matches.updated_points.empty() && new_map_points.empty()) {
    result.total_points = map_db.allMapPoints().size();
    return result;
  }

  map_db.addKeyframe(keyframe);
  map_db.replaceMapPoints(existing_matches.updated_points);
  map_db.addMapPoints(new_map_points);

  const auto active_keyframes = localKeyframes(map_db, preferred_keyframe_ids);
  std::unordered_set<size_t> active_keyframe_ids;
  active_keyframe_ids.reserve(active_keyframes.size());
  for (const auto & active_keyframe : active_keyframes) {
    active_keyframe_ids.insert(active_keyframe.id);
  }

  const std::unordered_set<size_t> visible_point_ids(
    existing_matches.visible_point_ids.begin(),
    existing_matches.visible_point_ids.end());

  size_t unaligned_culled = 0;
  auto maintained_points = cullAndFuseMapPoints(
    map_db.allMapPoints(), active_keyframe_ids, visible_point_ids,
    current_keyframe_id, params_.min_observations, 2, fusion_distance_m,
    fusion_descriptor_distance, params_.cull_min_visible,
    params_.cull_min_found_ratio, result.culled_points, result.fused_points,
    unaligned_culled);
  result.unaligned_culled_points = unaligned_culled;
  if (unaligned_culled > 0) {
    RCLCPP_INFO(
      util::submap::logger(),
      "Found-ratio cull: keyframe=%zu dropped=%zu visible=%zu min_ratio=%.2f",
      keyframe.id, unaligned_culled, visible_point_ids.size(),
      params_.cull_min_found_ratio);
  }

  // Every point this keyframe re-observed (or that fusion just merged into)
  // gained an observation, so recompute its representative descriptor here
  // while the change is local instead of letting it stay pinned to the
  // source-keyframe view.
  KeyframeDescriptorCache descriptor_cache(map_db);
  size_t refreshed_descriptors = 0;
  for (auto & point : maintained_points) {
    if (point.observations.size() < 2) {
      continue;
    }
    const bool observed_now = std::any_of(
      point.observations.begin(), point.observations.end(),
      [&](const Observation & observation) {
        return observation.keyframe_id == keyframe.id;
      });
    if (observed_now &&
      refreshRepresentativeDescriptor(point, descriptor_cache))
    {
      ++refreshed_descriptors;
    }
  }
  RCLCPP_DEBUG(
    util::submap::logger(),
    "Representative descriptors refreshed: keyframe=%zu refreshed=%zu",
    keyframe.id, refreshed_descriptors);

  map_db.setMapPoints(maintained_points);
  result.total_points = maintained_points.size();
  result.accepted = true;
  return result;
}

void Submap::transformLocalMapPointsToWorld(
  std::vector<MapPoint> & points,
  const Eigen::Isometry3d & pose_world_to_camera)
{
  const Eigen::Isometry3d pose_camera_to_world = pose_world_to_camera.inverse();
  for (auto & point : points) {
    point.position = pose_camera_to_world * point.position;
  }
}

std::vector<Keyframe> Submap::localKeyframes(
  const MapStore & map_db,
  const std::unordered_set<size_t> & preferred_keyframe_ids) const
{
  const auto all_keyframes = map_db.allKeyframes();
  if (all_keyframes.empty()) {
    return {};
  }
  if (all_keyframes.size() <= 1) {
    return all_keyframes;
  }

  const Keyframe & anchor = all_keyframes.back();
  const auto all_map_points = map_db.allMapPoints();
  std::unordered_map<size_t, size_t> covisible_counts;
  for (const auto & point : all_map_points) {
    bool observed_by_anchor = false;
    for (const auto & observation : point.observations) {
      if (observation.keyframe_id == anchor.id) {
        observed_by_anchor = true;
        break;
      }
    }
    if (!observed_by_anchor) {
      continue;
    }

    std::unordered_set<size_t> counted_keyframes;
    for (const auto & observation : point.observations) {
      if (observation.keyframe_id == anchor.id) {
        continue;
      }
      if (counted_keyframes.insert(observation.keyframe_id).second) {
        ++covisible_counts[observation.keyframe_id];
      }
    }
  }

  std::unordered_map<size_t, Keyframe> keyframes_by_id;
  keyframes_by_id.reserve(all_keyframes.size());
  std::unordered_map<size_t, size_t> keyframe_order;
  keyframe_order.reserve(all_keyframes.size());
  for (size_t i = 0; i < all_keyframes.size(); ++i) {
    keyframes_by_id.emplace(all_keyframes[i].id, all_keyframes[i]);
    keyframe_order.emplace(all_keyframes[i].id, i);
  }

  std::vector<std::pair<size_t, size_t>> covisible;
  covisible.reserve(covisible_counts.size());
  for (const auto & [keyframe_id, shared_points] : covisible_counts) {
    if (keyframes_by_id.find(keyframe_id) != keyframes_by_id.end()) {
      covisible.emplace_back(keyframe_id, shared_points);
    }
  }
  // Bias ranking toward keyframes that were already in the previous window so
  // near-tied covisibility counts don't cause the window membership to flap
  // between consecutive BA passes.
  std::sort(
    covisible.begin(), covisible.end(),
    [&](const auto & lhs, const auto & rhs) {
      const double lhs_score = static_cast<double>(lhs.second) +
        (preferred_keyframe_ids.count(lhs.first) ?
        params_.window_hysteresis_margin : 0.0);
      const double rhs_score = static_cast<double>(rhs.second) +
        (preferred_keyframe_ids.count(rhs.first) ?
        params_.window_hysteresis_margin : 0.0);
      if (lhs_score != rhs_score) {
        return lhs_score > rhs_score;
      }
      return keyframe_order[lhs.first] > keyframe_order[rhs.first];
    });

  std::vector<Keyframe> local_keyframes;
  local_keyframes.reserve(static_cast<size_t>(params_.window_size));
  std::unordered_set<size_t> selected_ids;
  local_keyframes.push_back(anchor);
  selected_ids.insert(anchor.id);

  for (const auto & [keyframe_id, shared_points] : covisible) {
    (void)shared_points;
    if (local_keyframes.size() >= static_cast<size_t>(params_.window_size)) {
      break;
    }
    if (selected_ids.insert(keyframe_id).second) {
      local_keyframes.push_back(keyframes_by_id[keyframe_id]);
    }
  }

  // Fallback keeps BA alive when the newest keyframe has too few shared observations.
  for (auto it = all_keyframes.rbegin();
    it != all_keyframes.rend() &&
    local_keyframes.size() < static_cast<size_t>(params_.window_size);
    ++it)
  {
    if (selected_ids.insert(it->id).second) {
      local_keyframes.push_back(*it);
    }
  }

  return local_keyframes;
}

bool Submap::runLocalBundleAdjustment(
  MapStore & map_db, double fx, double fy, double cx, double cy,
  const std::unordered_set<size_t> & preferred_keyframe_ids) const
{
  auto submap_keyframes = localKeyframes(map_db, preferred_keyframe_ids);
  if (submap_keyframes.size() < 2 || fx <= 0.0 || fy <= 0.0 ||
    !std::isfinite(fx) || !std::isfinite(fy))
  {
    return false;
  }

  std::unordered_set<size_t> keyframe_ids;
  keyframe_ids.reserve(submap_keyframes.size());
  for (const auto & keyframe : submap_keyframes) {
    keyframe_ids.insert(keyframe.id);
  }

  const auto all_map_points = map_db.allMapPoints();
  std::vector<MapPoint> submap_points;
  submap_points.reserve(all_map_points.size());
  for (const auto & point : all_map_points) {
    const bool observed_in_submap =
      std::any_of(
      point.observations.begin(), point.observations.end(),
      [&](const Observation & observation) {
        return keyframe_ids.find(observation.keyframe_id) !=
        keyframe_ids.end();
      });
    if (observed_in_submap) {
      submap_points.push_back(point);
    }
  }
  if (submap_points.empty()) {
    return false;
  }

  // Fixed second ring (full BA only): out-of-window keyframes that observe
  // enough window landmarks join as pinned poses, so their observations
  // become factors and a free landmark stays consistent with how the older
  // map saw it instead of drifting along with the window. The landmark set
  // is NOT expanded — the ring constrains existing window landmarks only.
  // Pose-only BA holds landmarks fixed anyway, so a pinned-pose factor would
  // be constant there and the ring is skipped.
  std::unordered_set<size_t> boundary_ids;
  if (params_.optimize_landmarks && params_.boundary_max_keyframes > 0) {
    std::unordered_map<size_t, size_t> shared_counts;
    std::unordered_set<size_t> counted_keyframes;
    for (const auto & point : submap_points) {
      // Fusion can merge several observations from one keyframe into a point;
      // count each keyframe once per point so the weight stays a point count.
      counted_keyframes.clear();
      for (const auto & observation : point.observations) {
        if (keyframe_ids.find(observation.keyframe_id) != keyframe_ids.end()) {
          continue;
        }
        if (counted_keyframes.insert(observation.keyframe_id).second) {
          ++shared_counts[observation.keyframe_id];
        }
      }
    }

    std::vector<std::pair<size_t, size_t>> ring_candidates;
    ring_candidates.reserve(shared_counts.size());
    for (const auto & [keyframe_id, shared_points] : shared_counts) {
      if (shared_points >=
        static_cast<size_t>(params_.boundary_min_shared_points))
      {
        ring_candidates.emplace_back(keyframe_id, shared_points);
      }
    }
    std::sort(
      ring_candidates.begin(), ring_candidates.end(),
      [](const auto & lhs, const auto & rhs) {
        if (lhs.second != rhs.second) {
          return lhs.second > rhs.second;
        }
        return lhs.first > rhs.first;
      });
    if (ring_candidates.size() >
      static_cast<size_t>(params_.boundary_max_keyframes))
    {
      ring_candidates.resize(
        static_cast<size_t>(params_.boundary_max_keyframes));
    }

    if (!ring_candidates.empty()) {
      const auto all_keyframes = map_db.allKeyframes();
      std::unordered_map<size_t, const Keyframe *> keyframes_by_id;
      keyframes_by_id.reserve(all_keyframes.size());
      for (const auto & keyframe : all_keyframes) {
        keyframes_by_id.emplace(keyframe.id, &keyframe);
      }
      for (const auto & [keyframe_id, shared_points] : ring_candidates) {
        (void)shared_points;
        const auto keyframe_it = keyframes_by_id.find(keyframe_id);
        if (keyframe_it == keyframes_by_id.end()) {
          continue;
        }
        submap_keyframes.push_back(*keyframe_it->second);
        boundary_ids.insert(keyframe_id);
      }
    }
  }

  const std::vector<util::submap::BundleAdjustmentObservation> observations =
    util::submap::buildObservations(submap_keyframes, submap_points);
  std::vector<int> observation_counts(submap_points.size(), 0);
  for (const auto & observation : observations) {
    ++observation_counts[observation.map_point_index];
  }

  std::vector<int> pose_factor_counts(submap_keyframes.size(), 0);
  std::vector<uint8_t> optimizable_points(submap_points.size(), 0);
  size_t optimizable_point_count = 0;
  for (size_t point_index = 0; point_index < observation_counts.size(); ++point_index) {
    if (observation_counts[point_index] >= params_.min_observations &&
      submap_points[point_index].position.allFinite())
    {
      optimizable_points[point_index] = 1;
      ++optimizable_point_count;
    }
  }
  for (const auto & observation : observations) {
    if (optimizable_points[observation.map_point_index])
    {
      ++pose_factor_counts[observation.keyframe_index];
    }
  }
  const size_t active_pose_count = static_cast<size_t>(
    std::count_if(
      pose_factor_counts.begin(), pose_factor_counts.end(),
      [](int count) {return count > 0;}));
  if (optimizable_point_count < static_cast<size_t>(params_.min_landmarks) ||
    active_pose_count < static_cast<size_t>(params_.min_active_poses))
  {
    RCLCPP_DEBUG(
      util::submap::logger(),
      "Local BA skipped: keyframes=%zu active_poses=%zu "
      "observations=%zu multi_view_points=%zu",
      submap_keyframes.size(), active_pose_count,
      observations.size(), optimizable_point_count);
    return false;
  }

  gtsam::NonlinearFactorGraph graph;
  gtsam::Values initial_values;
  const auto base_noise =
    gtsam::noiseModel::Isotropic::Sigma(2, params_.reprojection_sigma_px);
  const auto robust_noise = gtsam::noiseModel::Robust::Create(
    gtsam::noiseModel::mEstimator::Huber::Create(params_.huber_k),
    base_noise);
  const auto calibration =
    gtsam::make_shared<gtsam::Cal3_S2>(fx, fy, 0.0, cx, cy);

  for (size_t i = 0; i < submap_keyframes.size(); ++i) {
    if (pose_factor_counts[i] == 0) {
      continue;
    }
    const gtsam::Key pose_key = gtsam::Symbol('x', submap_keyframes[i].id);
    initial_values.insert(
      pose_key,
      util::pose_optimization::opticalCameraPoseInWorld(
        submap_keyframes[i].pose.inverse()));
  }

  // Anchor the oldest (most mature/least uncertain) active keyframes, not just
  // the first entry — `localKeyframes()` puts the newest keyframe first, so
  // picking the first active entry would re-anchor the window to the
  // just-inserted, least-certain pose on every slide. Full BA needs two fixed
  // poses (pose-only needs one): with free landmarks a single fixed pose
  // leaves metric scale unobservable, so two fixed poses pin the scale via
  // their known relative translation. Ring keyframes are always pinned and
  // count toward that quota, so with two or more active ring poses every
  // window pose stays free.
  const auto anchor_noise = gtsam::noiseModel::Diagonal::Sigmas(
    gtsam::Vector6::Constant(params_.anchor_sigma));
  size_t active_boundary_count = 0;
  for (size_t i = 0; i < submap_keyframes.size(); ++i) {
    if (pose_factor_counts[i] == 0 ||
      boundary_ids.find(submap_keyframes[i].id) == boundary_ids.end())
    {
      continue;
    }
    const gtsam::Key boundary_key =
      gtsam::Symbol('x', submap_keyframes[i].id);
    graph.add(
      gtsam::PriorFactor<gtsam::Pose3>(
        boundary_key, initial_values.at<gtsam::Pose3>(boundary_key),
        anchor_noise));
    ++active_boundary_count;
  }

  std::vector<size_t> active_indices_by_age;
  active_indices_by_age.reserve(submap_keyframes.size());
  for (size_t i = 0; i < submap_keyframes.size(); ++i) {
    if (pose_factor_counts[i] > 0 &&
      boundary_ids.find(submap_keyframes[i].id) == boundary_ids.end())
    {
      active_indices_by_age.push_back(i);
    }
  }
  std::sort(
    active_indices_by_age.begin(), active_indices_by_age.end(),
    [&](size_t lhs, size_t rhs) {
      return submap_keyframes[lhs].id < submap_keyframes[rhs].id;
    });

  const size_t required_fixed_poses = params_.optimize_landmarks ? 2 : 1;
  const size_t anchor_count = std::min(
    active_indices_by_age.size(),
    required_fixed_poses > active_boundary_count ?
    required_fixed_poses - active_boundary_count : 0);
  for (size_t a = 0; a < anchor_count; ++a) {
    const size_t anchor_index = active_indices_by_age[a];
    const gtsam::Key anchor_key =
      gtsam::Symbol('x', submap_keyframes[anchor_index].id);
    graph.add(
      gtsam::PriorFactor<gtsam::Pose3>(
        anchor_key, initial_values.at<gtsam::Pose3>(anchor_key), anchor_noise));
  }

  // In full BA the landmarks become optimization variables; in pose-only BA
  // they stay fixed inside the projection factor. Even in full BA, only
  // landmarks close enough to at least one observing window keyframe are set
  // free — stereo depth observability degrades as z^2, so far landmarks are
  // nearly unconstrained along the ray and would get dragged around, hurting
  // the pose estimate. Far landmarks keep contributing as fixed points.
  std::vector<uint8_t> free_landmarks(submap_points.size(), 0);
  size_t free_landmark_count = 0;
  if (params_.optimize_landmarks) {
    std::unordered_map<size_t, Eigen::Vector3d> camera_centers_by_id;
    camera_centers_by_id.reserve(submap_keyframes.size());
    for (const auto & keyframe : submap_keyframes) {
      camera_centers_by_id.emplace(keyframe.id, keyframe.pose.translation());
    }

    const bool depth_limit_enabled = params_.max_optimized_landmark_depth_m > 0.0;
    const auto landmark_prior_noise = params_.landmark_prior_sigma_m > 0.0 ?
      gtsam::noiseModel::Isotropic::Sigma(3, params_.landmark_prior_sigma_m) :
      gtsam::SharedNoiseModel();

    for (size_t point_index = 0; point_index < submap_points.size(); ++point_index) {
      if (!optimizable_points[point_index]) {
        continue;
      }
      const MapPoint & point = submap_points[point_index];

      bool within_depth_limit = !depth_limit_enabled;
      if (depth_limit_enabled) {
        for (const auto & observation : point.observations) {
          const auto center_it =
            camera_centers_by_id.find(observation.keyframe_id);
          if (center_it == camera_centers_by_id.end()) {
            continue;
          }
          if ((point.position - center_it->second).norm() <=
            params_.max_optimized_landmark_depth_m)
          {
            within_depth_limit = true;
            break;
          }
        }
      }
      if (!within_depth_limit) {
        continue;
      }

      free_landmarks[point_index] = 1;
      ++free_landmark_count;
      const gtsam::Key landmark_key = gtsam::Symbol('l', point.id);
      initial_values.insert(landmark_key, gtsam::Point3(point.position));
      if (landmark_prior_noise) {
        graph.add(
          gtsam::PriorFactor<gtsam::Point3>(
            landmark_key, gtsam::Point3(point.position), landmark_prior_noise));
      }
    }
  }

  size_t factor_count = 0;
  for (const auto & observation : observations) {
    if (!optimizable_points[observation.map_point_index]) {
      continue;
    }
    const MapPoint & point = submap_points[observation.map_point_index];
    const gtsam::Key pose_key =
      gtsam::Symbol('x', submap_keyframes[observation.keyframe_index].id);
    if (!initial_values.exists(pose_key)) {
      continue;
    }
    if (free_landmarks[observation.map_point_index]) {
      // GTSAM's built-in projection factor ships analytic Jacobians —
      // roughly an order of magnitude cheaper than the numerical-derivative
      // factors used elsewhere, which matters at full-BA factor counts.
      graph.add(
        gtsam::make_shared<
          gtsam::GenericProjectionFactor<gtsam::Pose3, gtsam::Point3, gtsam::Cal3_S2>>(
          gtsam::Point2(observation.pixel.x, observation.pixel.y), robust_noise,
          pose_key, gtsam::Symbol('l', point.id), calibration));
    } else {
      graph.add(
        gtsam::make_shared<util::pose_optimization::FixedLandmarkProjectionFactor>(
          pose_key, point.position, observation.pixel, fx, fy, cx, cy,
          robust_noise));
    }
    ++factor_count;
  }
  if (factor_count == 0) {
    RCLCPP_DEBUG(
      util::submap::logger(),
      "Local BA skipped: no valid projection factors after filtering");
    return false;
  }

  gtsam::LevenbergMarquardtParams params;
  params.setVerbosityLM("SILENT");
  params.setMaxIterations(params_.max_iterations);
  params.setlambdaInitial(params_.lambda_initial);

  try {
    const double initial_error = graph.error(initial_values);
    gtsam::LevenbergMarquardtOptimizer optimizer(graph, initial_values, params);
    const gtsam::Values result = optimizer.optimize();
    const double final_error = graph.error(result);
    if (!std::isfinite(final_error) || final_error > initial_error) {
      RCLCPP_WARN(
        util::submap::logger(),
        "Local BA rejected: initial_error=%.3f final_error=%.3f",
        initial_error, final_error);
      return false;
    }

    size_t optimized_pose_count = 0;
    std::vector<Keyframe> window_keyframe_updates;
    window_keyframe_updates.reserve(submap_keyframes.size());
    for (auto & keyframe : submap_keyframes) {
      // Ring poses are pinned observers, never estimates to write back.
      if (boundary_ids.find(keyframe.id) != boundary_ids.end()) {
        continue;
      }
      window_keyframe_updates.push_back(keyframe);
      const gtsam::Key pose_key = gtsam::Symbol('x', keyframe.id);
      if (!result.exists(pose_key)) {
        continue;
      }
      const gtsam::Pose3 optical_pose = result.at<gtsam::Pose3>(pose_key);
      if (!finitePose(optical_pose)) {
        RCLCPP_WARN(
          util::submap::logger(),
          "Local BA skipped invalid optimized pose: keyframe=%zu",
          keyframe.id);
        continue;
      }
      keyframe.pose =
        util::pose_optimization::worldToCameraBodyPoseFromOpticalPoseInWorld(
        optical_pose)
        .inverse();
      window_keyframe_updates.back().pose = keyframe.pose;
      ++optimized_pose_count;
    }
    map_db.updateKeyframePoses(window_keyframe_updates);

    // Apply optimized landmark positions in place first so the outlier
    // rejection below re-checks observations against the final geometry.
    std::vector<uint8_t> point_changed(submap_points.size(), 0);
    size_t optimized_landmark_count = 0;
    if (params_.optimize_landmarks) {
      for (size_t point_index = 0; point_index < submap_points.size(); ++point_index) {
        if (!free_landmarks[point_index]) {
          continue;
        }
        const gtsam::Key landmark_key =
          gtsam::Symbol('l', submap_points[point_index].id);
        if (!result.exists(landmark_key)) {
          continue;
        }
        const gtsam::Point3 position = result.at<gtsam::Point3>(landmark_key);
        if (!position.allFinite()) {
          continue;
        }
        submap_points[point_index].position = position;
        point_changed[point_index] = 1;
        ++optimized_landmark_count;
      }
    }

    // ORB-SLAM-style post-BA outlier rejection: the Huber kernel can only
    // down-weight a wrong descriptor match during the solve, not remove it,
    // so re-check every observation that had a factor against the optimized
    // poses/landmarks and delete the ones past the chi-square gate. Otherwise
    // one bad match stays in the map forever, pulling every later BA and
    // faking covisibility between unrelated keyframes.
    size_t removed_observations = 0;
    size_t refreshed_descriptors = 0;
    if (params_.outlier_chi2_threshold > 0.0) {
      std::unordered_map<size_t, Eigen::Isometry3d> world_to_camera_by_id;
      world_to_camera_by_id.reserve(submap_keyframes.size());
      for (size_t i = 0; i < submap_keyframes.size(); ++i) {
        if (pose_factor_counts[i] > 0) {
          world_to_camera_by_id.emplace(
            submap_keyframes[i].id, submap_keyframes[i].pose.inverse());
        }
      }
      const double sigma_sq =
        params_.reprojection_sigma_px * params_.reprojection_sigma_px;
      KeyframeDescriptorCache descriptor_cache(map_db);
      for (size_t point_index = 0; point_index < submap_points.size();
        ++point_index)
      {
        if (!optimizable_points[point_index]) {
          continue;
        }
        MapPoint & point = submap_points[point_index];
        const size_t observations_before = point.observations.size();
        point.observations.erase(
          std::remove_if(
            point.observations.begin(), point.observations.end(),
            [&](const Observation & observation) {
              const auto pose_it =
                world_to_camera_by_id.find(observation.keyframe_id);
              if (pose_it == world_to_camera_by_id.end()) {
                return false;
              }
              const Eigen::Vector3d point_camera_optical =
                mapToOptical(pose_it->second * point.position);
              if (!point_camera_optical.allFinite() ||
                point_camera_optical.z() <= 1e-6)
              {
                return true;
              }
              const double u = fx * point_camera_optical.x() /
                point_camera_optical.z() + cx;
              const double v = fy * point_camera_optical.y() /
                point_camera_optical.z() + cy;
              const double du = u - static_cast<double>(observation.pixel.x);
              const double dv = v - static_cast<double>(observation.pixel.y);
              return (du * du + dv * dv) / sigma_sq >
              params_.outlier_chi2_threshold;
            }),
          point.observations.end());
        if (point.observations.size() != observations_before) {
          removed_observations +=
            observations_before - point.observations.size();
          point.observation_count =
            static_cast<int>(point.observations.size());
          point_changed[point_index] = 1;
          // The surviving observation set changed, so the representative
          // descriptor may now be stale (it could even have come from the
          // removed observation).
          if (refreshRepresentativeDescriptor(point, descriptor_cache)) {
            ++refreshed_descriptors;
          }
        }
      }
    }

    std::vector<MapPoint> changed_points;
    changed_points.reserve(submap_points.size());
    for (size_t point_index = 0; point_index < submap_points.size();
      ++point_index)
    {
      if (point_changed[point_index]) {
        changed_points.push_back(submap_points[point_index]);
      }
    }
    if (!changed_points.empty()) {
      map_db.replaceMapPoints(changed_points);
    }

    const char * ba_mode = "pose-only";
    if (params_.optimize_landmarks) {
      ba_mode = "full";
    }
    RCLCPP_INFO(
      util::submap::logger(),
      "Local %s BA: window=%zu ring=%zu active_poses=%zu optimized_poses=%zu "
      "landmarks=%zu free=%zu fixed=%zu optimized_landmarks=%zu factors=%zu "
      "removed_obs=%zu desc_refreshed=%zu error=%.3f->%.3f",
      ba_mode,
      submap_keyframes.size() - boundary_ids.size(), boundary_ids.size(),
      active_pose_count,
      optimized_pose_count, optimizable_point_count, free_landmark_count,
      optimizable_point_count - free_landmark_count, optimized_landmark_count,
      factor_count, removed_observations, refreshed_descriptors,
      initial_error, final_error);
    return true;
  } catch (const std::exception & error) {
    RCLCPP_WARN(
      util::submap::logger(), "Local BA failed: %s",
      error.what());
    return false;
  }
}

std::vector<CovisibilityEdge> Submap::covisibilityEdges(
  const MapStore & map_db) const
{
  const auto all_points = map_db.allMapPoints();
  if (all_points.empty()) {
    return {};
  }

  // Accumulate over every pair of keyframes that share a point. Keyed on the
  // ordered id pair packed into one integer so the undirected edge (a,b) and
  // (b,a) land on the same bucket without hashing a std::pair.
  std::unordered_map<uint64_t, size_t> shared_by_pair;
  std::vector<size_t> observer_ids;
  for (const auto & point : all_points) {
    if (point.observations.size() < 2) {
      continue;
    }
    // One point can hold several observations from the same keyframe (fusion
    // merges histories); count each keyframe once so the weight stays a count
    // of shared points, not of shared observations.
    observer_ids.clear();
    observer_ids.reserve(point.observations.size());
    for (const auto & observation : point.observations) {
      observer_ids.push_back(observation.keyframe_id);
    }
    std::sort(observer_ids.begin(), observer_ids.end());
    observer_ids.erase(
      std::unique(observer_ids.begin(), observer_ids.end()),
      observer_ids.end());

    for (size_t i = 0; i + 1 < observer_ids.size(); ++i) {
      for (size_t j = i + 1; j < observer_ids.size(); ++j) {
        const uint64_t key =
          (static_cast<uint64_t>(observer_ids[i]) << 32) |
          static_cast<uint64_t>(observer_ids[j] & 0xFFFFFFFFULL);
        ++shared_by_pair[key];
      }
    }
  }

  const size_t min_shared =
    static_cast<size_t>(std::max(1, params_.covisibility_min_shared_points));
  std::vector<CovisibilityEdge> edges;
  edges.reserve(shared_by_pair.size());
  for (const auto & [key, shared_points] : shared_by_pair) {
    if (shared_points < min_shared) {
      continue;
    }
    CovisibilityEdge edge;
    edge.from = static_cast<size_t>(key >> 32);
    edge.to = static_cast<size_t>(key & 0xFFFFFFFFULL);
    edge.shared_points = shared_points;
    edges.push_back(edge);
  }
  // Strongest first: the visualizer's colour ramp normalizes on the head of
  // this list, and a truncating consumer keeps the meaningful links.
  std::sort(
    edges.begin(), edges.end(), [](const auto & lhs, const auto & rhs) {
      return lhs.shared_points > rhs.shared_points;
    });
  return edges;
}

} // namespace visual_slam::map
