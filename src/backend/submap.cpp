#include "visual_slam/backend/submap.hpp"

#include <algorithm>
#include <cmath>
#include <map>
#include <unordered_map>

#include "visual_slam/core/matching.hpp"

namespace visual_slam
{

namespace
{

/** Uniform-cell spatial index over keypoints. */
class PixelGrid
{
public:
  explicit PixelGrid(const std::vector<cv::KeyPoint> & keypoints)
  {
    for(size_t i = 0; i < keypoints.size(); ++i)
    {
      cells_[key(cell(keypoints[i].pt.x), cell(keypoints[i].pt.y))].push_back(i);
    }
  }

  std::vector<size_t> query(const cv::Point2f & center, float radius) const
  {
    std::vector<size_t> found;
    for(int y = cell(center.y - radius); y <= cell(center.y + radius); ++y)
    {
      for(int x = cell(center.x - radius); x <= cell(center.x + radius); ++x)
      {
        const auto it = cells_.find(key(x, y));
        if(it != cells_.end())
        {
          found.insert(found.end(), it->second.begin(), it->second.end());
        }
      }
    }
    return found;
  }

private:
  static int cell(float value)
  {
    constexpr float kCellSizePx = 30.0F;
    return static_cast<int>(std::floor(value / kCellSizePx));
  }

  static int64_t key(int x, int y)
  {
    return (static_cast<int64_t>(x) << 32) ^ static_cast<uint32_t>(y);
  }

  std::unordered_map<int64_t, std::vector<size_t>> cells_;
};

/** Merges `source` into `target`: observation-weighted position plus the union of observations. */
void fusePoint(MapPoint & target, const MapPoint & source)
{
  const double target_weight = static_cast<double>(target.observations.size());
  const double source_weight = static_cast<double>(source.observations.size());
  target.position = (target_weight * target.position + source_weight * source.position) / (target_weight + source_weight);
  target.visible_count += source.visible_count;
  for(const auto & observation : source.observations)
  {
    if(!observedByAny(target, {observation.keyframe_id}))
    {
      target.observations.push_back(observation);
    }
  }
}

}  // namespace

void refreshDescriptor(MapPoint & point, const MapStore & map)
{
  std::vector<Descriptor> descriptors;
  for(const auto & observation : point.observations)
  {
    const auto features = map.keyframeFeatures(observation.keyframe_id);
    if(features && observation.feature_index < static_cast<size_t>(features->descriptors.rows))
    {
      descriptors.push_back(descriptorFromRow(features->descriptors, static_cast<int>(observation.feature_index)));
    }
  }
  if(descriptors.size() < 2)
  {
    return;
  }

  int best_median = std::numeric_limits<int>::max();
  for(size_t i = 0; i < descriptors.size(); ++i)
  {
    std::vector<int> distances;
    for(size_t j = 0; j < descriptors.size(); ++j)
    {
      if(j != i)
      {
        distances.push_back(hammingDistance(descriptors[i], descriptors[j]));
      }
    }
    const auto median = distances.begin() + static_cast<long>(distances.size() / 2);
    std::nth_element(distances.begin(), median, distances.end());
    if(*median < best_median)
    {
      best_median = *median;
      point.descriptor = descriptors[i];
    }
  }
}

Submap::Submap(const Params & params)
: params_(params)
{
  params_.window_size = std::max(1, params_.window_size);
}

Submap::Matches Submap::matchExistingMapPoints(const MapStore & map, const Features & features, const Eigen::Isometry3d & world_to_cam,
                                               const PinholeCamera & camera, const cv::Size & image_size, size_t keyframe_id) const
{
  struct Candidate
  {
    size_t point_index;
    BestMatch match;
  };
  Matches result;
  result.unmatched_features.assign(features.keypoints.size(), true);
  if(features.empty())
  {
    return result;
  }

  const auto map_points = map.activeMapPoints();
  const PixelGrid grid(features.keypoints);
  const double max_gate_px = params_.reprojection_gate_px * std::pow(params_.orb_scale_factor, params_.orb_n_levels - 1);
  std::vector<Candidate> candidates;
  for(size_t i = 0; i < map_points.size(); ++i)
  {
    const auto projected = camera.projectInside(world_to_cam * map_points[i].position, image_size);
    if(!projected)
    {
      continue;
    }
    result.visible_point_ids.insert(map_points[i].id);

    BestMatch best;
    for(const size_t feature_index : grid.query(*projected, static_cast<float>(max_gate_px)))
    {
      const cv::KeyPoint & keypoint = features.keypoints[feature_index];
      const double distance_px = cv::norm(*projected - keypoint.pt);
      if(distance_px > params_.reprojection_gate_px * std::pow(params_.orb_scale_factor, std::max(0, keypoint.octave)))
      {
        continue;
      }
      const int descriptor_distance = hammingDistance(map_points[i].descriptor, descriptorFromRow(features.descriptors, static_cast<int>(feature_index)));
      if(descriptor_distance <= params_.max_descriptor_distance)
      {
        best.offer(feature_index, descriptor_distance, descriptor_distance + 0.25 * distance_px);
      }
    }
    if(best.passesRatio(params_.descriptor_ratio))
    {
      candidates.push_back({i, best});
    }
  }
  // Equal descriptor distances are ordered by score, i.e. by reprojection distance.
  std::sort(candidates.begin(), candidates.end(), [](const Candidate & a, const Candidate & b) {
    return std::make_pair(a.match.distance, a.match.score) < std::make_pair(b.match.distance, b.match.score);
  });

  for(const auto & candidate : candidates)
  {
    if(result.unmatched_features[candidate.match.index])
    {
      result.unmatched_features[candidate.match.index] = false;
      result.updated_points.push_back(map_points[candidate.point_index]);
      result.updated_points.back().observations.push_back({keyframe_id, candidate.match.index, features.keypoints[candidate.match.index].pt});
    }
  }
  return result;
}

Submap::InsertStats Submap::insertKeyframe(MapStore & map, const Keyframe & keyframe, const Matches & matches, const std::vector<MapPoint> & new_points) const
{
  map.addKeyframe(keyframe);
  map.replaceMapPoints(matches.updated_points);
  map.addMapPoints(new_points);

  const auto window = selectWindow(map);
  InsertStats stats;
  auto points = cullAndFuse(map.allMapPoints(), {window.begin(), window.end()}, matches.visible_point_ids, keyframe.id, stats);
  for(auto & point : points)
  {
    if(observedByAny(point, {keyframe.id}))
    {
      refreshDescriptor(point, map);
    }
  }
  map.setMapPoints(std::move(points));
  return stats;
}

std::vector<MapPoint> Submap::cullAndFuse(std::vector<MapPoint> points, const std::unordered_set<size_t> & window,
                                          const std::unordered_set<size_t> & visible_ids, size_t current_keyframe_id, InsertStats & stats) const
{
  constexpr size_t kGraceKeyframes = 2;
  std::vector<MapPoint> kept;
  kept.reserve(points.size());
  std::vector<size_t> kept_in_window;
  for(auto & point : points)
  {
    point.visible_count += static_cast<int>(visible_ids.count(point.id));
    const size_t observations = point.observations.size();
    const bool too_few = observations == 0 || (observations < kMinObservations && current_keyframe_id >= point.source_keyframe_id + kGraceKeyframes);
    const bool rarely_found = params_.cull_min_visible > 0 && point.visible_count >= params_.cull_min_visible &&
                              static_cast<double>(observations) < params_.cull_min_found_ratio * point.visible_count;
    if(!point.position.allFinite() || too_few || rarely_found)
    {
      ++stats.culled;
      continue;
    }

    if(observedByAny(point, window))
    {
      const auto duplicate = std::find_if(kept_in_window.begin(), kept_in_window.end(), [&](size_t index) {
        return (kept[index].position - point.position).norm() <= params_.merge_distance_m &&
               hammingDistance(kept[index].descriptor, point.descriptor) <= params_.merge_max_descriptor_distance;
      });
      if(duplicate != kept_in_window.end())
      {
        fusePoint(kept[*duplicate], point);
        ++stats.fused;
        continue;
      }
      kept_in_window.push_back(kept.size());
    }
    kept.push_back(std::move(point));
  }
  return kept;
}

std::vector<size_t> Submap::selectWindow(const MapStore & map) const
{
  const auto keyframes = map.keyframePoses();
  if(keyframes.empty())
  {
    return {};
  }
  const size_t anchor = keyframes.back().first;
  const auto previous_window = map.activeWindowIds();

  std::unordered_map<size_t, double> shared_points;
  for(const auto & point : map.allMapPoints())
  {
    if(!observedByAny(point, {anchor}))
    {
      continue;
    }
    for(const auto & observation : point.observations)
    {
      shared_points[observation.keyframe_id] += 1.0;
    }
  }

  // Covisible keyframes by shared points; the rest only fill up a short window, newest first.
  std::vector<std::pair<double, size_t>> ranked;
  for(const auto & [id, pose] : keyframes)
  {
    const auto it = shared_points.find(id);
    if(id != anchor)
    {
      ranked.emplace_back(it == shared_points.end() ? 0.0 : it->second + (previous_window.count(id) ? params_.window_hysteresis_margin : 0.0), id);
    }
  }
  std::sort(ranked.rbegin(), ranked.rend());

  std::vector<size_t> window{anchor};
  for(size_t i = 0; i < ranked.size() && window.size() < static_cast<size_t>(params_.window_size); ++i)
  {
    window.push_back(ranked[i].second);
  }
  return window;
}

std::vector<CovisibilityEdge> Submap::covisibilityEdges(const MapStore & map) const
{
  std::map<std::pair<size_t, size_t>, size_t> shared_by_pair;
  for(const auto & point : map.allMapPoints())
  {
    std::vector<size_t> observers;
    for(const auto & observation : point.observations)
    {
      observers.push_back(observation.keyframe_id);
    }
    std::sort(observers.begin(), observers.end());
    observers.erase(std::unique(observers.begin(), observers.end()), observers.end());
    for(size_t i = 0; i < observers.size(); ++i)
    {
      for(size_t j = i + 1; j < observers.size(); ++j)
      {
        ++shared_by_pair[{observers[i], observers[j]}];
      }
    }
  }

  std::vector<CovisibilityEdge> edges;
  for(const auto & [pair, shared_points] : shared_by_pair)
  {
    if(shared_points >= static_cast<size_t>(std::max(1, params_.covisibility_min_shared_points)))
    {
      edges.push_back({pair.first, pair.second, shared_points});
    }
  }
  std::sort(edges.begin(), edges.end(), [](const auto & a, const auto & b) { return a.shared_points > b.shared_points; });
  return edges;
}

}  // namespace visual_slam
