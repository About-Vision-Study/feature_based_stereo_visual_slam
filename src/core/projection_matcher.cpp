#include "visual_slam/core/projection_matcher.hpp"

#include <algorithm>
#include <cmath>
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

}  // namespace

std::vector<ProjectionMatch> matchByProjection(const std::vector<MapPoint> & points, const Features & features, const Eigen::Isometry3d & world_to_cam,
                                               const PinholeCamera & camera, const cv::Size & image_size, const ProjectionMatchParams & params)
{
  struct Candidate
  {
    size_t point_index;
    BestMatch match;
  };
  std::vector<ProjectionMatch> result;
  if(features.empty())
  {
    return result;
  }

  const PixelGrid grid(features.keypoints);
  std::vector<Candidate> candidates;
  for(size_t i = 0; i < points.size(); ++i)
  {
    const auto projected = camera.projectInside(world_to_cam * points[i].position, image_size);
    if(!projected)
    {
      continue;
    }

    BestMatch best;
    for(const size_t feature_index : grid.query(*projected, static_cast<float>(params.gate_px)))
    {
      const cv::KeyPoint & keypoint = features.keypoints[feature_index];
      const double distance_px = cv::norm(*projected - keypoint.pt);
      if(distance_px > params.gate_px)
      {
        continue;
      }
      const int descriptor_distance = hammingDistance(points[i].descriptor, descriptorFromRow(features.descriptors, static_cast<int>(feature_index)));
      if(descriptor_distance <= params.max_descriptor_distance)
      {
        best.offer(feature_index, descriptor_distance, descriptor_distance + 0.25 * distance_px);
      }
    }
    if(best.passesRatio(params.descriptor_ratio))
    {
      candidates.push_back({i, best});
    }
  }
  // Equal descriptor distances are ordered by score, i.e. by reprojection distance.
  std::sort(candidates.begin(), candidates.end(), [](const Candidate & a, const Candidate & b) {
    return std::make_pair(a.match.distance, a.match.score) < std::make_pair(b.match.distance, b.match.score);
  });

  std::vector<bool> used(features.keypoints.size(), false);
  for(const auto & candidate : candidates)
  {
    if(!used[candidate.match.index])
    {
      used[candidate.match.index] = true;
      result.push_back({candidate.point_index, candidate.match.index});
    }
  }
  return result;
}

}  // namespace visual_slam
