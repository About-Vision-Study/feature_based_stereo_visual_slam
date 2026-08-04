#pragma once

#include <array>
#include <cstddef>
#include <vector>

#include <Eigen/Dense>
#include <opencv2/core/types.hpp>

namespace visual_slam::map
{

struct Frame
{
  size_t id{0};
  double stamp_sec{0.0};
  Eigen::Isometry3d pose{Eigen::Isometry3d::Identity()};
  int feature_count{0};
};

struct StereoFeaturePoint
{
  Eigen::Vector3d position_camera{Eigen::Vector3d::Zero()};
  std::array<uint8_t, 32> descriptor{};
  cv::Point2f left_pixel;
  cv::Point2f right_pixel;
  size_t left_feature_index{0};
  double disparity{0.0};
  double depth{0.0};
};

struct Observation
{
  size_t keyframe_id{0};
  size_t feature_index{0};
  cv::Point2f pixel;
};

struct MapPoint
{
  size_t id{0};
  size_t source_keyframe_id{0};
  Eigen::Vector3d position{Eigen::Vector3d::Zero()};
  int observation_count{0};
  std::vector<Observation> observations;
  /**
   * Keyframes where this point projected inside the image and was therefore
   * offered to the matcher, whether or not it was matched. observations.size()
   * / visible_count is the "found ratio": a point that keeps projecting into
   * view but never matches is mis-triangulated or mis-associated, and the cull
   * in insertKeyframe() drops it. Starts at 1 for the creating keyframe, which
   * both saw and matched it.
   */
  int visible_count{1};
  std::array<uint8_t, 32> descriptor{};
  uint8_t r{255};
  uint8_t g{255};
  uint8_t b{255};
};

/**
 * Undirected covisibility link: two keyframes that observe shared_points map
 * points in common. This is the "how much do these views overlap" weight, and
 * it is distinct from the pose-graph edges published alongside it — those are
 * odometry/loop BetweenFactors whose weight is a noise sigma, not a count.
 */
struct CovisibilityEdge
{
  size_t from{0};
  size_t to{0};
  size_t shared_points{0};
};

/**
 * Compact colored point for dense visualization clouds. MapPoint carries
 * ~100B of estimation bookkeeping per point; at dense-map scale (tens of
 * thousands of points per keyframe) that overhead dominates memory, so the
 * dense debug map stores these 16B points instead.
 */
struct DenseVizPoint
{
  Eigen::Vector3f position{Eigen::Vector3f::Zero()};
  uint8_t r{255};
  uint8_t g{255};
  uint8_t b{255};
};

} // namespace visual_slam::map
