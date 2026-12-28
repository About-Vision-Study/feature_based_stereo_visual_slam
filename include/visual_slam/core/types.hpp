#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <vector>

#include <Eigen/Dense>
#include <opencv2/core.hpp>
#include <std_msgs/msg/header.hpp>

namespace visual_slam
{

/** A map point needs this many observations before it is trusted (BA, culling, global cloud). */
inline constexpr size_t kMinObservations = 2;

using Descriptor = std::array<uint8_t, 32>;

struct Features
{
  std::vector<cv::KeyPoint> keypoints;
  cv::Mat descriptors;

  bool empty() const
  {
    return keypoints.empty() || descriptors.empty();
  }
};

/** Left feature with a triangulated position in the camera body frame (x forward). */
struct StereoPoint
{
  Eigen::Vector3d position{Eigen::Vector3d::Zero()};
  size_t left_index{0};
  cv::Point2f left_pixel;
  cv::Point2f right_pixel;
  Descriptor descriptor{};
};

/** One rectified stereo pair with everything extracted from it. */
struct StereoFrame
{
  std_msgs::msg::Header header;
  cv::Mat left_bgr;
  cv::Mat left_gray;
  cv::Mat right_gray;
  Features left;
  Features right;
  std::vector<StereoPoint> stereo_points;
};

struct Keyframe
{
  size_t id{0};
  double stamp_sec{0.0};
  /** Camera body to world. */
  Eigen::Isometry3d pose{Eigen::Isometry3d::Identity()};
  std::shared_ptr<const Features> features;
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
  std::vector<Observation> observations;
  /** Keyframes this point was offered to for matching; observations.size() / visible_count is the found ratio. */
  int visible_count{1};
  Descriptor descriptor{};
  uint8_t r{255};
  uint8_t g{255};
  uint8_t b{255};
};

/** Two keyframes observing shared_points map points in common. */
struct CovisibilityEdge
{
  size_t from{0};
  size_t to{0};
  size_t shared_points{0};
};

/** Compact colored point for dense visualization clouds. */
struct ColorPoint
{
  Eigen::Vector3f position{Eigen::Vector3f::Zero()};
  uint8_t r{255};
  uint8_t g{255};
  uint8_t b{255};
};

}  // namespace visual_slam
