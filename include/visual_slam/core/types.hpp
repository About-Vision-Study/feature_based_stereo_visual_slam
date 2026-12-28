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

/** Left feature with a triangulated position in the body frame of its own left camera (x forward). */
struct StereoPoint
{
  Eigen::Vector3d position{Eigen::Vector3d::Zero()};
  size_t left_index{0};
  cv::Point2f left_pixel;
  cv::Point2f right_pixel;
  Descriptor descriptor{};
};

/** One rectified stereo pair with everything extracted from it. */
struct StereoView
{
  cv::Mat left_bgr;
  cv::Mat left_gray;
  cv::Mat right_gray;
  Features left;
  Features right;
  std::vector<StereoPoint> stereo_points;
  /** Matching right column of every left feature; NaN without a stereo match. */
  std::vector<double> right_columns;
};

/** Images of all stereo pairs of the rig taken at the same time, in the order of the rig. */
struct StereoFrame
{
  std_msgs::msg::Header header;
  std::vector<StereoView> views;
};

struct Keyframe
{
  size_t id{0};
  double stamp_sec{0.0};
  /** Camera body to world. */
  Eigen::Isometry3d pose{Eigen::Isometry3d::Identity()};
  /** Left features of every stereo pair. */
  std::shared_ptr<const std::vector<Features>> features;
};

struct Observation
{
  size_t keyframe_id{0};
  /** Stereo pair that made the observation. */
  size_t view{0};
  size_t feature_index{0};
  /** (u_left, v_left, u_right); u_right is NaN without a stereo match. */
  Eigen::Vector3d pixel{Eigen::Vector3d::Zero()};
  double sigma_px{1.0};
};

struct MapPoint
{
  size_t id{0};
  size_t source_keyframe_id{0};
  Eigen::Vector3d position{Eigen::Vector3d::Zero()};
  std::vector<Observation> observations;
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
