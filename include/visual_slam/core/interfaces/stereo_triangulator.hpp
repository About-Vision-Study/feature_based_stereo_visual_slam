#pragma once

#include <cstdint>
#include <vector>

#include <opencv2/core.hpp>

#include "visual_slam/core/types.hpp"

namespace visual_slam::tracking
{

/**
 * Matches left/right feature sets of a rectified stereo pair and triangulates
 * depth from disparity.
 *
 * Swap point for the stereo-matching stage, independent of how the features
 * themselves were extracted (IFeatureExtractor). P_left_34/P_right_34 are the
 * rectified 3x4 projection matrices owned by StereoRectifier.
 */
class IStereoTriangulator
{
public:
  virtual ~IStereoTriangulator() = default;

  /** Full map points (world frame, colored, with one observation) for keyframe insertion. */
  virtual std::vector<visual_slam::map::MapPoint> createStereoMapPoints(
    const cv::Mat & P_left_34, const cv::Mat & P_right_34,
    const cv::Mat & left_color_bgr8,
    const std::vector<cv::KeyPoint> & keypoints_left,
    const cv::Mat & descriptors_left,
    const std::vector<cv::KeyPoint> & keypoints_right,
    const cv::Mat & descriptors_right, double max_vertical_disparity_px,
    int max_descriptor_distance, bool cross_check, size_t source_keyframe_id,
    size_t first_point_id,
    const std::vector<uint8_t> & eligible_left_features = {},
    double disparity_sigma_px = 0.0,
    double max_depth_uncertainty_ratio = 0.0) const = 0;

  /** Lightweight camera-frame stereo points for per-frame tracking. */
  virtual std::vector<visual_slam::map::StereoFeaturePoint> createStereoFeaturePoints(
    const cv::Mat & P_left_34, const cv::Mat & P_right_34,
    const std::vector<cv::KeyPoint> & keypoints_left,
    const cv::Mat & descriptors_left,
    const std::vector<cv::KeyPoint> & keypoints_right,
    const cv::Mat & descriptors_right, double max_vertical_disparity_px,
    int max_descriptor_distance, bool cross_check,
    double min_depth_m = 0.0, double max_depth_m = 0.0) const = 0;

  /** Match count only — used by the keyframe successor decision. */
  virtual size_t countStereoMapPointCandidates(
    const cv::Mat & P_left_34, const cv::Mat & P_right_34,
    const std::vector<cv::KeyPoint> & keypoints_left,
    const cv::Mat & descriptors_left,
    const std::vector<cv::KeyPoint> & keypoints_right,
    const cv::Mat & descriptors_right, double max_vertical_disparity_px,
    int max_descriptor_distance, bool cross_check,
    const std::vector<uint8_t> & eligible_left_features = {}) const = 0;
};

} // namespace visual_slam::tracking
