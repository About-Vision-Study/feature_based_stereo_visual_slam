#pragma once

#include <cstdint>
#include <vector>

#include <opencv2/core.hpp>

#include "visual_slam/core/interfaces/stereo_triangulator.hpp"

namespace visual_slam::tracking
{

/**
 * Brute-force Hamming matcher (cross-check or ratio-test) IStereoTriangulator
 * for binary descriptors on rectified pairs.
 */
class BfStereoTriangulator : public IStereoTriangulator
{
public:
  std::vector<visual_slam::map::MapPoint> createStereoMapPoints(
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
    double max_depth_uncertainty_ratio = 0.0) const override;

  std::vector<visual_slam::map::StereoFeaturePoint> createStereoFeaturePoints(
    const cv::Mat & P_left_34, const cv::Mat & P_right_34,
    const std::vector<cv::KeyPoint> & keypoints_left,
    const cv::Mat & descriptors_left,
    const std::vector<cv::KeyPoint> & keypoints_right,
    const cv::Mat & descriptors_right, double max_vertical_disparity_px,
    int max_descriptor_distance, bool cross_check,
    double min_depth_m = 0.0, double max_depth_m = 0.0) const override;

  size_t countStereoMapPointCandidates(
    const cv::Mat & P_left_34, const cv::Mat & P_right_34,
    const std::vector<cv::KeyPoint> & keypoints_left,
    const cv::Mat & descriptors_left,
    const std::vector<cv::KeyPoint> & keypoints_right,
    const cv::Mat & descriptors_right, double max_vertical_disparity_px,
    int max_descriptor_distance, bool cross_check,
    const std::vector<uint8_t> & eligible_left_features = {}) const override;
};

} // namespace visual_slam::tracking
