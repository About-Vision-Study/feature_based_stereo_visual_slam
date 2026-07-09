#pragma once

#include <vector>

#include <Eigen/Dense>
#include <opencv2/core.hpp>
#include <opencv2/features2d.hpp>
#include <sensor_msgs/msg/image.hpp>

#include "visual_slam/map/types.hpp"

namespace visual_slam::tracking
{

class Feature
{
public:
  struct OrbParams
  {
    int n_features{0};
    double scale_factor{1.2};
    int n_levels{8};
    int edge_threshold{31};
    int first_level{0};
    int wta_k{2};
    int score_type{cv::ORB::HARRIS_SCORE};
    int patch_size{31};
    int fast_threshold{20};
  };

  struct StereoMapPointBinStats
  {
    size_t matched{0};
    size_t rejected_descriptor{0};
    size_t rejected_vertical{0};
    size_t rejected_non_positive_disparity{0};
    size_t rejected_invalid_depth{0};
    size_t accepted{0};
  };

  explicit Feature(int min_feature_count, const OrbParams & orb_params);

  bool extract(
    const sensor_msgs::msg::Image & msg,
    std::vector<cv::KeyPoint> & keypoints, cv::Mat & descriptors,
    cv::Mat & grayscale_8u_out);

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
    double max_depth_uncertainty_ratio = 0.0) const;

  std::vector<visual_slam::map::StereoFeaturePoint> createStereoFeaturePoints(
    const cv::Mat & P_left_34, const cv::Mat & P_right_34,
    const std::vector<cv::KeyPoint> & keypoints_left,
    const cv::Mat & descriptors_left,
    const std::vector<cv::KeyPoint> & keypoints_right,
    const cv::Mat & descriptors_right, double max_vertical_disparity_px,
    int max_descriptor_distance, bool cross_check,
    double min_depth_m = 0.0, double max_depth_m = 0.0) const;

  size_t countStereoMapPointCandidates(
    const cv::Mat & P_left_34, const cv::Mat & P_right_34,
    const std::vector<cv::KeyPoint> & keypoints_left,
    const cv::Mat & descriptors_left,
    const std::vector<cv::KeyPoint> & keypoints_right,
    const cv::Mat & descriptors_right, double max_vertical_disparity_px,
    int max_descriptor_distance, bool cross_check,
    const std::vector<uint8_t> & eligible_left_features = {}) const;

  std::vector<visual_slam::map::MapPoint> createDenseStereoMapPoints(
    const cv::Mat & P_left_34, const cv::Mat & P_right_34,
    const cv::Mat & left_gray_8u, const cv::Mat & right_gray_8u,
    double min_depth_m, double max_depth_m, size_t source_keyframe_id,
    size_t first_point_id,
    const cv::Mat & left_color_bgr8 = cv::Mat()) const;

private:
  cv::Ptr<cv::ORB> orb_;
};

} // namespace visual_slam::tracking
