#pragma once

#include <vector>

#include <opencv2/core.hpp>
#include <opencv2/features2d.hpp>
#include <sensor_msgs/msg/image.hpp>

#include "visual_slam/core/interfaces/feature_extractor.hpp"

namespace visual_slam::tracking
{

/** cv::ORB-based IFeatureExtractor. */
class OrbExtractor : public IFeatureExtractor
{
public:
  struct Params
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

  explicit OrbExtractor(int min_feature_count, const Params & params);

  bool extract(
    const sensor_msgs::msg::Image & msg,
    std::vector<cv::KeyPoint> & keypoints, cv::Mat & descriptors,
    cv::Mat & grayscale_8u_out) override;

private:
  cv::Ptr<cv::ORB> orb_;
};

} // namespace visual_slam::tracking
