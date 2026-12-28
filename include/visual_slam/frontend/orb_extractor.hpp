#pragma once

#include <opencv2/features2d.hpp>

#include "visual_slam/interfaces/feature_extractor.hpp"

namespace visual_slam
{

/** cv::ORB features. */
class OrbExtractor final : public IFeatureExtractor
{
public:
  struct Params
  {
    int n_features{3000};
    double scale_factor{1.2};
    int n_levels{8};
    int fast_threshold{20};
  };

  explicit OrbExtractor(const Params & params);

  Features extract(const cv::Mat & gray) const override;

private:
  cv::Ptr<cv::ORB> orb_;
};

}  // namespace visual_slam
