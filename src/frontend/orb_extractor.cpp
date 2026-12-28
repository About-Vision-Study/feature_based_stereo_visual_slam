#include "visual_slam/frontend/orb_extractor.hpp"

#include <algorithm>

namespace visual_slam
{

OrbExtractor::OrbExtractor(const Params & params)
{
  constexpr int kEdgeThreshold = 31;
  constexpr int kPatchSize = 31;
  const double scale_factor = params.scale_factor > 1.0 ? params.scale_factor : 1.2;
  orb_ = cv::ORB::create(std::max(1000, params.n_features), static_cast<float>(scale_factor), std::max(1, params.n_levels), kEdgeThreshold, 0, 2,
                         cv::ORB::FAST_SCORE, kPatchSize, std::max(0, params.fast_threshold));
}

Features OrbExtractor::extract(const cv::Mat & gray) const
{
  Features features;
  if(!gray.empty())
  {
    orb_->detectAndCompute(gray, cv::noArray(), features.keypoints, features.descriptors);
  }
  return features;
}

}  // namespace visual_slam
