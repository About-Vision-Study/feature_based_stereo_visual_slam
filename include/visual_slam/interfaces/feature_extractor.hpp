#pragma once

#include "visual_slam/core/types.hpp"

namespace visual_slam
{

/** Detects keypoints and computes binary descriptors on one 8-bit grayscale image. */
class IFeatureExtractor
{
public:
  virtual ~IFeatureExtractor() = default;

  virtual Features extract(const cv::Mat & gray) = 0;
};

}  // namespace visual_slam
