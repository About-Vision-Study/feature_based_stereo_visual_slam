#pragma once

#include "visual_slam/core/types.hpp"

namespace visual_slam
{

/** Detects keypoints and computes binary descriptors on one 8-bit grayscale image. */
class IFeatureExtractor
{
public:
  virtual ~IFeatureExtractor() = default;

  /** Called for the left and the right image at the same time, so it must be thread-safe. */
  virtual Features extract(const cv::Mat & gray) const = 0;
};

}  // namespace visual_slam
