#pragma once

#include <vector>

#include <opencv2/core.hpp>
#include <sensor_msgs/msg/image.hpp>

namespace visual_slam::tracking
{

/**
 * Detects keypoints and computes descriptors for one image.
 *
 * Swap point for the feature stage: ORB today, a learned detector/descriptor
 * tomorrow — the pipeline only sees this interface. Implementations returning
 * non-binary descriptors must also adapt the descriptor-distance thresholds
 * used by the matching stages (currently Hamming-based).
 */
class IFeatureExtractor
{
public:
  virtual ~IFeatureExtractor() = default;

  /**
   * Extracts keypoints/descriptors and returns the 8-bit grayscale image the
   * detection ran on. Returns false when the image is unusable or no
   * features were found.
   */
  virtual bool extract(
    const sensor_msgs::msg::Image & msg,
    std::vector<cv::KeyPoint> & keypoints, cv::Mat & descriptors,
    cv::Mat & grayscale_8u_out) = 0;
};

} // namespace visual_slam::tracking
