#pragma once

#include "visual_slam/interfaces/stereo_triangulator.hpp"

namespace visual_slam
{

/** Brute-force Hamming stereo matcher (cross-check or ratio test) for binary descriptors. */
class BfStereoTriangulator final : public IStereoTriangulator
{
public:
  struct Params
  {
    double max_vertical_disparity_px{3.0};
    int max_descriptor_distance{100};
    bool cross_check{false};
    double descriptor_ratio{0.8};
  };

  explicit BfStereoTriangulator(const Params & params);

  std::vector<StereoPoint> triangulate(const Features & left, const Features & right, const StereoCamera & camera) const override;

private:
  std::vector<cv::DMatch> match(const cv::Mat & left, const cv::Mat & right) const;

  Params params_;
};

}  // namespace visual_slam
