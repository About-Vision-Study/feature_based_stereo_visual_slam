#pragma once

#include "visual_slam/interfaces/stereo_triangulator.hpp"

namespace visual_slam
{

/** Compares the binary descriptors of features on the same row of a rectified pair. */
class BfStereoTriangulator final : public IStereoTriangulator
{
public:
  struct Params
  {
    double max_vertical_disparity_px{3.0};
    int max_descriptor_distance{100};
    /** The match must also be the best one seen from the right feature. */
    bool cross_check{false};
    /** Best against second best distance on the row; 1 disables the test. */
    double descriptor_ratio{0.8};
  };

  explicit BfStereoTriangulator(const Params & params);

  std::vector<StereoPoint> triangulate(const Features & left, const Features & right, const StereoCamera & camera) const override;

private:
  std::vector<cv::DMatch> match(const Features & left, const Features & right, const StereoCamera & camera) const;

  Params params_;
};

}  // namespace visual_slam
