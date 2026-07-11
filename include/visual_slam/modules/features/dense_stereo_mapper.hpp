#pragma once

#include <vector>

#include <opencv2/core.hpp>

#include "visual_slam/core/types.hpp"

namespace visual_slam::tracking
{

/**
 * SGBM dense stereo clouds for the debug global map. Visualization only —
 * its output is never fed into estimation, so it lives outside the
 * IStereoTriangulator swap point.
 */
class DenseStereoMapper
{
public:
  std::vector<visual_slam::map::MapPoint> createDenseStereoMapPoints(
    const cv::Mat & P_left_34, const cv::Mat & P_right_34,
    const cv::Mat & left_gray_8u, const cv::Mat & right_gray_8u,
    double min_depth_m, double max_depth_m, size_t source_keyframe_id,
    size_t first_point_id,
    const cv::Mat & left_color_bgr8 = cv::Mat()) const;
};

} // namespace visual_slam::tracking
