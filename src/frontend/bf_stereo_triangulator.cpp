#include "visual_slam/frontend/bf_stereo_triangulator.hpp"

#include <algorithm>
#include <utility>

#include <opencv2/core/hal/hal.hpp>

#include "visual_slam/core/matching.hpp"

namespace visual_slam
{

BfStereoTriangulator::BfStereoTriangulator(const Params & params)
: params_(params)
{}

std::vector<cv::DMatch> BfStereoTriangulator::match(const Features & left, const Features & right, const StereoCamera & camera) const
{
  // Rectified images: a match lies on the same row, so only the features in a narrow band are compared.
  const double row_offset = camera.cy_right - camera.left.cy;
  std::vector<std::pair<float, int>> right_rows;
  for(size_t i = 0; i < right.keypoints.size(); ++i)
  {
    right_rows.emplace_back(right.keypoints[i].pt.y, static_cast<int>(i));
  }
  std::sort(right_rows.begin(), right_rows.end());

  std::vector<BestMatch> best_right(left.keypoints.size());
  std::vector<BestMatch> best_left(right.keypoints.size());
  for(size_t i = 0; i < left.keypoints.size(); ++i)
  {
    const cv::Point2f & pixel = left.keypoints[i].pt;
    const double row = pixel.y + row_offset;
    const uint8_t * descriptor = left.descriptors.ptr<uint8_t>(static_cast<int>(i));
    auto it = std::lower_bound(right_rows.begin(), right_rows.end(), std::make_pair(static_cast<float>(row - params_.max_vertical_disparity_px), 0));
    for(; it != right_rows.end() && it->first <= row + params_.max_vertical_disparity_px; ++it)
    {
      const auto j = static_cast<size_t>(it->second);
      if(camera.triangulate(pixel.x, pixel.y, right.keypoints[j].pt.x))
      {
        const int distance = cv::hal::normHamming(descriptor, right.descriptors.ptr<uint8_t>(it->second), right.descriptors.cols);
        best_right[i].offer(j, distance, distance);
        best_left[j].offer(i, distance, distance);
      }
    }
  }

  std::vector<cv::DMatch> matches;
  for(size_t i = 0; i < best_right.size(); ++i)
  {
    const BestMatch & best = best_right[i];
    const bool accepted = best.passesRatio(params_.descriptor_ratio) && (!params_.cross_check || best_left[best.index].index == i);
    if(accepted && (params_.max_descriptor_distance <= 0 || best.distance <= params_.max_descriptor_distance))
    {
      matches.emplace_back(static_cast<int>(i), static_cast<int>(best.index), static_cast<float>(best.distance));
    }
  }
  std::sort(matches.begin(), matches.end(), [](const cv::DMatch & a, const cv::DMatch & b) { return a.distance < b.distance; });
  return matches;
}

std::vector<StereoPoint> BfStereoTriangulator::triangulate(const Features & left, const Features & right, const StereoCamera & camera) const
{
  std::vector<StereoPoint> points;
  if(!camera.valid() || left.empty() || right.empty())
  {
    return points;
  }
  for(const cv::DMatch & match : match(left, right, camera))
  {
    const cv::Point2f & left_pixel = left.keypoints[static_cast<size_t>(match.queryIdx)].pt;
    const cv::Point2f & right_pixel = right.keypoints[static_cast<size_t>(match.trainIdx)].pt;
    const auto position = camera.triangulate(left_pixel.x, left_pixel.y, right_pixel.x);
    points.push_back({*position, static_cast<size_t>(match.queryIdx), left_pixel, right_pixel, descriptorFromRow(left.descriptors, match.queryIdx)});
  }
  return points;
}

}  // namespace visual_slam
