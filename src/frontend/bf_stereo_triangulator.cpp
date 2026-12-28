#include "visual_slam/frontend/bf_stereo_triangulator.hpp"

#include <algorithm>
#include <cmath>

#include <opencv2/features2d.hpp>

#include "visual_slam/core/matching.hpp"

namespace visual_slam
{

BfStereoTriangulator::BfStereoTriangulator(const Params & params)
: params_(params)
{}

std::vector<cv::DMatch> BfStereoTriangulator::match(const cv::Mat & left, const cv::Mat & right) const
{
  std::vector<cv::DMatch> matches;
  const cv::BFMatcher matcher(cv::NORM_HAMMING, params_.cross_check);
  if(params_.cross_check)
  {
    matcher.match(left, right, matches);
  }
  else
  {
    std::vector<std::vector<cv::DMatch>> knn_matches;
    matcher.knnMatch(left, right, knn_matches, 2);
    for(const auto & candidates : knn_matches)
    {
      if(candidates.size() == 1 || (candidates.size() > 1 && candidates[0].distance <= params_.descriptor_ratio * candidates[1].distance))
      {
        matches.push_back(candidates[0]);
      }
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

  for(const cv::DMatch & match : match(left.descriptors, right.descriptors))
  {
    const cv::Point2f & left_pixel = left.keypoints[static_cast<size_t>(match.queryIdx)].pt;
    const cv::Point2f & right_pixel = right.keypoints[static_cast<size_t>(match.trainIdx)].pt;
    const double vertical_disparity = (left_pixel.y - camera.left.cy) - (right_pixel.y - camera.cy_right);
    if((params_.max_descriptor_distance > 0 && match.distance > static_cast<float>(params_.max_descriptor_distance)) ||
       std::abs(vertical_disparity) > params_.max_vertical_disparity_px)
    {
      continue;
    }
    if(const auto position = camera.triangulate(left_pixel.x, left_pixel.y, right_pixel.x))
    {
      points.push_back({*position, static_cast<size_t>(match.queryIdx), left_pixel, right_pixel, descriptorFromRow(left.descriptors, match.queryIdx)});
    }
  }
  return points;
}

}  // namespace visual_slam
