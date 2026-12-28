#pragma once

#include <limits>
#include <vector>

#include <opencv2/core.hpp>

#include "visual_slam/core/types.hpp"

namespace visual_slam
{

int hammingDistance(const Descriptor & lhs, const Descriptor & rhs);

Descriptor descriptorFromRow(const cv::Mat & descriptors, int row);

cv::Mat descriptorsToMat(const std::vector<const Descriptor *> & descriptors);

/** Brute-force ratio-test matching that keeps only the closest query per train feature, ordered by train index. */
std::vector<cv::DMatch> matchDescriptors(const cv::Mat & query, const cv::Mat & train, double max_distance, double ratio);

/** Best-scoring candidate plus the runner-up descriptor distance needed for the ratio test. */
struct BestMatch
{
  size_t index{0};
  int distance{std::numeric_limits<int>::max()};
  int second_distance{std::numeric_limits<int>::max()};
  double score{std::numeric_limits<double>::max()};

  void offer(size_t candidate_index, int candidate_distance, double candidate_score);
  bool found() const;
  bool passesRatio(double ratio) const;
};

}  // namespace visual_slam
