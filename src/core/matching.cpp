#include "visual_slam/core/matching.hpp"

#include <algorithm>
#include <cstring>

#include <opencv2/features2d.hpp>

namespace visual_slam
{

int hammingDistance(const Descriptor & lhs, const Descriptor & rhs)
{
  int distance = 0;
  for(size_t i = 0; i < lhs.size(); ++i)
  {
    distance += __builtin_popcount(static_cast<unsigned>(lhs[i] ^ rhs[i]));
  }
  return distance;
}

Descriptor descriptorFromRow(const cv::Mat & descriptors, int row)
{
  Descriptor descriptor{};
  if(descriptors.type() == CV_8U && row >= 0 && row < descriptors.rows && descriptors.cols >= static_cast<int>(descriptor.size()))
  {
    std::memcpy(descriptor.data(), descriptors.ptr<uint8_t>(row), descriptor.size());
  }
  return descriptor;
}

cv::Mat descriptorsToMat(const std::vector<const Descriptor *> & descriptors)
{
  cv::Mat mat(static_cast<int>(descriptors.size()), static_cast<int>(Descriptor{}.size()), CV_8U);
  for(size_t row = 0; row < descriptors.size(); ++row)
  {
    std::memcpy(mat.ptr<uint8_t>(static_cast<int>(row)), descriptors[row]->data(), descriptors[row]->size());
  }
  return mat;
}

std::vector<cv::DMatch> matchDescriptors(const cv::Mat & query, const cv::Mat & train, double max_distance, double ratio)
{
  if(query.empty() || train.empty())
  {
    return {};
  }
  std::vector<std::vector<cv::DMatch>> knn_matches;
  cv::BFMatcher(cv::NORM_HAMMING).knnMatch(query, train, knn_matches, 2);

  std::vector<cv::DMatch> best_by_train(static_cast<size_t>(train.rows));
  for(const auto & matches : knn_matches)
  {
    if(matches.empty() || matches[0].distance > max_distance || (matches.size() > 1 && matches[0].distance > ratio * matches[1].distance))
    {
      continue;
    }
    cv::DMatch & best = best_by_train[static_cast<size_t>(matches[0].trainIdx)];
    if(best.trainIdx < 0 || matches[0].distance < best.distance)
    {
      best = matches[0];
    }
  }
  best_by_train.erase(std::remove_if(best_by_train.begin(), best_by_train.end(), [](const cv::DMatch & match) { return match.trainIdx < 0; }),
                      best_by_train.end());
  return best_by_train;
}

void BestMatch::offer(size_t candidate_index, int candidate_distance, double candidate_score)
{
  if(candidate_score < score)
  {
    second_distance = std::min(second_distance, distance);
    index = candidate_index;
    distance = candidate_distance;
    score = candidate_score;
  }
  else
  {
    second_distance = std::min(second_distance, candidate_distance);
  }
}

bool BestMatch::found() const
{
  return distance != std::numeric_limits<int>::max();
}

bool BestMatch::passesRatio(double ratio) const
{
  return found() && (second_distance == std::numeric_limits<int>::max() || distance <= ratio * second_distance);
}

}  // namespace visual_slam
