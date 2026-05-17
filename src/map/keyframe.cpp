#include "visual_slam/map/keyframe.hpp"

#include <algorithm>
#include <cstring>
#include <utility>

namespace visual_slam::map
{

Keyframe::Keyframe(size_t id_in, double stamp_sec_in, Eigen::Isometry3d pose_in)
: id(id_in), stamp_sec(stamp_sec_in), pose(std::move(pose_in))
{
}

Keyframe::Keyframe(size_t id_in, double stamp_sec_in, Eigen::Isometry3d pose_in, const cv::Mat & descriptors_in)
: id(id_in), stamp_sec(stamp_sec_in), pose(std::move(pose_in))
{
  if (!descriptors_in.empty()) {
    descriptors = descriptors_in.clone();
    feature_count = descriptors.rows;
    bow_words = buildOrbWordSet(descriptors);
  }
}

bool Keyframe::shouldCreateSuccessor(
  const Eigen::Isometry3d & current_pose, const Eigen::Isometry3d & last_keyframe_pose, double distance_m,
  int tracked_correspondences, int min_tracked_correspondences)
{
  const double translation = (current_pose.translation() - last_keyframe_pose.translation()).norm();
  if (translation >= distance_m) {
    return true;
  }
  if (tracked_correspondences >= 0 && tracked_correspondences < min_tracked_correspondences) {
    return translation >= 0.35 * distance_m;
  }
  return false;
}

double Keyframe::descriptorSimilarity(const Keyframe & other) const
{
  if (bow_words.empty() || other.bow_words.empty()) {
    return 0.0;
  }
  size_t intersection = 0;
  const auto & smaller = bow_words.size() < other.bow_words.size() ? bow_words : other.bow_words;
  const auto & larger = bow_words.size() < other.bow_words.size() ? other.bow_words : bow_words;
  for (const auto word : smaller) {
    if (larger.find(word) != larger.end()) {
      ++intersection;
    }
  }
  const size_t denom = std::max(bow_words.size(), other.bow_words.size());
  return denom == 0 ? 0.0 : static_cast<double>(intersection) / static_cast<double>(denom);
}

std::unordered_set<uint32_t> Keyframe::buildOrbWordSet(const cv::Mat & descriptors_in)
{
  std::unordered_set<uint32_t> words;
  if (descriptors_in.empty() || descriptors_in.cols < 4 || descriptors_in.type() != CV_8U) {
    return words;
  }
  words.reserve(static_cast<size_t>(descriptors_in.rows));
  for (int r = 0; r < descriptors_in.rows; ++r) {
    uint32_t word = 0;
    std::memcpy(&word, descriptors_in.ptr<uint8_t>(r), sizeof(word));
    words.insert(word);
  }
  return words;
}

}  // namespace visual_slam::map
