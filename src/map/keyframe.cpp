#include "visual_slam/map/keyframe.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <utility>

#include "visual_slam/util.hpp"

namespace visual_slam::map
{

Keyframe::Keyframe(size_t id_in, double stamp_sec_in, Eigen::Isometry3d pose_in)
: id(id_in), stamp_sec(stamp_sec_in), pose(std::move(pose_in))
{
}

Keyframe::Keyframe(
  size_t id_in, double stamp_sec_in, Eigen::Isometry3d pose_in,
  const cv::Mat & descriptors_in)
: id(id_in), stamp_sec(stamp_sec_in), pose(std::move(pose_in))
{
  if (!descriptors_in.empty()) {
    descriptors = descriptors_in.clone();
    feature_count = descriptors.rows;
    bow_words = util::keyframe::buildOrbWordSet(descriptors);
  }
}

Keyframe::Keyframe(
  size_t id_in, double stamp_sec_in, Eigen::Isometry3d pose_in,
  const std::vector<cv::KeyPoint> & keypoints_in, const cv::Mat & descriptors_in)
: id(id_in), stamp_sec(stamp_sec_in), pose(std::move(pose_in))
{
  if (
    !descriptors_in.empty() && descriptors_in.type() == CV_8U &&
    descriptors_in.rows == static_cast<int>(keypoints_in.size()))
  {
    keypoints = keypoints_in;
    descriptors = descriptors_in.clone();
    feature_count = descriptors.rows;
    bow_words = util::keyframe::buildOrbWordSet(descriptors);
  }
}

Keyframe::SuccessorDecision Keyframe::evaluateSuccessor(
  const Eigen::Isometry3d & current_pose,
  const Eigen::Isometry3d & last_keyframe_pose,
  const SuccessorParams & params,
  int tracked_correspondences,
  size_t new_map_point_candidates,
  size_t matched_existing_features,
  size_t current_feature_count)
{
  SuccessorDecision decision;
  const Eigen::Matrix3d relative_rotation =
    last_keyframe_pose.linear().transpose() * current_pose.linear();
  Eigen::AngleAxisd angle_axis(relative_rotation);
  constexpr double kRadToDeg = 180.0 / 3.14159265358979323846;
  decision.rotation_deg = std::abs(angle_axis.angle()) * kRadToDeg;

  decision.tracking_quality_low =
    tracked_correspondences >= 0 &&
    tracked_correspondences < params.min_tracked_correspondences;
  decision.map_points_visible_low =
    matched_existing_features <
    static_cast<size_t>(std::max(1, params.min_visible_map_points));
  if (current_feature_count > 0) {
    decision.feature_overlap_ratio =
      static_cast<double>(matched_existing_features) /
      static_cast<double>(current_feature_count);
    decision.feature_overlap_low =
      decision.feature_overlap_ratio < params.min_feature_overlap_ratio;
  }
  decision.many_new_points =
    new_map_point_candidates >=
    static_cast<size_t>(std::max(1, params.min_new_map_points));
  decision.view_changed = decision.rotation_deg >= params.view_change_deg;
  decision.create =
    decision.tracking_quality_low || decision.map_points_visible_low ||
    decision.feature_overlap_low ||
    decision.many_new_points || decision.view_changed;
  return decision;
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

}  // namespace visual_slam::map
