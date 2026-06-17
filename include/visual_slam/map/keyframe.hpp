#pragma once

#include <cstdint>

#include <Eigen/Dense>
#include <opencv2/core.hpp>
#include <opencv2/features2d.hpp>
#include <unordered_set>
#include <vector>

namespace visual_slam::map
{

/** ORB-SLAM style keyframe record plus simple successor selection. */
class Keyframe
{
public:
  size_t id{0};
  double stamp_sec{0.0};
  Eigen::Isometry3d pose{Eigen::Isometry3d::Identity()};
  int feature_count{0};
  std::vector<cv::KeyPoint> keypoints;
  cv::Mat descriptors;
  std::unordered_set<uint32_t> bow_words;

  Keyframe() = default;
  Keyframe(size_t id_in, double stamp_sec_in, Eigen::Isometry3d pose_in);
  Keyframe(
    size_t id_in, double stamp_sec_in, Eigen::Isometry3d pose_in,
    const cv::Mat & descriptors_in);
  Keyframe(
    size_t id_in, double stamp_sec_in, Eigen::Isometry3d pose_in,
    const std::vector<cv::KeyPoint> & keypoints_in, const cv::Mat & descriptors_in);

  struct SuccessorParams
  {
    double distance_m{2.0};
    int min_tracked_correspondences{40};
    int min_new_map_points{30};
    double view_change_deg{12.0};
  };

  struct SuccessorDecision
  {
    bool create{false};
    bool moved_enough{false};
    bool tracking_quality_low{false};
    bool many_new_points{false};
    bool view_changed{false};
    double translation_m{0.0};
    double rotation_deg{0.0};
  };

  static SuccessorDecision evaluateSuccessor(
    const Eigen::Isometry3d & current_pose,
    const Eigen::Isometry3d & last_keyframe_pose,
    const SuccessorParams & params,
    int tracked_correspondences,
    size_t new_map_point_candidates);

  static bool shouldCreateSuccessor(
    const Eigen::Isometry3d & current_pose, const Eigen::Isometry3d & last_keyframe_pose,
    double distance_m,
    int tracked_correspondences = -1, int min_tracked_correspondences = 40,
    double low_correspondence_distance_ratio = 0.8);

  double descriptorSimilarity(const Keyframe & other) const;
};

}  // namespace visual_slam::map
