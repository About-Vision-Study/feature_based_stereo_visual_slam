#pragma once

#include <Eigen/Dense>
#include <opencv2/core.hpp>
#include <opencv2/features2d.hpp>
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

  Keyframe() = default;
  Keyframe(
    size_t id_in, double stamp_sec_in, Eigen::Isometry3d pose_in,
    const std::vector<cv::KeyPoint> & keypoints_in, const cv::Mat & descriptors_in);

  struct SuccessorParams
  {
    int min_tracked_correspondences{25};
    int min_visible_map_points{20};
    // Effectively disabled: outdoor frames always carry hundreds of fresh
    // stereo candidates, so this trigger would select a keyframe every
    // frame and flood the mapping queue.
    int min_new_map_points{100000};
    // Keep the submap fresh through ~20 deg/s urban turns.
    double view_change_deg{6.0};
    // Matched-existing / total features. Full-frame ORB counts (~2000)
    // make large ratios unreachable outdoors.
    double min_feature_overlap_ratio{0.04};
    // Frames to skip after a keyframe was selected, before the next one may
    // be. Enforced by the caller (evaluateSuccessor is stateless and sees no
    // frame counter), so back-to-back triggers cannot flood the mapping queue
    // with near-identical keyframes that starve it of the ones taken during
    // fast motion. <=0 disables the cooldown.
    int cooldown_frames{5};
  };

  struct SuccessorDecision
  {
    bool create{false};
    bool tracking_quality_low{false};
    bool map_points_visible_low{false};
    bool feature_overlap_low{false};
    bool many_new_points{false};
    bool view_changed{false};
    double rotation_deg{0.0};
    double feature_overlap_ratio{1.0};
  };

  static SuccessorDecision evaluateSuccessor(
    const Eigen::Isometry3d & current_pose,
    const Eigen::Isometry3d & last_keyframe_pose,
    const SuccessorParams & params,
    int tracked_correspondences,
    size_t new_map_point_candidates,
    size_t matched_existing_features = 0,
    size_t current_feature_count = 0);
};

}  // namespace visual_slam::map
