#pragma once

#include <cstdint>

#include <Eigen/Dense>
#include <opencv2/core.hpp>
#include <unordered_set>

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
  cv::Mat descriptors;
  std::unordered_set<uint32_t> bow_words;

  Keyframe() = default;
  Keyframe(size_t id_in, double stamp_sec_in, Eigen::Isometry3d pose_in);
  Keyframe(size_t id_in, double stamp_sec_in, Eigen::Isometry3d pose_in, const cv::Mat & descriptors_in);

  static bool shouldCreateSuccessor(
    const Eigen::Isometry3d & current_pose, const Eigen::Isometry3d & last_keyframe_pose, double distance_m,
    int tracked_correspondences = -1, int min_tracked_correspondences = 40);

  double descriptorSimilarity(const Keyframe & other) const;

private:
  static std::unordered_set<uint32_t> buildOrbWordSet(const cv::Mat & descriptors_in);
};

}  // namespace visual_slam::map
