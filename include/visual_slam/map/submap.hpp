#pragma once

#include <vector>

#include <Eigen/Dense>
#include <opencv2/core.hpp>
#include <opencv2/features2d.hpp>

#include "visual_slam/map/keyframe.hpp"
#include "visual_slam/map/types.hpp"

namespace visual_slam::map
{

class GlobalMap;

/** Local mapping / lightweight refinement over a sliding keyframe window. */
class Submap
{
public:
  struct Params
  {
    int window_size{10};
    int min_observations{2};
    int min_landmarks{6};
    int min_active_poses{2};
    int max_descriptor_distance{64};
    double descriptor_ratio{0.8};
    double reprojection_gate_px{30.0};
    double reprojection_sigma_px{2.0};
    double huber_k{4.0};
    int max_iterations{30};
    double lambda_initial{1e-3};
    double anchor_sigma{1e-6};
  };

  struct ExistingMapPointMatches
  {
    std::vector<MapPoint> updated_points;
    std::vector<uint8_t> unmatched_features;
    size_t matched_count{0};
  };

  struct KeyframeInsertResult
  {
    bool accepted{false};
    size_t existing_observations{0};
    size_t new_points{0};
    size_t culled_points{0};
    size_t fused_points{0};
    size_t total_points{0};
  };

  explicit Submap(
    const Params & params, double fx = 0.0, double fy = 0.0,
    double cx = 0.0, double cy = 0.0);

  bool runLocalPoseOnlyBundleAdjustment(GlobalMap & map_db) const;

  std::vector<Keyframe> localKeyframes(const GlobalMap & map_db) const;

  ExistingMapPointMatches matchExistingMapPoints(
    const GlobalMap & map_db,
    const std::vector<cv::KeyPoint> & keypoints, const cv::Mat & descriptors,
    const Eigen::Isometry3d & pose_world_to_camera, const cv::Mat & projection,
    const cv::Size & image_size, size_t keyframe_id) const;

  KeyframeInsertResult insertKeyframe(
    GlobalMap & map_db, const Keyframe & keyframe,
    const ExistingMapPointMatches & existing_matches,
    const std::vector<MapPoint> & new_map_points,
    size_t current_keyframe_id, double fusion_distance_m,
    int fusion_descriptor_distance) const;

  std::vector<MapPoint> activeMapPoints(const GlobalMap & map_db) const;

  std::vector<MapPoint> globalMapPoints(const GlobalMap & map_db) const;

  static void transformLocalMapPointsToWorld(
    std::vector<MapPoint> & points,
    const Eigen::Isometry3d & pose_world_to_camera);

private:
  Params params_;
  double fx_{0.0};
  double fy_{0.0};
  double cx_{0.0};
  double cy_{0.0};
};

}  // namespace visual_slam::map
