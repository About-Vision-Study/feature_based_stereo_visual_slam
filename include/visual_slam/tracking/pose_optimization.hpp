#pragma once

#include <utility>

#include <Eigen/Dense>
#include <opencv2/core.hpp>
#include <opencv2/features2d.hpp>
#include <sensor_msgs/msg/image.hpp>
#include <string>
#include <vector>

#include "visual_slam/map/submap.hpp"
#include "visual_slam/map/types.hpp"

namespace visual_slam::map
{
class GlobalMap;
}

namespace visual_slam::tracking
{

class PoseOptimization
{
public:
  PoseOptimization(
    int min_feature_count, int stereo_vo_min_correspondences,
    const visual_slam::map::Submap::Params & submap_params);

  void setCameraIntrinsics(double fx, double fy, double cx, double cy);

  visual_slam::map::Frame processStereoTrackingFrame(
    const sensor_msgs::msg::Image & left_msg, const std::vector<cv::KeyPoint> & keypoints_left,
    const cv::Mat & descriptors_left, const Eigen::Isometry3d & pose_prior,
    visual_slam::map::GlobalMap & map_db);

  bool runLocalPoseOnlyBundleAdjustment(visual_slam::map::GlobalMap & map_db) const;

  std::string lastTrackStage() const;

  int lastCorrespondenceCount() const;

private:
  bool trackByProjection(
    const std::vector<cv::KeyPoint> & keypoints, const cv::Mat & descriptors,
    const Eigen::Isometry3d & pose_prior,
    const visual_slam::map::GlobalMap & map_db, std::vector<Eigen::Vector3d> & points_3d,
    std::vector<cv::Point2f> & points_2d) const;

  std::pair<Eigen::Isometry3d, bool> runMotionOnlyBA(
    const Eigen::Isometry3d & predicted_pose, const std::vector<Eigen::Vector3d> & points_3d,
    const std::vector<cv::Point2f> & points_2d) const;

  cv::Point2d projectPoint(
    const Eigen::Vector3d & point_world,
    const Eigen::Isometry3d & pose_world_to_cam) const;

  int min_feature_count_{120};
  double fx_{525.0};
  double fy_{525.0};
  double cx_{320.0};
  double cy_{240.0};
  int stereo_vo_min_correspondences_{20};
  visual_slam::map::Submap::Params submap_params_;
  size_t frame_id_{0};
  mutable std::string last_track_stage_{"startup"};
  int last_correspondence_count_{0};
};

}
