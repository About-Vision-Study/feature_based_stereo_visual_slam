#pragma once

#include <Eigen/Dense>
#include <string>
#include <vector>

#include <opencv2/core.hpp>

#include "visual_slam/core/types.hpp"

namespace visual_slam::map
{
class IMapStore;
}

namespace visual_slam::tracking
{

class Initialization
{
public:
  Initialization(
    int min_stereo_matches, int min_initial_map_points, double max_vertical_disparity_px,
    double init_min_depth_m, double init_max_depth_m, double init_median_span_ratio);

  bool tryStereoFirstKeyframe(
    const std::vector<visual_slam::map::MapPoint> & stereo_map_points,
    const std::vector<cv::KeyPoint> & keypoints_left, const cv::Mat & descriptors_left,
    visual_slam::map::IMapStore & map_db, size_t keyframe_id, double stamp_sec,
    const Eigen::Isometry3d & first_keyframe_pose,
    std::vector<visual_slam::map::MapPoint> & accepted_points_out);

  void updateStereoGeometry(const cv::Mat & P_left_34, const cv::Mat & P_right_34, const cv::Size & image_size);

  cv::Rect overlapRoi() const;

  Eigen::Isometry3d rightCameraPoseInLeft() const;

  bool isInitialized() const;

  void reset();

  std::string lastStage() const;

private:
  bool initialized_{false};
  std::string last_stage_{"startup"};
  int min_stereo_matches_{40};
  int min_initial_map_points_{15};
  double init_min_depth_m_{0.3};
  double init_max_depth_m_{150.0};
  double init_median_span_ratio_{6.0};
  cv::Rect overlap_roi_;
  Eigen::Isometry3d right_camera_pose_in_left_{Eigen::Isometry3d::Identity()};
};

}
