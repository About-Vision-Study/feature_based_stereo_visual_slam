#pragma once

#include <Eigen/Dense>
#include <opencv2/core.hpp>
#include <opencv2/features2d.hpp>
#include <string>
#include <vector>

namespace visual_slam::map
{
class GlobalMap;
}

namespace visual_slam::tracking
{

/** Stereo two-view initialization: triangulate initial map points for the first keyframe. */
class Initialization
{
public:
  Initialization(
    int min_stereo_matches, int min_initial_map_points, double max_vertical_disparity_px,
    double init_min_depth_m, double init_max_depth_m, double init_median_span_ratio);

  bool tryStereoFirstKeyframe(
    const cv::Mat & P_left_34, const cv::Mat & P_right_34, const std::vector<cv::KeyPoint> & kpl,
    const std::vector<cv::KeyPoint> & kpr, const cv::Mat & desc_l, const cv::Mat & desc_r,
    visual_slam::map::GlobalMap & map_db, size_t keyframe_id, double stamp_sec,
    const Eigen::Isometry3d & first_keyframe_pose);

  bool isInitialized() const { return initialized_; }

  void reset() { initialized_ = false; }

  std::string lastStage() const { return last_stage_; }

private:
  bool initialized_{false};
  std::string last_stage_{"startup"};
  int min_stereo_matches_{40};
  int min_initial_map_points_{15};
  double max_vertical_disparity_px_{3.0};
  double init_min_depth_m_{0.3};
  double init_max_depth_m_{150.0};
  double init_median_span_ratio_{6.0};
  cv::BFMatcher matcher_{cv::NORM_HAMMING};
  cv::BFMatcher crosscheck_matcher_{cv::NORM_HAMMING, true};
};

}  // namespace visual_slam::tracking
