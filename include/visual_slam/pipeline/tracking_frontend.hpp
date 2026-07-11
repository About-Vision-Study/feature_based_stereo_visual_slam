#pragma once

#include <mutex>
#include <optional>
#include <vector>

#include <Eigen/Dense>
#include <opencv2/core.hpp>
#include <rclcpp/logger.hpp>
#include <sensor_msgs/msg/image.hpp>

#include "visual_slam/modules/camera/stereo_rectifier.hpp"
#include "visual_slam/core/interfaces/map_store.hpp"
#include "visual_slam/core/keyframe.hpp"
#include "visual_slam/pipeline/local_mapping.hpp"
#include "visual_slam/core/interfaces/feature_extractor.hpp"
#include "visual_slam/core/interfaces/local_refiner.hpp"
#include "visual_slam/core/interfaces/stereo_triangulator.hpp"
#include "visual_slam/pipeline/initialization.hpp"
#include "visual_slam/modules/refine/pose_optimization.hpp"

namespace visual_slam::tracking
{

/** One synchronized stereo pair after rectification and ORB extraction. */
struct StereoFrame
{
  sensor_msgs::msg::Image left_image;
  std::vector<cv::KeyPoint> keypoints_left;
  std::vector<cv::KeyPoint> keypoints_right;
  cv::Mat descriptors_left;
  cv::Mat descriptors_right;
  cv::Mat left_gray_8u;
  cv::Mat right_gray_8u;
  cv::Mat left_color_bgr8;
};

/**
 * Everything the tracking thread does per frame, minus ROS I/O: feature
 * extraction, pose tracking (motion prediction + motion-only BA), and
 * keyframe selection/enqueueing. Owns the tracking state (current pose,
 * previous pose for prediction, keyframe id counter, initialization gate).
 */
class TrackingFrontend
{
public:
  struct Params
  {
    // Stereo feature-point creation for per-frame tracking.
    double stereo_max_vertical_disparity_px{3.0};
    int stereo_max_descriptor_distance{80};
    bool stereo_cross_check{true};
    double stereo_min_depth_m{0.3};
    double stereo_max_depth_m{150.0};
    // Constant-velocity pose prediction used as the tracking prior.
    bool motion_prediction_enabled{true};
    double motion_prediction_dt_s{1.0 / 30.0};
    double motion_prediction_max_translation_m{2.0};
    double motion_prediction_max_rotation_deg{20.0};
    // Keyframe successor decision thresholds.
    visual_slam::map::Keyframe::SuccessorParams keyframe;
  };

  TrackingFrontend(
    const Params & params,
    const camera::StereoRectifier & rectifier,
    IFeatureExtractor & extractor,
    IStereoTriangulator & triangulator,
    Initialization & initialization,
    PoseOptimization & pose_optimization,
    const map::ILocalRefinerFactory & refiner_factory,
    map::IMapStore & map_db,
    map::LocalMapping & local_mapping,
    std::mutex & initialization_mutex,
    rclcpp::Logger logger);

  /**
   * Extracts ORB features and color from the rectified pair and, when the
   * projection matrices are valid, refreshes camera intrinsics and stereo
   * geometry. Returns false when the frame is unusable.
   */
  bool prepareFrame(
    const sensor_msgs::msg::Image & left_image,
    const sensor_msgs::msg::Image & right_image, StereoFrame & frame);

  bool isInitialized() const;

  /** Queues the first keyframe once; further calls no-op until LocalMapping
   *  reports the attempt back via onInitialKeyframeProcessed(). */
  void enqueueInitialKeyframeOnce(const StereoFrame & frame);

  /** Called (from the LocalMapping thread) after the initial keyframe job
   *  was processed, so a failed initialization can be retried. */
  void onInitialKeyframeProcessed();

  /** Tracks the frame against the active submap; returns the current pose. */
  Eigen::Isometry3d trackFrame(const StereoFrame & frame);

  /** Applies the keyframe successor decision and enqueues a job if selected. */
  void selectKeyframe(const StereoFrame & frame);

private:
  map::LocalMapping::KeyframeJob makeKeyframeJob(
    const StereoFrame & frame, bool initial,
    const Eigen::Isometry3d & pose_world_to_cam);

  Params params_;
  const camera::StereoRectifier & rectifier_;
  IFeatureExtractor & extractor_;
  IStereoTriangulator & triangulator_;
  Initialization & initialization_;
  PoseOptimization & pose_optimization_;
  const map::ILocalRefinerFactory & refiner_factory_;
  map::IMapStore & map_db_;
  map::LocalMapping & local_mapping_;
  std::mutex & initialization_mutex_;
  rclcpp::Logger logger_;

  bool stereo_geometry_logged_{false};
  bool initial_keyframe_pending_{false};
  size_t next_keyframe_id_{0};
  Eigen::Isometry3d current_pose_{Eigen::Isometry3d::Identity()};
  std::optional<Eigen::Isometry3d> previous_tracking_pose_;
  std::optional<Eigen::Isometry3d> last_selected_keyframe_pose_;
};

}  // namespace visual_slam::tracking
