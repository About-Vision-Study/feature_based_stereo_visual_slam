#pragma once

#include <memory>
#include <optional>

#include <rclcpp/logger.hpp>

#include "visual_slam/backend/local_mapping.hpp"
#include "visual_slam/backend/submap.hpp"
#include "visual_slam/core/map_store.hpp"
#include "visual_slam/frontend/motion_model.hpp"
#include "visual_slam/frontend/pose_tracker.hpp"
#include "visual_slam/interfaces/feature_extractor.hpp"
#include "visual_slam/interfaces/loop_detector.hpp"
#include "visual_slam/interfaces/stereo_triangulator.hpp"

namespace visual_slam
{

/** Per-frame tracking: feature extraction, motion prediction, pose tracking, relocalization, keyframe selection. */
class TrackingFrontend
{
public:
  struct KeyframeParams
  {
    int min_tracked_correspondences{25};
    int min_visible_map_points{20};
    /** Matched-existing / total features. */
    double min_feature_overlap_ratio{0.04};
    double view_change_deg{6.0};
    /** Frames blocked from selection after a keyframe; <= 0 disables. */
    int cooldown_frames{5};
  };

  struct Params
  {
    double min_depth_m{0.3};
    double max_depth_m{60.0};
    bool motion_prediction_enabled{true};
    MotionLimits motion_limits;
    bool use_imu_orientation{false};
    double imu_rotation_prior_sigma_deg{3.0};
    bool pose_fusion_enabled{true};
    double pose_fusion_min_alpha{0.35};
    int pose_fusion_full_confidence_correspondences{120};
    bool relocalization_enabled{true};
    KeyframeParams keyframe;
  };

  TrackingFrontend(const Params & params, const StereoCamera & camera, IFeatureExtractor & extractor, const IStereoTriangulator & triangulator,
                   PoseTracker & tracker, const ILoopDetector & loop_detector, const Submap & submap, MapStore & map, LocalMapping & local_mapping,
                   rclcpp::Logger logger);

  /** Fills features and stereo points from the images already in the frame. */
  bool extract(StereoFrame & frame);

  /** Tracks the frame and hands it to mapping when it qualifies as a keyframe; empty until the map is initialized. */
  std::optional<Eigen::Isometry3d> process(const std::shared_ptr<const StereoFrame> & frame);

  void addImuOrientation(double stamp_sec, const Eigen::Quaterniond & orientation);

private:
  void track(const StereoFrame & frame);
  void relocalize(const StereoFrame & frame);
  void selectKeyframe(const std::shared_ptr<const StereoFrame> & frame);
  void queueKeyframe(const std::shared_ptr<const StereoFrame> & frame);

  /** Folds map-side pose corrections (local BA, loop closure) into the tracking state. */
  void applyMapCorrection();

  Params params_;
  const StereoCamera & camera_;
  IFeatureExtractor & extractor_;
  const IStereoTriangulator & triangulator_;
  PoseTracker & tracker_;
  const ILoopDetector & loop_detector_;
  const Submap & submap_;
  MapStore & map_;
  LocalMapping & local_mapping_;
  rclcpp::Logger logger_;
  ImuOrientationBuffer imu_;

  /** World to camera body. */
  Eigen::Isometry3d current_pose_{Eigen::Isometry3d::Identity()};
  std::optional<Eigen::Isometry3d> previous_pose_;
  std::optional<double> previous_stamp_sec_;
  TrackResult last_result_;
  int consecutive_misses_{0};
  int frames_since_relocalization_{0};

  size_t next_keyframe_id_{0};
  int frames_since_keyframe_{0};
  std::optional<Eigen::Isometry3d> last_keyframe_pose_;
  /** Newest keyframe as seen last frame; its pose change is the map-side correction. */
  std::optional<KeyframePose> reference_keyframe_;
};

}  // namespace visual_slam
