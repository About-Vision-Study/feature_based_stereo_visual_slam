#pragma once

#include <deque>
#include <mutex>
#include <optional>
#include <utility>
#include <vector>

#include <Eigen/Dense>
#include <opencv2/core.hpp>
#include <rclcpp/logger.hpp>
#include <sensor_msgs/msg/image.hpp>

#include "visual_slam/modules/camera/stereo_rectifier.hpp"
#include "visual_slam/modules/loop/loop_detector.hpp"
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
    // Use IMU orientation in TRACKING (prediction + rotation prior). Off by
    // default: this dataset's IMU is downsampled to the ~10 Hz camera rate
    // (frame-synced), so it lacks a real IMU's high-rate signal — leaning on
    // it here masks the true monocular-stereo VO behaviour. Proper IMU fusion
    // belongs in a dedicated VIO stage. Ground-truth heading alignment still
    // uses the IMU (evaluation only; never feeds estimation).
    bool use_imu_orientation{false};
    // 1-sigma (deg) of the IMU rotation prior fed into motion-only BA (only
    // when use_imu_orientation is true).
    double imu_rotation_prior_sigma_deg{3.0};
    // Confidence-weighted fusion of the measured pose with the motion prior.
    // Damps the frame-to-frame oscillation caused by correspondence-count
    // swings (passing vehicles, speed changes): a weakly-supported
    // measurement is pulled toward the (IMU-aided) prediction instead of
    // being published raw.
    bool pose_fusion_enabled{true};
    /** Blend weight floor for the measurement (1.0 = no damping). */
    double pose_fusion_min_alpha{0.35};
    /** Correspondence count at which the measurement is trusted fully. */
    int pose_fusion_full_confidence_correspondences{120};
    // Keyframe successor decision thresholds.
    visual_slam::map::Keyframe::SuccessorParams keyframe;
    // Loop-closure/relocalization settings (shared parameter group); the
    // frontend uses the relocalization side when tracking is lost.
    visual_slam::map::LoopDetector::Params loop_closure;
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

  /**
   * Feeds one absolute-orientation IMU sample (e.g. OXTS, ENU frame, body
   * x-forward/y-left/z-up). The inter-frame delta of these orientations
   * replaces the constant-turn-rate rotation prediction, which keeps the
   * tracking prior locked on during fast turns — the dominant loss mode.
   */
  void addImuOrientation(double stamp_sec, const Eigen::Quaterniond & orientation);

private:
  map::LocalMapping::KeyframeJob makeKeyframeJob(
    const StereoFrame & frame, bool initial,
    const Eigen::Isometry3d & pose_world_to_cam);

  /**
   * Attempts appearance-based global relocalization once tracking has been
   * lost for several frames. On success the tracking pose is replaced and
   * the active submap window is re-pointed at the relocalized area so
   * per-frame matching sees the map that is actually in view.
   */
  void maybeRelocalize(const StereoFrame & frame);

  /** IMU orientation nearest to `stamp_sec` (within a small tolerance). */
  std::optional<Eigen::Quaterniond> imuOrientationAt(double stamp_sec) const;

  /**
   * Absolute body rotation at `stamp_sec` expressed in the SLAM world frame:
   * the IMU orientation relative to the first IMU sample (which defines world
   * identity). Unlike the inter-frame delta this needs no previous frame, so
   * it supplies a rotation prior from the very first tracking frame — closing
   * the bootstrap gap where a turn started before any IMU delta existed. It
   * is also drift-free (absolute), unlike the accumulated relative version.
   * Returns the world_to_cam isometry carrying only that rotation.
   */
  std::optional<Eigen::Isometry3d> imuWorldRotationPriorAt(double stamp_sec) const;

  /**
   * IMU-aided pose prior: rotation from the IMU orientation delta between
   * the previous and current frame stamps, translation from the body-frame
   * velocity of the last two poses rotated onto the new heading. Returns
   * nullopt when IMU samples do not bracket the frames.
   */
  std::optional<Eigen::Isometry3d> predictPoseWithImu(double stamp_sec) const;

  /**
   * Folds map-side pose corrections (local BA / iSAM2 / loop closure) into
   * the tracking state: compares the cached reference keyframe pose against
   * its current value in the map DB and left-multiplies the world-frame
   * delta into every tracked pose. Without this a loop-closure jump would
   * leave tracking anchored to the pre-correction world and lose the map.
   */
  void applyMapCorrection();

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
  bool last_tracking_accepted_{false};
  /** Frames in a row without an accepted pose; caps how long dead-reckoning
   *  may extrapolate on a stale velocity estimate. */
  int consecutive_tracking_misses_{0};
  map::LoopDetector relocalizer_{map::LoopDetector::Params{}};
  int frames_since_relocalization_attempt_{0};
  /** (stamp_sec, absolute body orientation) samples, oldest first. */
  std::deque<std::pair<double, Eigen::Quaterniond>> imu_orientations_;
  /** First IMU orientation seen; defines the SLAM world frame's identity so
   *  later samples become world-frame rotations. Set once. */
  std::optional<Eigen::Quaterniond> imu_reference_orientation_;
  mutable std::mutex imu_mutex_;
  std::optional<double> previous_frame_stamp_sec_;
  size_t next_keyframe_id_{0};
  Eigen::Isometry3d current_pose_{Eigen::Isometry3d::Identity()};
  std::optional<Eigen::Isometry3d> previous_tracking_pose_;
  std::optional<Eigen::Isometry3d> last_selected_keyframe_pose_;
  /** Frames elapsed since the last keyframe was selected; drives the
   * keyframe.cooldown_frames gate in selectKeyframe(). */
  size_t frames_since_keyframe_{0};
  /** Reference keyframe (id, cam-to-world pose) captured last frame; used to
   *  detect and propagate map-side pose corrections into tracking. */
  std::optional<std::pair<size_t, Eigen::Isometry3d>> reference_keyframe_pose_;
};

}  // namespace visual_slam::tracking
