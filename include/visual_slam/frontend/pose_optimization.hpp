#pragma once

#include <optional>
#include <unordered_set>
#include <utility>

#include <Eigen/Dense>
#include <opencv2/core.hpp>
#include <opencv2/features2d.hpp>
#include <sensor_msgs/msg/image.hpp>
#include <string>
#include <vector>

#include "visual_slam/core/types.hpp"

namespace visual_slam::map
{
class MapStore;
}

namespace visual_slam::tracking
{

class PoseOptimization
{
public:
  struct CoarseTrackingParams
  {
    bool enabled{true};
    // 3D-3D association gate around the predicted pose; must absorb one
    // frame of prediction lag during fast turns plus stereo depth noise.
    double spatial_gate_m{3.5};
    int max_descriptor_distance{60};
    double descriptor_ratio{0.75};
    int minimum_correspondences{15};
    int minimum_inliers{10};
    double minimum_inlier_ratio{0.4};
    // 3D-3D residuals grow quadratically with stereo depth; sub-0.5m gates
    // reject legitimate far points wholesale.
    double inlier_residual_m{0.8};
    double maximum_mean_residual_m{1.2};
    double maximum_translation_increment_m{5.0};
    double maximum_rotation_increment_deg{25.0};
    double noise_sigma_m{0.1};
    double huber_k{1.0};
    int max_iterations{30};
    // Depth-weighted 3D-3D matching: stereo depth error grows ~z^2, so a
    // distant point's world position is far less certain than a near one.
    // Each correspondence's factor sigma is scaled by (1 + (z/ref)^2) and the
    // inlier test uses the same scaling (Mahalanobis), so far points neither
    // pull the pose around (jitter) nor get wholesale rejected. <=0 disables
    // (falls back to the isotropic noise_sigma_m).
    double depth_uncertainty_ref_m{10.0};
  };

  struct Params
  {
    // Also caps how many map-point correspondences motion-only BA consumes;
    // more correspondences = less yaw drift per frame.
    int min_feature_count{300};
    // Also the PnP-RANSAC consensus floor for accepting a projection-path
    // pose; too low lets sparse poses become keyframes and seed misplaced
    // map points.
    int stereo_vo_min_correspondences{12};
    CoarseTrackingParams coarse_tracking;
  };

  PoseOptimization();
  explicit PoseOptimization(const Params & params);

  void setCameraIntrinsics(double fx, double fy, double cx, double cy);

  /**
   * Sets (or clears) an absolute rotation constraint for the next
   * motion-only BA. When active, a Pose3 prior pins the pose's rotation to
   * `world_to_cam_predicted`'s (with a large translation sigma so position is
   * still driven by the reprojection factors). This is how IMU orientation
   * becomes a hard-ish constraint instead of a mere initial guess, which
   * stops the optimizer from under-rotating when map geometry is weak
   * (small initial map, near-only points) — the dominant error source on
   * sharp turns. Pass nullopt or sigma<=0 to disable.
   */
  void setRotationPrior(
    const std::optional<Eigen::Isometry3d> & world_to_cam_predicted,
    double sigma_rad);

  visual_slam::map::Frame processStereoTrackingFrame(
    const sensor_msgs::msg::Image & left_msg, const std::vector<cv::KeyPoint> & keypoints_left,
    const cv::Mat & descriptors_left,
    const std::vector<visual_slam::map::StereoFeaturePoint> & stereo_points,
    const Eigen::Isometry3d & pose_prior,
    visual_slam::map::MapStore & map_db);

  std::string lastTrackStage() const;

  int lastCorrespondenceCount() const;

private:
  bool trackByProjection(
    const std::vector<cv::KeyPoint> & keypoints, const cv::Mat & descriptors,
    const Eigen::Isometry3d & pose_prior,
    const std::vector<visual_slam::map::MapPoint> & local_map_points,
    std::vector<Eigen::Vector3d> & points_3d,
    std::vector<cv::Point2f> & points_2d,
    double projection_gate_scale) const;

  bool matchStereoPointsToSubmap3d(
    const std::vector<visual_slam::map::StereoFeaturePoint> & stereo_points,
    const Eigen::Isometry3d & pose_prior,
    const std::vector<visual_slam::map::MapPoint> & local_map_points,
    std::vector<Eigen::Vector3d> & current_points_camera,
    std::vector<Eigen::Vector3d> & map_points_world,
    std::vector<cv::Point2f> & left_pixels) const;

  std::pair<Eigen::Isometry3d, bool> runPointToPointCoarseOptimization(
    const Eigen::Isometry3d & pose_prior,
    const std::vector<Eigen::Vector3d> & current_points_camera,
    const std::vector<Eigen::Vector3d> & map_points_world) const;

  /**
   * `allow_large_increment` skips the pose-increment-vs-prior gate; used
   * only for recovery re-acquisitions whose pose comes from a strong
   * PnP-RANSAC consensus (the prior is exactly what is being corrected).
   */
  std::pair<Eigen::Isometry3d, bool> runMotionOnlyBA(
    const Eigen::Isometry3d & predicted_pose, const std::vector<Eigen::Vector3d> & points_3d,
    const std::vector<cv::Point2f> & points_2d,
    bool allow_large_increment = false) const;

  /**
   * Robust pose from 3D-2D matches via PnP-RANSAC. Filters `points_3d` /
   * `points_2d` down to the RANSAC consensus set in place and returns the
   * consensus pose (world-to-cam-body). Association outliers survive the
   * projection matcher's gates around an imperfect prior; RANSAC finds the
   * consistent subset before the (outlier-sensitive) refinement runs.
   */
  std::pair<Eigen::Isometry3d, bool> runPnpRansac(
    std::vector<Eigen::Vector3d> & points_3d,
    std::vector<cv::Point2f> & points_2d,
    int min_inliers) const;

  /**
   * Frame-to-frame stereo VO fallback: matches the previous frame's stereo
   * points (lifted to world with its accepted pose) against the current
   * features and solves PnP. Needs no map, so it keeps real odometry going
   * through unmapped or degraded stretches — and the keyframes it enables
   * extend the map so submap tracking can re-acquire.
   */
  std::pair<Eigen::Isometry3d, bool> trackFrameToFrame(
    const std::vector<cv::KeyPoint> & keypoints, const cv::Mat & descriptors,
    const Eigen::Isometry3d & pose_prior);

  /** Caches the current frame as the frame-to-frame reference. */
  void updateFrameToFrameReference(
    const std::vector<visual_slam::map::StereoFeaturePoint> & stereo_points,
    const Eigen::Isometry3d & pose_world_to_cam, bool pose_accepted);

  cv::Point2d projectPoint(
    const Eigen::Vector3d & point_world,
    const Eigen::Isometry3d & pose_world_to_cam) const;

  int min_feature_count_{300};
  double fx_{525.0};
  double fy_{525.0};
  double cx_{320.0};
  double cy_{240.0};
  int stereo_vo_min_correspondences_{12};
  CoarseTrackingParams coarse_tracking_params_;
  size_t frame_id_{0};
  mutable std::string last_track_stage_{"startup"};
  int last_correspondence_count_{0};
  /** Absolute rotation prior (world_to_cam) for the next motion-only BA, and
   *  its 1-sigma in radians; empty = disabled. Set per frame from IMU. */
  std::optional<Eigen::Isometry3d> rotation_prior_world_to_cam_;
  double rotation_prior_sigma_rad_{0.0};
  /** Frames in a row without an accepted pose. After a few misses the
   *  projection search radius is widened (recovery mode) so an off-gate
   *  prior can still re-acquire the freshly extended submap. */
  int consecutive_failures_{0};
  /** Previous frame's stereo points in world coordinates + descriptors,
   *  valid only when that frame's pose was accepted. */
  bool frame_reference_valid_{false};
  std::vector<Eigen::Vector3d> frame_reference_points_world_;
  cv::Mat frame_reference_descriptors_;
};

}
