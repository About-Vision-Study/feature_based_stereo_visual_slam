#pragma once

#include <memory>
#include <optional>
#include <string>
#include <vector>

#include <rclcpp/logger.hpp>

#include "visual_slam/backend/local_mapping.hpp"
#include "visual_slam/core/projection_matcher.hpp"
#include "visual_slam/frontend/vio_estimator.hpp"
#include "visual_slam/interfaces/feature_extractor.hpp"
#include "visual_slam/interfaces/stereo_triangulator.hpp"

namespace visual_slam
{

/** Per-frame tracking: feature extraction, association around the IMU prediction, VIO update, keyframe selection. */
class TrackingFrontend
{
public:
  struct KeyframeParams
  {
    int min_tracked_points{50};
    /** Tracked landmarks relative to the best frame since the last keyframe. */
    double min_tracked_ratio{0.6};
    /** Median motion of the tracked features since the last keyframe. */
    double min_parallax_px{40.0};
    /** Also taken after this long, so that the IMU factors stay short. */
    double max_interval_s{1.0};
    /** Same, while the window is still filling up. */
    double start_interval_s{0.2};
  };

  struct Params
  {
    ProjectionMatchParams matching;
    /** Of a feature in the lowest octave. */
    double pixel_sigma{1.0};
    double orb_scale_factor{1.2};
    double min_depth_m{0.3};
    double max_depth_m{60.0};
    int min_initial_landmarks{20};
    /** A keyframe adds landmarks until each stereo pair sees this many, at most one per grid cell. */
    int max_landmarks{300};
    int landmark_cell_px{20};
    KeyframeParams keyframe;
  };

  TrackingFrontend(const Params & params, const CameraRig & rig, const IFeatureExtractor & extractor, const IStereoTriangulator & triangulator,
                   VioEstimator & estimator, LocalMapping & local_mapping, rclcpp::Logger logger);

  /** Fills features and stereo points from the images already in the frame. */
  void extract(StereoFrame & frame) const;

  /** Tracks the frame, whose stamp the IMU must cover. Returns map -> camera body; empty until the state is initialized. */
  std::optional<Eigen::Isometry3d> process(const std::shared_ptr<const StereoFrame> & frame);

private:
  using Matches = std::vector<VioEstimator::Match>;

  /** Returns the name of the stage that produced the pose. */
  std::string track(const StereoFrame & frame, Matches & matches);
  void extractView(StereoView & view, const StereoCamera & camera) const;
  /** Matches of every stereo pair; a landmark is observed by one pair per frame. */
  Matches associate(const StereoFrame & frame, double gate_scale) const;
  /** Association in a wide window, verified by PnP-RANSAC in each pair, for a prediction that is too far off. */
  Matches associateWide(const StereoFrame & frame) const;
  Observation observe(const StereoFrame & frame, size_t view, size_t feature_index) const;

  bool needsKeyframe(const StereoFrame & frame, const Matches & matches) const;
  void insertKeyframe(const std::shared_ptr<const StereoFrame> & frame, const Matches & matches);
  std::vector<MapPoint> createLandmarks(const StereoFrame & frame, const Matches & matches);
  static size_t stereoPointCount(const StereoFrame & frame);
  /** Median image motion of the matched landmarks since the last keyframe. */
  double parallaxPx(const Matches & matches) const;

  Params params_;
  const CameraRig & rig_;
  const IFeatureExtractor & extractor_;
  const IStereoTriangulator & triangulator_;
  VioEstimator & estimator_;
  LocalMapping & local_mapping_;
  rclcpp::Logger logger_;

  size_t next_landmark_id_{0};
  size_t best_tracked_{0};
  bool imu_only_since_keyframe_{false};
};

}  // namespace visual_slam
