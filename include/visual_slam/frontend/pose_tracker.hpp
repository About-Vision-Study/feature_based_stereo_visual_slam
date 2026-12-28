#pragma once

#include <optional>
#include <string>
#include <vector>

#include "visual_slam/core/map_store.hpp"
#include "visual_slam/interfaces/pose_solver.hpp"

namespace visual_slam
{

/** Outcome of tracking one frame. */
struct TrackResult
{
  bool accepted{false};
  /** World to camera body; the prior when not accepted. */
  Eigen::Isometry3d pose{Eigen::Isometry3d::Identity()};
  std::string stage{"startup"};
  /** Submap support of the coarse stage, or of the projection stage once that was rejected too; low values trigger keyframes. */
  int correspondences{0};
};

/** Estimates the pose of one stereo frame: coarse 3D-3D, then 2D-3D projection, then frame-to-frame VO. */
class PoseTracker
{
public:
  struct CoarseParams
  {
    bool enabled{true};
    double spatial_gate_m{3.5};
    int max_descriptor_distance{60};
    double descriptor_ratio{0.75};
    int minimum_correspondences{15};
    int minimum_inliers{10};
    double minimum_inlier_ratio{0.4};
    double inlier_residual_m{0.8};
    double maximum_mean_residual_m{1.2};
    double maximum_translation_increment_m{5.0};
    double maximum_rotation_increment_deg{25.0};
    double noise_sigma_m{0.1};
    /** Depth at which a point's sigma has doubled; <= 0 disables depth weighting. */
    double depth_uncertainty_ref_m{10.0};
  };

  struct Params
  {
    int min_feature_count{300};
    int min_correspondences{12};
    CoarseParams coarse;
  };

  PoseTracker(const Params & params, const IPoseSolver & solver);

  TrackResult track(const Features & features, const std::vector<StereoPoint> & stereo_points, const Eigen::Isometry3d & prior,
                    const std::optional<RotationPrior> & rotation_prior, const MapStore & map, const PinholeCamera & camera);

private:
  /** 3D world points matched to pixels of the current frame. */
  struct Correspondences
  {
    std::vector<Eigen::Vector3d> points;
    std::vector<cv::Point2f> pixels;

    size_t size() const;
    void keep(const std::vector<int> & indices);
  };

  /** Everything the stages need to know about the current frame. */
  struct Context
  {
    const Features & features;
    const std::vector<StereoPoint> & stereo_points;
    const std::vector<MapPoint> & map_points;
    const Eigen::Isometry3d & prior;
    const std::optional<RotationPrior> & rotation_prior;
    const PinholeCamera & camera;
  };

  bool trackCoarse(const Context & context, TrackResult & result) const;
  bool trackByProjection(const Context & context, TrackResult & result) const;
  bool trackFrameToFrame(const Context & context, TrackResult & result) const;

  std::vector<PointPair> matchStereoPoints(const Context & context, Correspondences & correspondences) const;
  Correspondences matchByProjection(const Context & context, double gate_scale) const;

  std::optional<Eigen::Isometry3d> alignCoarse(const Eigen::Isometry3d & prior, const std::vector<PointPair> & pairs) const;
  std::optional<Eigen::Isometry3d> refine(const Context & context, const Eigen::Isometry3d & initial, const Correspondences & correspondences,
                                          bool allow_large_increment = false) const;

  double depthSigmaScale(double depth_m) const;
  bool plausibleIncrement(const Eigen::Isometry3d & pose, const Eigen::Isometry3d & reference) const;
  void updateReference(const std::vector<StereoPoint> & stereo_points, const Eigen::Isometry3d & pose);

  Params params_;
  const IPoseSolver & solver_;
  int consecutive_failures_{0};
  /** Previous frame's stereo points in the world frame; empty when that pose cannot be trusted. */
  std::vector<Eigen::Vector3d> reference_points_;
  cv::Mat reference_descriptors_;
};

}  // namespace visual_slam
