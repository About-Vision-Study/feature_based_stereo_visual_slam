#pragma once

#include <optional>
#include <vector>

#include "visual_slam/core/geometry.hpp"

namespace visual_slam
{

struct BundleProblem
{
  struct Pose
  {
    size_t keyframe_id{0};
    /** Camera body to world. */
    Eigen::Isometry3d pose{Eigen::Isometry3d::Identity()};
    bool fixed{false};
  };

  struct Landmark
  {
    size_t point_id{0};
    Eigen::Vector3d position{Eigen::Vector3d::Zero()};
    bool fixed{true};
  };

  struct Observation
  {
    size_t pose_index{0};
    size_t landmark_index{0};
    Eigen::Vector2d pixel{Eigen::Vector2d::Zero()};
  };

  PinholeCamera camera;
  std::vector<Pose> poses;
  std::vector<Landmark> landmarks;
  std::vector<Observation> observations;

  double reprojection_sigma_px{2.0};
  double huber_k{4.0};
  /** Prior pinning each free landmark to its initial position; <= 0 disables it. */
  double landmark_prior_sigma_m{0.5};
  int max_iterations{30};
};

struct BundleSummary
{
  double initial_cost{0.0};
  double final_cost{0.0};
};

/** Joint pose + landmark refinement. */
class IBundleAdjuster
{
public:
  virtual ~IBundleAdjuster() = default;

  /** Updates the free poses and landmarks in place; on failure returns empty and leaves the problem untouched. */
  virtual std::optional<BundleSummary> solve(BundleProblem & problem) const = 0;
};

}  // namespace visual_slam
