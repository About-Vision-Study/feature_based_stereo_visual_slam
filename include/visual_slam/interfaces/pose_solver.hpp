#pragma once

#include <optional>
#include <vector>

#include "visual_slam/core/geometry.hpp"

namespace visual_slam
{

/** One 3D-3D correspondence with its own noise level. */
struct PointPair
{
  Eigen::Vector3d camera{Eigen::Vector3d::Zero()};
  Eigen::Vector3d world{Eigen::Vector3d::Zero()};
  double sigma_m{0.1};
};

/** Absolute rotation constraint (only the rotation of world_to_cam is used). */
struct RotationPrior
{
  Eigen::Isometry3d world_to_cam{Eigen::Isometry3d::Identity()};
  double sigma_rad{0.05};
};

/** Single-camera nonlinear refinement. Poses are world -> camera body; empty means the solve failed. */
class IPoseSolver
{
public:
  virtual ~IPoseSolver() = default;

  /** Robust 3D-3D alignment. */
  virtual std::optional<Eigen::Isometry3d> alignPoints(const Eigen::Isometry3d & initial, const std::vector<PointPair> & pairs) const = 0;

  /** Motion-only BA: robust reprojection error over fixed landmarks. */
  virtual std::optional<Eigen::Isometry3d> refineReprojection(const Eigen::Isometry3d & initial, const std::vector<Eigen::Vector3d> & points,
                                                              const std::vector<cv::Point2f> & pixels, const PinholeCamera & camera,
                                                              const std::optional<RotationPrior> & rotation_prior) const = 0;
};

}  // namespace visual_slam
