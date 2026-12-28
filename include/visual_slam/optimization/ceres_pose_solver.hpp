#pragma once

#include "visual_slam/interfaces/pose_solver.hpp"

namespace visual_slam
{

class CeresPoseSolver final : public IPoseSolver
{
public:
  struct Params
  {
    double alignment_huber_k{1.0};
    double reprojection_sigma_px{2.0};
    double reprojection_huber_k{4.0};
    int max_iterations{30};
  };

  explicit CeresPoseSolver(const Params & params);

  std::optional<Eigen::Isometry3d> alignPoints(const Eigen::Isometry3d & initial, const std::vector<PointPair> & pairs) const override;

  std::optional<Eigen::Isometry3d> refineReprojection(const Eigen::Isometry3d & initial, const std::vector<Eigen::Vector3d> & points,
                                                      const std::vector<cv::Point2f> & pixels, const PinholeCamera & camera,
                                                      const std::optional<RotationPrior> & rotation_prior) const override;

private:
  Params params_;
};

}  // namespace visual_slam
