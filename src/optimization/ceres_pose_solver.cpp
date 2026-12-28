#include "visual_slam/optimization/ceres_pose_solver.hpp"

#include <ceres/ceres.h>

#include "visual_slam/optimization/ceres_costs.hpp"

namespace visual_slam
{

namespace
{

bool solveSinglePose(ceres::Problem & problem, int max_iterations)
{
  ceres::Solver::Options options;
  options.linear_solver_type = ceres::DENSE_NORMAL_CHOLESKY;
  options.max_num_iterations = max_iterations;
  options.logging_type = ceres::SILENT;
  ceres::Solver::Summary summary;
  ceres::Solve(options, &problem, &summary);
  return summary.IsSolutionUsable();
}

}  // namespace

CeresPoseSolver::CeresPoseSolver(const Params & params)
: params_(params)
{}

std::optional<Eigen::Isometry3d> CeresPoseSolver::alignPoints(const Eigen::Isometry3d & initial, const std::vector<PointPair> & pairs) const
{
  PoseBlock pose = toPoseBlock(initial.inverse());
  ceres::Problem problem;
  problem.AddParameterBlock(pose.data(), 7, new PoseManifold());
  auto * loss = new ceres::HuberLoss(params_.alignment_huber_k);
  for(const auto & pair : pairs)
  {
    problem.AddResidualBlock(new PointAlignmentCost(pair.camera, pair.world, pair.sigma_m), loss, pose.data());
  }

  if(!solveSinglePose(problem, params_.max_iterations))
  {
    return std::nullopt;
  }
  const Eigen::Isometry3d world_to_cam = toIsometry(pose).inverse();
  return isFinite(world_to_cam) ? std::make_optional(world_to_cam) : std::nullopt;
}

std::optional<Eigen::Isometry3d> CeresPoseSolver::refineReprojection(const Eigen::Isometry3d & initial, const std::vector<Eigen::Vector3d> & points,
                                                                     const std::vector<cv::Point2f> & pixels, const PinholeCamera & camera,
                                                                     const std::optional<RotationPrior> & rotation_prior) const
{
  PoseBlock pose = toPoseBlock(initial.inverse() * opticalInBody());
  std::vector<Eigen::Vector3d> landmarks = points;
  ceres::Problem problem;
  problem.AddParameterBlock(pose.data(), 7, new PoseManifold());
  auto * loss = new ceres::HuberLoss(params_.reprojection_huber_k);
  for(size_t i = 0; i < landmarks.size(); ++i)
  {
    auto * cost = new ReprojectionCost({pixels[i].x, pixels[i].y}, camera, params_.reprojection_sigma_px);
    problem.AddResidualBlock(cost, loss, pose.data(), landmarks[i].data());
    problem.SetParameterBlockConstant(landmarks[i].data());
  }
  if(rotation_prior)
  {
    const Eigen::Matrix3d prior = (rotation_prior->world_to_cam.inverse() * opticalInBody()).linear();
    problem.AddResidualBlock(new RotationPriorCost(prior, rotation_prior->sigma_rad), nullptr, pose.data());
  }

  if(!solveSinglePose(problem, params_.max_iterations))
  {
    return std::nullopt;
  }
  const Eigen::Isometry3d world_to_cam = opticalInBody() * toIsometry(pose).inverse();
  return isFinite(world_to_cam) ? std::make_optional(world_to_cam) : std::nullopt;
}

}  // namespace visual_slam
