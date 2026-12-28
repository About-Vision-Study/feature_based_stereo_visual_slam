#include "visual_slam/optimization/ceres_bundle_adjuster.hpp"

#include <algorithm>

#include <ceres/ceres.h>

#include "visual_slam/optimization/ceres_costs.hpp"

namespace visual_slam
{

std::optional<BundleSummary> CeresBundleAdjuster::solve(BundleProblem & bundle) const
{
  std::vector<PoseBlock> poses;
  poses.reserve(bundle.poses.size());
  for(const auto & pose : bundle.poses)
  {
    poses.push_back(toPoseBlock(pose.pose * opticalInBody()));
  }
  std::vector<Eigen::Vector3d> landmarks;
  landmarks.reserve(bundle.landmarks.size());
  for(const auto & landmark : bundle.landmarks)
  {
    landmarks.push_back(landmark.position);
  }

  ceres::Problem problem;
  auto * manifold = new PoseManifold();
  for(size_t i = 0; i < poses.size(); ++i)
  {
    problem.AddParameterBlock(poses[i].data(), 7, manifold);
    if(bundle.poses[i].fixed)
    {
      problem.SetParameterBlockConstant(poses[i].data());
    }
  }
  for(size_t i = 0; i < landmarks.size(); ++i)
  {
    problem.AddParameterBlock(landmarks[i].data(), 3);
    if(bundle.landmarks[i].fixed)
    {
      problem.SetParameterBlockConstant(landmarks[i].data());
    }
    else if(bundle.landmark_prior_sigma_m > 0.0)
    {
      problem.AddResidualBlock(new PointPriorCost(landmarks[i], bundle.landmark_prior_sigma_m), nullptr, landmarks[i].data());
    }
  }
  auto * loss = new ceres::HuberLoss(bundle.huber_k);
  for(const auto & observation : bundle.observations)
  {
    problem.AddResidualBlock(new ReprojectionCost(observation.pixel, bundle.camera, bundle.reprojection_sigma_px), loss, poses[observation.pose_index].data(),
                             landmarks[observation.landmark_index].data());
  }

  ceres::Solver::Options options;
  options.linear_solver_type = ceres::DENSE_SCHUR;
  options.max_num_iterations = bundle.max_iterations;
  options.logging_type = ceres::SILENT;
  ceres::Solver::Summary summary;
  ceres::Solve(options, &problem, &summary);

  const bool finite = std::all_of(poses.begin(), poses.end(), [](const PoseBlock & pose) { return isFinite(toIsometry(pose)); }) &&
                      std::all_of(landmarks.begin(), landmarks.end(), [](const Eigen::Vector3d & landmark) { return landmark.allFinite(); });
  if(!summary.IsSolutionUsable() || !finite)
  {
    return std::nullopt;
  }

  for(size_t i = 0; i < poses.size(); ++i)
  {
    if(!bundle.poses[i].fixed)
    {
      bundle.poses[i].pose = toIsometry(poses[i]) * opticalInBody().inverse();
    }
  }
  for(size_t i = 0; i < landmarks.size(); ++i)
  {
    bundle.landmarks[i].position = landmarks[i];
  }
  return BundleSummary{summary.initial_cost, summary.final_cost};
}

}  // namespace visual_slam
