#include "visual_slam/optimization/ceres_pose_graph.hpp"

#include <algorithm>

#include <ceres/ceres.h>
#include <rclcpp/logging.hpp>

namespace visual_slam
{

namespace
{

constexpr double kDegToRad = M_PI / 180.0;

rclcpp::Logger logger()
{
  return rclcpp::get_logger("visual_slam.pose_graph");
}

}  // namespace

CeresPoseGraph::CeresPoseGraph(const Params & params)
: params_(params)
{}

void CeresPoseGraph::addKeyframe(size_t keyframe_id, const Eigen::Isometry3d & pose)
{
  if(!params_.enabled || !isFinite(pose) || index_by_id_.count(keyframe_id) > 0)
  {
    return;
  }

  const size_t index = node_ids_.size();
  if(index > 0)
  {
    const Eigen::Isometry3d relative_pose = node_poses_.back().inverse() * pose;
    const double step_m = relative_pose.translation().norm();
    double sigma_scale = 1.0;
    if(params_.odometry_jump_threshold_m > 0.0 && step_m > params_.odometry_jump_threshold_m)
    {
      sigma_scale = std::max(1.0, params_.odometry_jump_sigma_scale);
      RCLCPP_WARN(logger(), "Odometry jump %zu -> %zu (%.1fm): sigma x%.0f", node_ids_.back(), keyframe_id, step_m, sigma_scale);
    }
    edges_.push_back({index - 1, index, relative_pose, sigma_scale * params_.odometry_rotation_sigma_deg * kDegToRad,
                      sigma_scale * params_.odometry_translation_sigma_m, false});
  }
  node_ids_.push_back(keyframe_id);
  node_poses_.push_back(pose);
  index_by_id_.emplace(keyframe_id, index);
}

bool CeresPoseGraph::addLoop(size_t matched_id, size_t current_id, const Eigen::Isometry3d & relative_pose)
{
  const auto matched = index_by_id_.find(matched_id);
  const auto current = index_by_id_.find(current_id);
  if(matched == index_by_id_.end() || current == index_by_id_.end() || !isFinite(relative_pose))
  {
    return false;
  }
  edges_.push_back({matched->second, current->second, relative_pose, params_.loop_rotation_sigma_deg * kDegToRad, params_.loop_translation_sigma_m, true});
  ++pending_loops_;
  return true;
}

std::unordered_map<size_t, Eigen::Isometry3d> CeresPoseGraph::optimize()
{
  if(pending_loops_ == 0)
  {
    return {};
  }

  std::vector<PoseBlock> blocks;
  blocks.reserve(node_poses_.size());
  for(const auto & pose : node_poses_)
  {
    blocks.push_back(toPoseBlock(pose));
  }

  ceres::Problem problem;
  auto * manifold = new PoseManifold();
  for(auto & block : blocks)
  {
    problem.AddParameterBlock(block.data(), 7, manifold);
  }
  problem.SetParameterBlockConstant(blocks.front().data());
  auto * loop_loss = new ceres::HuberLoss(params_.loop_huber_k);
  for(const auto & edge : edges_)
  {
    problem.AddResidualBlock(new RelativePoseCost(edge.relative_pose, edge.rotation_sigma_rad, edge.translation_sigma_m), edge.is_loop ? loop_loss : nullptr,
                             blocks[edge.from_index].data(), blocks[edge.to_index].data());
  }

  ceres::Solver::Options options;
  options.linear_solver_type = ceres::SPARSE_NORMAL_CHOLESKY;
  options.max_num_iterations = params_.max_iterations;
  options.logging_type = ceres::SILENT;
  ceres::Solver::Summary summary;
  ceres::Solve(options, &problem, &summary);

  const bool finite = std::all_of(blocks.begin(), blocks.end(), [](const PoseBlock & block) { return isFinite(toIsometry(block)); });
  if(!summary.IsSolutionUsable() || !finite)
  {
    RCLCPP_WARN(logger(), "Pose graph solve failed, dropping the new loop: %s", summary.message.c_str());
    edges_.resize(edges_.size() - pending_loops_);
    pending_loops_ = 0;
    return {};
  }
  pending_loops_ = 0;

  double max_shift_m = 0.0;
  std::unordered_map<size_t, Eigen::Isometry3d> world_deltas;
  for(size_t i = 0; i < blocks.size(); ++i)
  {
    const Eigen::Isometry3d optimized = toIsometry(blocks[i]);
    const Eigen::Isometry3d delta = optimized * node_poses_[i].inverse();
    max_shift_m = std::max(max_shift_m, (optimized.translation() - node_poses_[i].translation()).norm());
    world_deltas.emplace(node_ids_[i], delta);
    node_poses_[i] = optimized;
  }
  RCLCPP_INFO(logger(), "Pose graph optimized: nodes=%zu edges=%zu iterations=%zu cost=%.3f->%.3f max_shift=%.2fm time_ms=%.1f", blocks.size(), edges_.size(),
              summary.iterations.size(), summary.initial_cost, summary.final_cost, max_shift_m, summary.total_time_in_seconds * 1e3);
  return world_deltas;
}

std::vector<PoseGraphEdge> CeresPoseGraph::edges() const
{
  std::vector<PoseGraphEdge> result;
  result.reserve(edges_.size());
  for(const auto & edge : edges_)
  {
    result.push_back({node_ids_[edge.from_index], node_ids_[edge.to_index], edge.is_loop});
  }
  return result;
}

}  // namespace visual_slam
