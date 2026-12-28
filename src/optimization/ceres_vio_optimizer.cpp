#include "visual_slam/optimization/ceres_vio_optimizer.hpp"

#include <algorithm>
#include <unordered_map>

#include <ceres/ceres.h>
#include <rclcpp/logging.hpp>

#include "visual_slam/optimization/ceres_costs.hpp"

namespace visual_slam
{

namespace
{

constexpr int kStateSize = 15;
constexpr int kGravitySize = 2;

MotionBlock toMotionBlock(const NavState & state)
{
  MotionBlock block;
  Eigen::Map<Eigen::Matrix<double, 9, 1>> motion(block.data());
  motion << state.velocity, state.gyro_bias, state.accel_bias;
  return block;
}

NavState toNavState(const PoseBlock & pose, const MotionBlock & motion)
{
  return {toIsometry(pose), Eigen::Vector3d(motion.data()), Eigen::Vector3d(motion.data() + 3), Eigen::Vector3d(motion.data() + 6)};
}

}  // namespace

/** Parameter blocks of a window plus the Ceres problem connecting them. */
struct CeresVioOptimizer::Graph
{
  Graph(const CeresVioOptimizer & owner, const VioWindow & window)
  : owner(owner),
    window(window),
    gravity(window.gravity)
  {
    for(const auto & frame : window.frames)
    {
      index_by_id.emplace(frame.id, poses.size());
      poses.push_back(toPoseBlock(frame.state.pose));
      motions.push_back(toMotionBlock(frame.state));
    }
    for(const auto & landmark : window.landmarks)
    {
      points.push_back(landmark.position);
    }
    auto * manifold = new PoseManifold();
    for(auto & pose : poses)
    {
      problem.AddParameterBlock(pose.data(), 7, manifold);
    }
    for(auto & motion : motions)
    {
      problem.AddParameterBlock(motion.data(), 9);
    }
    problem.AddParameterBlock(gravity.data(), 3, new GravityManifold());
  }

  void addPrior()
  {
    std::vector<double *> blocks;
    for(size_t i = 0; i < window.prior.states.size(); ++i)
    {
      blocks.push_back(poses[i].data());
      blocks.push_back(motions[i].data());
    }
    blocks.push_back(gravity.data());
    problem.AddResidualBlock(new VioPriorCost(window.prior), nullptr, blocks);
  }

  /** IMU factor from the previous frame to frame `index`. */
  void addImu(size_t index)
  {
    problem.AddResidualBlock(new ImuCost(window.frames[index].imu, owner.noise_), nullptr, poses[index - 1].data(), motions[index - 1].data(),
                             poses[index].data(), motions[index].data(), gravity.data());
  }

  void addLandmark(size_t index)
  {
    for(const auto & observation : window.landmarks[index].observations)
    {
      const RigCamera & camera = owner.rig_[observation.view];
      problem.AddResidualBlock(new StereoReprojectionCost(observation, camera.stereo, camera.optical_from_imu), new ceres::HuberLoss(owner.params_.huber_k),
                               poses[index_by_id.at(observation.keyframe_id)].data(), points[index].data());
    }
  }

  const CeresVioOptimizer & owner;
  const VioWindow & window;
  std::unordered_map<size_t, size_t> index_by_id;
  std::vector<PoseBlock> poses;
  std::vector<MotionBlock> motions;
  Eigen::Vector3d gravity;
  std::vector<Eigen::Vector3d> points;
  ceres::Problem problem;
};

CeresVioOptimizer::CeresVioOptimizer(const Params & params, const ImuNoise & noise, const CameraRig & rig)
: params_(params),
  noise_(noise),
  rig_(rig)
{}

bool CeresVioOptimizer::solve(VioWindow & window) const
{
  Graph graph(*this, window);
  graph.addPrior();
  for(size_t i = 1; i < window.frames.size(); ++i)
  {
    graph.addImu(i);
  }
  auto * ordering = new ceres::ParameterBlockOrdering();
  for(size_t i = 0; i < window.landmarks.size(); ++i)
  {
    graph.addLandmark(i);
    if(!window.landmarks[i].observations.empty())
    {
      ordering->AddElementToGroup(graph.points[i].data(), 0);
    }
  }
  for(size_t i = 0; i < window.frames.size(); ++i)
  {
    ordering->AddElementToGroup(graph.poses[i].data(), 1);
    ordering->AddElementToGroup(graph.motions[i].data(), 1);
  }
  ordering->AddElementToGroup(graph.gravity.data(), 1);

  ceres::Solver::Options options;
  options.linear_solver_type = ceres::DENSE_SCHUR;
  options.linear_solver_ordering.reset(ordering);
  options.max_num_iterations = params_.max_iterations;
  options.num_threads = 2;
  options.logging_type = ceres::SILENT;
  ceres::Solver::Summary summary;
  ceres::Solve(options, &graph.problem, &summary);

  std::vector<NavState> states;
  for(size_t i = 0; i < window.frames.size(); ++i)
  {
    states.push_back(toNavState(graph.poses[i], graph.motions[i]));
  }
  if(!summary.IsSolutionUsable() || !graph.gravity.allFinite() ||
     !std::all_of(states.begin(), states.end(), [](const NavState & state) { return state.finite(); }))
  {
    return false;
  }
  for(size_t i = 0; i < window.frames.size(); ++i)
  {
    window.frames[i].state = states[i];
  }
  for(size_t i = 0; i < window.landmarks.size(); ++i)
  {
    window.landmarks[i].position = graph.points[i];
  }
  window.gravity = graph.gravity;
  return true;
}

void CeresVioOptimizer::marginalizeOldest(VioWindow & window) const
{
  if(window.frames.size() < 2)
  {
    return;
  }
  const size_t oldest = window.frames.front().id;
  const auto seen_by_oldest = [oldest](const Observation & observation) { return observation.keyframe_id == oldest; };

  // Landmarks still seen by the newest frame live on without their oldest observation; the rest of what the oldest frame saw is absorbed.
  const size_t newest = window.frames.back().id;
  std::vector<size_t> absorbed;
  for(size_t i = 0; i < window.landmarks.size(); ++i)
  {
    const auto & observations = window.landmarks[i].observations;
    const bool alive = std::any_of(observations.begin(), observations.end(), [newest](const Observation & o) { return o.keyframe_id == newest; });
    if(!alive && observations.size() >= 2 && std::any_of(observations.begin(), observations.end(), seen_by_oldest))
    {
      absorbed.push_back(i);
    }
  }

  Graph graph(*this, window);
  graph.addPrior();
  graph.addImu(1);
  ceres::Problem::EvaluateOptions options;
  for(size_t i = 0; i < window.frames.size(); ++i)
  {
    options.parameter_blocks.push_back(graph.poses[i].data());
    options.parameter_blocks.push_back(graph.motions[i].data());
  }
  options.parameter_blocks.push_back(graph.gravity.data());
  for(const size_t index : absorbed)
  {
    graph.addLandmark(index);
    options.parameter_blocks.push_back(graph.points[index].data());
  }
  std::vector<double> residuals;
  ceres::CRSMatrix sparse;
  graph.problem.Evaluate(options, nullptr, &residuals, nullptr, &sparse);

  // Normal equations of the frames; every landmark is eliminated on its own.
  const int state_size = static_cast<int>(window.frames.size()) * kStateSize + kGravitySize;
  Eigen::MatrixXd H = Eigen::MatrixXd::Zero(state_size, state_size);
  Eigen::VectorXd b = Eigen::VectorXd::Zero(state_size);
  std::vector<Eigen::Matrix3d> H_ll(absorbed.size(), Eigen::Matrix3d::Zero());
  std::vector<Eigen::Vector3d> b_l(absorbed.size(), Eigen::Vector3d::Zero());
  std::vector<Eigen::MatrixXd> H_sl(absorbed.size(), Eigen::MatrixXd::Zero(state_size, 3));
  for(int row = 0; row < sparse.num_rows; ++row)
  {
    const double residual = residuals[static_cast<size_t>(row)];
    for(int a = sparse.rows[row]; a < sparse.rows[row + 1]; ++a)
    {
      const int column = sparse.cols[a];
      const bool is_state = column < state_size;
      const size_t landmark = is_state ? 0 : static_cast<size_t>((column - state_size) / 3);
      const int offset = is_state ? 0 : (column - state_size) % 3;
      (is_state ? b(column) : b_l[landmark](offset)) += sparse.values[a] * residual;
      for(int c = sparse.rows[row]; c < sparse.rows[row + 1]; ++c)
      {
        const double product = sparse.values[a] * sparse.values[c];
        const int other = sparse.cols[c];
        if(is_state && other < state_size)
        {
          H(column, other) += product;
        }
        else if(!is_state && other < state_size)
        {
          H_sl[landmark](other, offset) += product;
        }
        else if(!is_state)
        {
          H_ll[landmark](offset, (other - state_size) % 3) += product;
        }
      }
    }
  }
  for(size_t i = 0; i < absorbed.size(); ++i)
  {
    // A direction the observations leave free (the depth of a far point) carries no information and is skipped.
    const Eigen::SelfAdjointEigenSolver<Eigen::Matrix3d> eigen(H_ll[i]);
    const Eigen::Vector3d values = eigen.eigenvalues();
    const Eigen::Vector3d inverse = (values.array() > 1e-9 * std::max(1e-9, values(2))).select(values.cwiseInverse(), 0.0);
    const Eigen::MatrixXd gain = H_sl[i] * eigen.eigenvectors() * inverse.asDiagonal() * eigen.eigenvectors().transpose();
    H.noalias() -= gain * H_sl[i].transpose();
    b.noalias() -= gain * b_l[i];
  }

  const int kept = state_size - kStateSize;
  const Eigen::Matrix<double, kStateSize, kStateSize> H_oldest = H.topLeftCorner<kStateSize, kStateSize>();
  const Eigen::LDLT<Eigen::Matrix<double, kStateSize, kStateSize>> oldest_ldlt(0.5 * (H_oldest + H_oldest.transpose()));
  const Eigen::MatrixXd gain = oldest_ldlt.solve(H.topRightCorner(kStateSize, kept)).transpose();
  Eigen::MatrixXd H_kept = H.bottomRightCorner(kept, kept) - gain * H.topRightCorner(kStateSize, kept);
  const Eigen::VectorXd b_kept = b.tail(kept) - gain * b.head<kStateSize>();
  H_kept = 0.5 * (H_kept + H_kept.transpose()).eval();

  // H = J^T J and b = J^T r, without the directions that nothing constrains yet.
  const Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> eigen(H_kept);
  const Eigen::VectorXd values = eigen.eigenvalues();
  std::vector<Eigen::Index> informative;
  for(Eigen::Index i = 0; i < values.size(); ++i)
  {
    if(values(i) > 1e-8)
    {
      informative.push_back(i);
    }
  }
  if(!values.allFinite() || informative.empty())
  {
    RCLCPP_WARN(rclcpp::get_logger("visual_slam.vio"), "Marginalization failed; keeping the old prior");
    return;
  }
  VioPrior prior;
  prior.gravity = window.gravity;
  prior.jacobian.resize(static_cast<Eigen::Index>(informative.size()), kept);
  prior.residual.resize(static_cast<Eigen::Index>(informative.size()));
  for(size_t i = 0; i < informative.size(); ++i)
  {
    const auto row = static_cast<Eigen::Index>(i);
    const double root = std::sqrt(values(informative[i]));
    prior.jacobian.row(row) = root * eigen.eigenvectors().col(informative[i]).transpose();
    prior.residual(row) = eigen.eigenvectors().col(informative[i]).dot(b_kept) / root;
  }
  for(size_t i = 1; i < window.frames.size(); ++i)
  {
    prior.states.push_back(window.frames[i].state);
  }

  window.prior = std::move(prior);
  window.frames.erase(window.frames.begin());
  window.frames.front().imu = ImuPreintegration();
  std::vector<MapPoint> landmarks;
  for(size_t i = 0; i < window.landmarks.size(); ++i)
  {
    auto & observations = window.landmarks[i].observations;
    observations.erase(std::remove_if(observations.begin(), observations.end(), seen_by_oldest), observations.end());
    if(!observations.empty() && !std::binary_search(absorbed.begin(), absorbed.end(), i))
    {
      landmarks.push_back(std::move(window.landmarks[i]));
    }
  }
  window.landmarks = std::move(landmarks);
}

}  // namespace visual_slam
