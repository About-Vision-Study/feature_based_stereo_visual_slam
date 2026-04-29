#include "visual_slam/backend.hpp"

#include <gtsam/inference/Symbol.h>
#include <gtsam/nonlinear/LevenbergMarquardtOptimizer.h>
#include <gtsam/nonlinear/NonlinearFactorGraph.h>
#include <gtsam/nonlinear/Values.h>
#include <gtsam/slam/BetweenFactor.h>

Backend::Backend(double gravity)
{
  auto imu_params = gtsam::PreintegrationParams::MakeSharedU(static_cast<double>(gravity));
  imu_params->accelerometerCovariance = gtsam::Matrix33::Identity(3, 3) * std::pow(0.1, 2);
  imu_params->gyroscopeCovariance = gtsam::Matrix33::Identity(3, 3) * std::pow(0.01, 2);
  imu_params->integrationCovariance = gtsam::Matrix33::Identity(3, 3) * std::pow(1e-4, 2);
  preintegrated_imu_ = std::make_shared<gtsam::PreintegratedImuMeasurements>(imu_params, current_bias_);
}

void Backend::integrateImu(const sensor_msgs::msg::Imu & msg)
{
  std::lock_guard<std::mutex> lock(mutex_);
  const double current_time = msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9;
  if (last_imu_time_ < 0.0) {
    last_imu_time_ = current_time;
    return;
  }

  const double dt = current_time - last_imu_time_;
  last_imu_time_ = current_time;
  if (dt <= 0.0) {
    return;
  }

  const Eigen::Vector3d linear_acceleration(
    msg.linear_acceleration.x, msg.linear_acceleration.y, msg.linear_acceleration.z);
  const Eigen::Vector3d angular_velocity(
    msg.angular_velocity.x, msg.angular_velocity.y, msg.angular_velocity.z);

  preintegrated_imu_->integrateMeasurement(linear_acceleration, angular_velocity, dt);
}

gtsam::Pose3 Backend::consumePosePrediction()
{
  std::lock_guard<std::mutex> lock(mutex_);
  gtsam::NavState initial_state(gtsam::Pose3(), gtsam::Vector3::Zero());
  const gtsam::NavState predicted = preintegrated_imu_->predict(initial_state, current_bias_);
  preintegrated_imu_->resetIntegrationAndSetBias(current_bias_);
  return predicted.pose();
}

std::vector<gtsam::Pose3> Backend::optimizePoseGraphLM(
  const std::vector<Keyframe> & keyframes, const std::vector<PoseGraphEdge> & edges, int max_iterations) const
{
  if (keyframes.empty()) {
    return {};
  }

  gtsam::NonlinearFactorGraph graph;
  gtsam::Values initial_values;
  std::vector<gtsam::Pose3> optimized;
  optimized.reserve(keyframes.size());

  auto prior_noise = gtsam::noiseModel::Diagonal::Sigmas(
    (gtsam::Vector(6) << 1e-4, 1e-4, 1e-4, 1e-3, 1e-3, 1e-3).finished());
  const auto & first = keyframes.front();
  graph.add(
    gtsam::PriorFactor<gtsam::Pose3>(gtsam::Symbol('x', first.id), gtsam::Pose3(first.pose.matrix()),
    prior_noise));

  for (const auto & kf : keyframes) {
    initial_values.insert(gtsam::Symbol('x', kf.id), gtsam::Pose3(kf.pose.matrix()));
  }

  auto between_noise = gtsam::noiseModel::Diagonal::Sigmas(
    (gtsam::Vector(6) << 0.03, 0.03, 0.03, 0.1, 0.1, 0.1).finished());
  for (const auto & edge : edges) {
    graph.add(gtsam::BetweenFactor<gtsam::Pose3>(
      gtsam::Symbol('x', edge.from), gtsam::Symbol('x', edge.to), edge.relative_pose, between_noise));
  }

  gtsam::LevenbergMarquardtParams params;
  params.maxIterations = max_iterations;
  gtsam::LevenbergMarquardtOptimizer optimizer(graph, initial_values, params);
  const gtsam::Values result = optimizer.optimize();

  for (const auto & kf : keyframes) {
    optimized.push_back(result.at<gtsam::Pose3>(gtsam::Symbol('x', kf.id)));
  }
  return optimized;
}
