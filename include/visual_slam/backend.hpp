#pragma once

#include <Eigen/Dense>
#include <mutex>
#include <vector>
#include <gtsam/geometry/Pose3.h>
#include <gtsam/navigation/ImuFactor.h>
#include <gtsam/navigation/NavState.h>
#include <memory>

#include <sensor_msgs/msg/imu.hpp>

#include "visual_slam/slam_types.hpp"

class Backend
{
public:
  explicit Backend(double gravity);

  void integrateImu(const sensor_msgs::msg::Imu & msg);
  gtsam::Pose3 consumePosePrediction();
  std::vector<gtsam::Pose3> optimizePoseGraphLM(
    const std::vector<Keyframe> & keyframes, const std::vector<PoseGraphEdge> & edges, int max_iterations) const;

private:
  std::shared_ptr<gtsam::PreintegratedImuMeasurements> preintegrated_imu_;
  gtsam::imuBias::ConstantBias current_bias_;
  mutable std::mutex mutex_;
  double last_imu_time_{-1.0};
};
