#pragma once

#include <deque>
#include <memory>

#include <Eigen/Dense>

#include <GeographicLib/LocalCartesian.hpp>
#include <GeographicLib/UTMUPS.hpp>

#include <gtsam/geometry/Pose3.h>
#include <gtsam/inference/Symbol.h>
#include <gtsam/navigation/CombinedImuFactor.h>
#include <gtsam/navigation/GPSFactor.h>
#include <gtsam/navigation/ImuFactor.h>
#include <gtsam/navigation/NavState.h>
#include <gtsam/nonlinear/ISAM2.h>
#include <gtsam/nonlinear/NonlinearFactorGraph.h>
#include <gtsam/nonlinear/Values.h>
#include <gtsam/slam/BetweenFactor.h>

#include <nav_msgs/msg/odometry.hpp>
#include <rclcpp/rclcpp.hpp>
#include <sensor_msgs/msg/imu.hpp>
#include <sensor_msgs/msg/nav_sat_fix.hpp>
#include <tf2/LinearMath/Quaternion.h>

class Backend
{
public:
  explicit Backend(double gravity);

  void integrateImu(const sensor_msgs::msg::Imu & msg);
  void pushGpsMeasurement(const sensor_msgs::msg::NavSatFix & msg, const rclcpp::Logger & logger);

  Eigen::Matrix4f getInitialGuessAndReset(const Eigen::Matrix4f & current_pose);
  void optimizeGraph(const rclcpp::Logger & logger);

private:
  void initImuPreintegrator(double gravity);

  std::deque<nav_msgs::msg::Odometry> gps_queue_;
  GeographicLib::LocalCartesian gps_trans_;

  int state_idx_{0};
  bool is_initialized_{false};

  gtsam::NonlinearFactorGraph graph_;
  gtsam::Values initial_values_;
  std::shared_ptr<gtsam::ISAM2> isam_;

  std::shared_ptr<gtsam::PreintegratedImuMeasurements> imu_preintegrator_;
  gtsam::imuBias::ConstantBias current_bias_;
  gtsam::Vector3 current_velocity_{gtsam::Vector3::Zero()};
  double last_imu_time_{-1.0};

  bool gps_origin_initialized_{false};
  double init_x_{0.0};
  double init_y_{0.0};
  int zone_{0};
  bool northp_{false};
};
