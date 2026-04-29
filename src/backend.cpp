#include "visual_slam/backend.hpp"

using gtsam::symbol_shorthand::B;
using gtsam::symbol_shorthand::V;
using gtsam::symbol_shorthand::X;

Backend::Backend(double gravity)
{
  gtsam::ISAM2Params isam_params;
  isam_params.relinearizeThreshold = 0.1;
  isam_params.relinearizeSkip = 1;
  isam_ = std::make_shared<gtsam::ISAM2>(isam_params);

  initImuPreintegrator(gravity);
}

void Backend::initImuPreintegrator(double gravity)
{
  auto imu_params = gtsam::PreintegrationParams::MakeSharedU(gravity);
  imu_params->accelerometerCovariance = gtsam::Matrix33::Identity(3, 3) * std::pow(0.1, 2);
  imu_params->gyroscopeCovariance = gtsam::Matrix33::Identity(3, 3) * std::pow(0.01, 2);
  imu_params->integrationCovariance = gtsam::Matrix33::Identity(3, 3) * std::pow(1e-4, 2);

  current_bias_ = gtsam::imuBias::ConstantBias();
  imu_preintegrator_ = std::make_shared<gtsam::PreintegratedImuMeasurements>(imu_params, current_bias_);
}

void Backend::integrateImu(const sensor_msgs::msg::Imu & msg)
{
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

  imu_preintegrator_->integrateMeasurement(linear_acceleration, angular_velocity, dt);
}

void Backend::pushGpsMeasurement(const sensor_msgs::msg::NavSatFix & msg, const rclcpp::Logger & logger)
{
  if (!gps_origin_initialized_) {
    gps_origin_initialized_ = true;
    gps_trans_.Reset(msg.latitude, msg.longitude, msg.altitude);
    GeographicLib::UTMUPS::Forward(
      msg.latitude, msg.longitude, zone_, northp_, init_x_, init_y_);
    RCLCPP_INFO(
      logger, "GPS origin initialized x=%.3f y=%.3f lat=%.7f lon=%.7f", init_x_, init_y_, msg.latitude,
      msg.longitude);
  }

  double x = 0.0;
  double y = 0.0;
  GeographicLib::UTMUPS::Forward(msg.latitude, msg.longitude, zone_, northp_, x, y);
  x -= init_x_;
  y -= init_y_;

  Eigen::Vector3d trans_local;
  gps_trans_.Forward(msg.latitude, msg.longitude, msg.altitude, trans_local.x(), trans_local.y(), trans_local.z());
  trans_local.x() = x;
  trans_local.y() = y;

  nav_msgs::msg::Odometry gps_odom;
  gps_odom.header = msg.header;
  gps_odom.header.frame_id = "map";
  gps_odom.pose.pose.position.x = trans_local.x();
  gps_odom.pose.pose.position.y = trans_local.y();
  gps_odom.pose.pose.position.z = trans_local.z();

  tf2::Quaternion q;
  q.setRPY(0.0, 0.0, 0.0);
  gps_odom.pose.pose.orientation.x = q.x();
  gps_odom.pose.pose.orientation.y = q.y();
  gps_odom.pose.pose.orientation.z = q.z();
  gps_odom.pose.pose.orientation.w = q.w();

  gps_queue_.push_back(gps_odom);
}

Eigen::Matrix4f Backend::getInitialGuessAndReset(const Eigen::Matrix4f & current_pose)
{
  gtsam::Pose3 start_pose(
    gtsam::Rot3(current_pose.block<3, 3>(0, 0).cast<double>()),
    gtsam::Point3(current_pose.block<3, 1>(0, 3).cast<double>()));
  gtsam::NavState start_state(start_pose, current_velocity_);
  const gtsam::NavState predicted_state = imu_preintegrator_->predict(start_state, current_bias_);

  current_velocity_ = predicted_state.velocity();
  imu_preintegrator_->resetIntegrationAndSetBias(current_bias_);
  return predicted_state.pose().matrix().cast<float>();
}

void Backend::optimizeGraph(const rclcpp::Logger & logger)
{
  if (!is_initialized_) {
    return;
  }

  graph_.add(gtsam::ImuFactor(
    X(state_idx_ - 1), V(state_idx_ - 1), X(state_idx_), V(state_idx_), B(state_idx_ - 1),
    *imu_preintegrator_));

  auto bias_noise = gtsam::noiseModel::Diagonal::Sigmas(gtsam::Vector6::Constant(1e-3));
  graph_.add(gtsam::BetweenFactor<gtsam::imuBias::ConstantBias>(
    B(state_idx_ - 1), B(state_idx_), gtsam::imuBias::ConstantBias(), bias_noise));

  if (!gps_queue_.empty()) {
    const auto gps_msg = gps_queue_.front();
    gps_queue_.pop_front();
    auto gps_noise = gtsam::noiseModel::Diagonal::Sigmas(gtsam::Vector3(0.5, 0.5, 2.0));
    gtsam::Point3 gps_point(
      gps_msg.pose.pose.position.x, gps_msg.pose.pose.position.y, gps_msg.pose.pose.position.z);
    graph_.add(gtsam::GPSFactor(X(state_idx_), gps_point, gps_noise));
    RCLCPP_INFO(logger, "GPS Factor Added at State %d", state_idx_);
  }

  imu_preintegrator_->resetIntegrationAndSetBias(current_bias_);
  ++state_idx_;
}
