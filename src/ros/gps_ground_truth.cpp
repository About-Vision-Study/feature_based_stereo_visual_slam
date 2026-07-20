#include "visual_slam/ros/gps_ground_truth.hpp"

#include <cmath>

#include <geometry_msgs/msg/pose_stamped.hpp>

namespace visual_slam
{

namespace
{
constexpr double kEarthRadiusM = 6378137.0;
constexpr double kDegToRad = M_PI / 180.0;
}  // namespace

GpsGroundTruth::GpsGroundTruth(
  rclcpp::Node & node, const Params & params,
  SlamPoseProvider slam_pose_provider)
: logger_(node.get_logger().get_child("gps_ground_truth")),
  params_(params),
  slam_pose_provider_(std::move(slam_pose_provider))
{
  path_pub_ = node.create_publisher<nav_msgs::msg::Path>(
    params_.path_topic, rclcpp::QoS(1).reliable());
  fix_sub_ = node.create_subscription<sensor_msgs::msg::NavSatFix>(
    params_.fix_topic, rclcpp::SensorDataQoS(),
    std::bind(&GpsGroundTruth::fixCallback, this, std::placeholders::_1));
  if (!params_.imu_topic.empty()) {
    imu_sub_ = node.create_subscription<sensor_msgs::msg::Imu>(
      params_.imu_topic, rclcpp::SensorDataQoS(),
      std::bind(&GpsGroundTruth::imuCallback, this, std::placeholders::_1));
  }
  RCLCPP_INFO(
    logger_,
    "GPS ground truth enabled: fix=\"%s\" imu=\"%s\" -> path=\"%s\" "
    "(first fix becomes map origin, initial heading rotated onto +x)",
    params_.fix_topic.c_str(), params_.imu_topic.c_str(),
    params_.path_topic.c_str());
}

void GpsGroundTruth::imuCallback(const sensor_msgs::msg::Imu::ConstSharedPtr msg)
{
  if (heading_aligned_) {
    return;
  }
  // The OXTS orientation is absolute in ENU, so its very first yaw is the
  // exact initial vehicle heading — unlike the GPS-displacement estimate it
  // is immune to position noise and to the car turning while accelerating.
  const auto & q = msg->orientation;
  const double norm_sq = q.w * q.w + q.x * q.x + q.y * q.y + q.z * q.z;
  if (!std::isfinite(norm_sq) || norm_sq < 1e-9) {
    return;
  }
  const double yaw_rad = std::atan2(
    2.0 * (q.w * q.z + q.x * q.y), 1.0 - 2.0 * (q.y * q.y + q.z * q.z));
  enu_to_map_2d_ = Eigen::Rotation2Dd(-yaw_rad).toRotationMatrix();
  heading_aligned_ = true;
  RCLCPP_INFO(
    logger_,
    "Ground-truth heading aligned from IMU: initial ENU yaw=%.1fdeg mapped "
    "to +x (buffered fixes=%zu)",
    yaw_rad * 180.0 / M_PI, pending_enu_.size());
  for (const auto & [pending_stamp, pending_position] : pending_enu_) {
    appendAlignedPose(pending_stamp, pending_position);
  }
  pending_enu_.clear();
}

Eigen::Vector3d GpsGroundTruth::fixToEnu(
  const sensor_msgs::msg::NavSatFix & msg) const
{
  const double lat0_rad = origin_latitude_deg_ * kDegToRad;
  const double east =
    (msg.longitude - origin_longitude_deg_) * kDegToRad *
    kEarthRadiusM * std::cos(lat0_rad);
  const double north =
    (msg.latitude - origin_latitude_deg_) * kDegToRad * kEarthRadiusM;
  const double up = msg.altitude - origin_altitude_m_;
  return {east, north, up};
}

void GpsGroundTruth::appendAlignedPose(
  double stamp_sec, const Eigen::Vector3d & enu)
{
  const Eigen::Vector2d planar = enu_to_map_2d_ * enu.head<2>();
  geometry_msgs::msg::PoseStamped pose_stamped;
  pose_stamped.header.frame_id = "map";
  pose_stamped.header.stamp =
    rclcpp::Time(static_cast<int64_t>(stamp_sec * 1e9));
  pose_stamped.pose.position.x = planar.x();
  pose_stamped.pose.position.y = planar.y();
  pose_stamped.pose.position.z = enu.z();
  pose_stamped.pose.orientation.w = 1.0;
  path_msg_.poses.push_back(pose_stamped);

  // Running error against the latest SLAM pose (position only; the GPS
  // antenna / camera lever arm puts a ~1m floor under this number).
  if (!slam_pose_provider_) {
    return;
  }
  const auto slam_pose = slam_pose_provider_();
  if (!slam_pose.has_value() ||
    std::abs(slam_pose->first - stamp_sec) > params_.max_time_offset_s)
  {
    return;
  }
  const Eigen::Vector3d ground_truth(planar.x(), planar.y(), enu.z());
  const double error_m = (slam_pose->second - ground_truth).norm();
  ++evaluated_fixes_;
  squared_error_sum_m2_ += error_m * error_m;
  max_error_m_ = std::max(max_error_m_, error_m);
  if (params_.log_every_n > 0 &&
    evaluated_fixes_ % static_cast<size_t>(params_.log_every_n) == 0)
  {
    RCLCPP_INFO(
      logger_,
      "SLAM vs GPS ground truth: current_error=%.2fm rmse=%.2fm max=%.2fm "
      "(pairs=%zu)",
      error_m,
      std::sqrt(squared_error_sum_m2_ / static_cast<double>(evaluated_fixes_)),
      max_error_m_, evaluated_fixes_);
  }
}

void GpsGroundTruth::fixCallback(
  const sensor_msgs::msg::NavSatFix::ConstSharedPtr msg)
{
  if (!std::isfinite(msg->latitude) || !std::isfinite(msg->longitude) ||
    !std::isfinite(msg->altitude) ||
    msg->status.status == sensor_msgs::msg::NavSatStatus::STATUS_NO_FIX)
  {
    return;
  }

  if (!has_origin_) {
    origin_latitude_deg_ = msg->latitude;
    origin_longitude_deg_ = msg->longitude;
    origin_altitude_m_ = msg->altitude;
    has_origin_ = true;
    RCLCPP_INFO(
      logger_, "Ground-truth origin fixed at lat=%.7f lon=%.7f alt=%.2f",
      origin_latitude_deg_, origin_longitude_deg_, origin_altitude_m_);
  }

  const double stamp_sec = rclcpp::Time(msg->header.stamp).seconds();
  const Eigen::Vector3d enu = fixToEnu(*msg);

  if (!heading_aligned_) {
    pending_enu_.emplace_back(stamp_sec, enu);
    if (enu.head<2>().norm() < params_.min_heading_distance_m) {
      return;
    }
    // First fix far enough from the origin defines the initial heading;
    // rotate ENU so that heading lands on map +x.
    const double heading_rad = std::atan2(enu.y(), enu.x());
    enu_to_map_2d_ = Eigen::Rotation2Dd(-heading_rad).toRotationMatrix();
    heading_aligned_ = true;
    RCLCPP_INFO(
      logger_,
      "Ground-truth heading aligned: initial ENU heading=%.1fdeg mapped to +x "
      "(buffered fixes=%zu)",
      heading_rad / kDegToRad, pending_enu_.size());
    for (const auto & [pending_stamp, pending_enu] : pending_enu_) {
      appendAlignedPose(pending_stamp, pending_enu);
    }
    pending_enu_.clear();
  } else {
    appendAlignedPose(stamp_sec, enu);
  }

  path_msg_.header.frame_id = "map";
  path_msg_.header.stamp = msg->header.stamp;
  path_pub_->publish(path_msg_);
}

}  // namespace visual_slam
