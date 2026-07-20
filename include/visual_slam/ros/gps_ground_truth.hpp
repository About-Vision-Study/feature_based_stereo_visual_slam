#pragma once

#include <functional>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include <Eigen/Dense>
#include <nav_msgs/msg/path.hpp>
#include <rclcpp/rclcpp.hpp>
#include <sensor_msgs/msg/imu.hpp>
#include <sensor_msgs/msg/nav_sat_fix.hpp>

namespace visual_slam
{

/**
 * Turns NavSatFix messages into a ground-truth trajectory expressed in the
 * SLAM map frame: the first fix becomes the origin (0,0,0) and the initial
 * driving direction (first fix displaced by min_heading_distance_m) is
 * rotated onto +x, matching the visual odometry convention of starting at
 * identity facing forward. Publishes the trajectory as nav_msgs/Path and
 * logs the running position error / RMSE against the latest SLAM pose.
 *
 * Evaluation-only: nothing here feeds back into estimation.
 */
class GpsGroundTruth
{
public:
  struct Params
  {
    std::string fix_topic{"/kitti/oxts/gps/fix"};
    /** Absolute-orientation IMU used for the initial heading; empty string
     *  falls back to the GPS-displacement heading. */
    std::string imu_topic{"/kitti/oxts/imu"};
    std::string path_topic{"/visual_slam/ground_truth/path"};
    /** Horizontal displacement that defines the initial heading when no IMU
     *  orientation is available. */
    double min_heading_distance_m{1.5};
    /** Max |t_gps - t_slam| for a pose pair to count toward the error log. */
    double max_time_offset_s{0.15};
    /** Log the running error once every this many evaluated fixes. */
    int log_every_n{20};
  };

  /** Returns (stamp_sec, map-frame position) of the latest SLAM pose. */
  using SlamPoseProvider =
    std::function<std::optional<std::pair<double, Eigen::Vector3d>>()>;

  GpsGroundTruth(
    rclcpp::Node & node, const Params & params,
    SlamPoseProvider slam_pose_provider);

private:
  void fixCallback(const sensor_msgs::msg::NavSatFix::ConstSharedPtr msg);
  void imuCallback(const sensor_msgs::msg::Imu::ConstSharedPtr msg);
  /** ENU offset of one fix relative to the origin fix (equirectangular). */
  Eigen::Vector3d fixToEnu(const sensor_msgs::msg::NavSatFix & msg) const;
  void appendAlignedPose(double stamp_sec, const Eigen::Vector3d & enu);

  rclcpp::Logger logger_;
  Params params_;
  SlamPoseProvider slam_pose_provider_;
  rclcpp::Subscription<sensor_msgs::msg::NavSatFix>::SharedPtr fix_sub_;
  rclcpp::Subscription<sensor_msgs::msg::Imu>::SharedPtr imu_sub_;
  rclcpp::Publisher<nav_msgs::msg::Path>::SharedPtr path_pub_;

  bool has_origin_{false};
  double origin_latitude_deg_{0.0};
  double origin_longitude_deg_{0.0};
  double origin_altitude_m_{0.0};

  bool heading_aligned_{false};
  Eigen::Matrix2d enu_to_map_2d_{Eigen::Matrix2d::Identity()};
  /** Fixes buffered (stamp, ENU) until the heading is observable. */
  std::vector<std::pair<double, Eigen::Vector3d>> pending_enu_;

  nav_msgs::msg::Path path_msg_;
  size_t evaluated_fixes_{0};
  double squared_error_sum_m2_{0.0};
  double max_error_m_{0.0};
};

}  // namespace visual_slam
