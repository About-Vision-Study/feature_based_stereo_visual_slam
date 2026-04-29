#include "visual_slam/ros_node.hpp"
#include <functional>

RosNode::RosNode(const rclcpp::NodeOptions & options)
: Node("visual_slam", options), param_(this), backend_(param_.gravity_)
{
  const rclcpp::QoS qos = param_.paramQosPolicy(param_.historyPolicy_, param_.reliabilityPolicy_);

  lidar_sub_ = create_subscription<sensor_msgs::msg::PointCloud2>(
    param_.input_lidar_topic_, qos, std::bind(&RosNode::lidarCallback, this, std::placeholders::_1));
  cam_sub_ = create_subscription<sensor_msgs::msg::Image>(
    param_.input_cam_topic_, 10, std::bind(&RosNode::cameraCallback, this, std::placeholders::_1));
  fix_sub_ = create_subscription<sensor_msgs::msg::NavSatFix>(
    param_.input_fix_topic_, 10, std::bind(&RosNode::fixCallback, this, std::placeholders::_1));
  imu_sub_ = create_subscription<sensor_msgs::msg::Imu>(
    param_.input_imu_topic_, 10, std::bind(&RosNode::imuCallback, this, std::placeholders::_1));

  odometry_pub_ = create_publisher<nav_msgs::msg::Odometry>(param_.output_odometry_topic_, 10);
  pose_pub_ = create_publisher<geometry_msgs::msg::PoseWithCovarianceStamped>(param_.output_pose_topic_, 10);

  RCLCPP_INFO(get_logger(), "RosNode initialized with Frontend/Backend architecture");
}

void RosNode::lidarCallback(const sensor_msgs::msg::PointCloud2::SharedPtr msg)
{
  current_pose_ = frontend_.processLidarFrame(*msg, current_pose_, backend_);
  backend_.optimizeGraph(get_logger());
  publishCurrentState(msg->header.stamp);
}

void RosNode::cameraCallback(const sensor_msgs::msg::Image::SharedPtr msg)
{
  current_pose_ = frontend_.processCameraFrame(*msg, current_pose_, backend_);
  backend_.optimizeGraph(get_logger());
  publishCurrentState(msg->header.stamp);
}

void RosNode::fixCallback(const sensor_msgs::msg::NavSatFix::SharedPtr msg)
{
  backend_.pushGpsMeasurement(*msg, get_logger());
}

void RosNode::imuCallback(const sensor_msgs::msg::Imu::SharedPtr msg)
{
  backend_.integrateImu(*msg);
}

void RosNode::publishCurrentState(const rclcpp::Time & stamp)
{
  publishOdomData(stamp, "map", "base_link", current_pose_, odometry_pub_);

  Eigen::Matrix<double, 6, 6> covariance = Eigen::Matrix<double, 6, 6>::Identity() * 0.01;
  publishPoseWithCovarianceData(stamp, "map", current_pose_, covariance, pose_pub_);
}
