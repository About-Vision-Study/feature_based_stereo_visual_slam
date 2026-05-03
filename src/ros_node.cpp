#include "visual_slam/ros_node.hpp"

#include "visual_slam/map_io.hpp"

#include <chrono>
#include <ctime>
#include <filesystem>
#include <functional>

#include <cmath>

#include <geometry_msgs/msg/point.hpp>
#include <pcl/point_cloud.h>
#include <pcl/point_types.h>

namespace
{
std::string shutdownTimestampString()
{
  const auto now = std::chrono::system_clock::now();
  const std::time_t t = std::chrono::system_clock::to_time_t(now);
  std::tm tm_buf{};
  localtime_r(&t, &tm_buf);
  char buf[64];
  std::strftime(buf, sizeof(buf), "%Y%m%d_%H%M%S", &tm_buf);
  return std::string(buf);
}
}  // namespace

RosNode::RosNode(const rclcpp::NodeOptions & options)
: Node("visual_slam", options),
  param_(this),
  tracking_(
    param_.tracking_init_min_frames_, param_.tracking_min_feature_count_, param_.keyframe_distance_m_,
    param_.camera_fx_, param_.camera_fy_, param_.camera_cx_, param_.camera_cy_, param_.gravity_),
  submapping_(param_.submap_window_size_),
  loop_closing_(
    param_.loop_min_inliers_, param_.loop_candidate_distance_m_, param_.loop_lm_max_iterations_)
{
  map_save_root_ = param_.map_save_directory_.empty()
                     ? (std::filesystem::current_path() / "visual_slam_map_dumps").string()
                     : param_.map_save_directory_;

  const rclcpp::QoS qos = param_.paramQosPolicy(param_.history_policy_, param_.reliability_policy_);
  cam_sub_ = create_subscription<sensor_msgs::msg::Image>(
    param_.input_cam_topic_, qos, std::bind(&RosNode::cameraCallback, this, std::placeholders::_1));
  cam_info_sub_ = create_subscription<sensor_msgs::msg::CameraInfo>(
    param_.input_camera_info_topic_, qos,
    std::bind(&RosNode::cameraInfoCallback, this, std::placeholders::_1));
  imu_sub_ = create_subscription<sensor_msgs::msg::Imu>(
    param_.input_imu_topic_, 10, std::bind(&RosNode::imuCallback, this, std::placeholders::_1));

  odometry_pub_ = create_publisher<nav_msgs::msg::Odometry>(param_.output_odometry_topic_, 10);
  pose_pub_ = create_publisher<geometry_msgs::msg::PoseWithCovarianceStamped>(param_.output_pose_topic_, 10);
  map_points_pub_ = create_publisher<sensor_msgs::msg::PointCloud2>(param_.output_map_points_topic_, 10);
  pose_graph_marker_pub_ = create_publisher<visualization_msgs::msg::MarkerArray>(
    param_.output_pose_graph_marker_topic_, 10);
  if (!param_.output_orb_debug_image_topic_.empty()) {
    orb_debug_image_pub_ =
      create_publisher<sensor_msgs::msg::Image>(param_.output_orb_debug_image_topic_, 10);
    RCLCPP_INFO(get_logger(), "Publishing ORB debug overlay on \"%s\"", param_.output_orb_debug_image_topic_.c_str());
  }

  tracking_thread_ = std::thread(&RosNode::trackingLoop, this);
  submapping_thread_ = std::thread(&RosNode::submappingLoop, this);
  loop_closing_thread_ = std::thread(&RosNode::loopClosingLoop, this);

  RCLCPP_INFO(get_logger(), "Visual SLAM node started (tracking/submapping/loop-closing threads)");
}

RosNode::~RosNode()
{
  running_ = false;
  image_cv_.notify_all();
  if (tracking_thread_.joinable()) {
    tracking_thread_.join();
    RCLCPP_INFO(get_logger(), "Tracking thread joined");
  }
  if (submapping_thread_.joinable()) {
    submapping_thread_.join();
    RCLCPP_INFO(get_logger(), "Submapping thread joined");
  }
  if (loop_closing_thread_.joinable()) {
    loop_closing_thread_.join();
    RCLCPP_INFO(get_logger(), "Loop closing thread joined");
  }

  const std::filesystem::path out_dir = std::filesystem::path(map_save_root_) / ("shutdown_" + shutdownTimestampString());
  std::string err;
  if (!saveGlobalMapSnapshot(map_db_, out_dir, &err)) {
    RCLCPP_WARN(get_logger(), "Global map save failed: %s", err.c_str());
  } else {
    RCLCPP_INFO(get_logger(), "Saved global map to \"%s\"", out_dir.string().c_str());
  }
}

void RosNode::cameraInfoCallback(const sensor_msgs::msg::CameraInfo::SharedPtr msg)
{
  if (msg->k.size() < 9) {
    RCLCPP_WARN_THROTTLE(get_logger(), *get_clock(), 5000, "CameraInfo.k has insufficient length");
    return;
  }

  constexpr double skew_eps = 1e-6;
  if (std::abs(msg->k[1]) > skew_eps || std::abs(msg->k[3]) > skew_eps) {
    RCLCPP_WARN_THROTTLE(
      get_logger(), *get_clock(), 10000,
      "CameraInfo reports non-zero skew; tracking assumes fx, fy, cx, cy from K only (skew ignored).");
  }

  const double fx = msg->k[0];
  const double fy = msg->k[4];
  const double cx = msg->k[2];
  const double cy = msg->k[5];

  if (!(fx > 1e-6 && fy > 1e-6 && std::isfinite(cx) && std::isfinite(cy))) {
    RCLCPP_WARN_THROTTLE(get_logger(), *get_clock(), 5000, "CameraInfo contained invalid intrinsic values");
    return;
  }

  tracking_.setCameraIntrinsics(fx, fy, cx, cy);

  if (!camera_intrinsics_logged_) {
    RCLCPP_INFO(
      get_logger(), "Camera intrinsics from CameraInfo (fx fy cx cy): %.4f %.4f %.4f %.4f", fx, fy, cx, cy);
    camera_intrinsics_logged_ = true;
  }
}

void RosNode::cameraCallback(const sensor_msgs::msg::Image::SharedPtr msg)
{
  std::lock_guard<std::mutex> lock(image_mutex_);
  image_queue_.push_back(msg);
  if (image_queue_.size() > 5) {
    image_queue_.pop_front();
  }
  image_cv_.notify_one();
}

void RosNode::imuCallback(const sensor_msgs::msg::Imu::SharedPtr msg)
{
  tracking_.integrateImu(*msg);
}

void RosNode::trackingLoop()
{
  Eigen::Isometry3d current_pose = Eigen::Isometry3d::Identity();
  while (running_ && rclcpp::ok()) {
    sensor_msgs::msg::Image::SharedPtr image_msg;
    {
      std::unique_lock<std::mutex> lock(image_mutex_);
      image_cv_.wait(lock, [&]() { return !running_ || !image_queue_.empty(); });
      if (!running_) {
        return;
      }
      image_msg = image_queue_.front();
      image_queue_.pop_front();
    }

    const bool emit_orb_overlay = static_cast<bool>(orb_debug_image_pub_);
    const Frame frame =
      tracking_.processImageFrame(*image_msg, current_pose, map_db_, emit_orb_overlay);
    current_pose = frame.pose;
    if (orb_debug_image_pub_) {
      sensor_msgs::msg::Image dbg;
      if (tracking_.takeOrbDebugOverlay(dbg)) {
        orb_debug_image_pub_->publish(std::move(dbg));
      }
    }
    if (!tracking_.isInitialized()) {
      RCLCPP_WARN_THROTTLE(
        get_logger(), *get_clock(), 2500,
        "Waiting for two-view initialization (no map_points until epipolar init succeeds). stage=%s | "
        "Check: Image encoding/color, matching camera_info for this image topic, QoS matching bag publisher, baseline/motion.",
        tracking_.lastInitializationStage().c_str());
    }
    publishCurrentState(image_msg->header.stamp, current_pose);
    publishDebugMap(image_msg->header.stamp);
  }
}

void RosNode::submappingLoop()
{
  using namespace std::chrono_literals;
  while (running_ && rclcpp::ok()) {
    submapping_.runFullBundleAdjustment(map_db_);
    std::this_thread::sleep_for(250ms);
  }
}

void RosNode::loopClosingLoop()
{
  using namespace std::chrono_literals;
  while (running_ && rclcpp::ok()) {
    loop_closing_.runOnce(map_db_);
    std::this_thread::sleep_for(400ms);
  }
}

void RosNode::publishCurrentState(const rclcpp::Time & stamp, const Eigen::Isometry3d & pose)
{
  publishOdomData(stamp, "map", "base_link", pose.matrix().cast<float>(), odometry_pub_);

  Eigen::Matrix<double, 6, 6> covariance = Eigen::Matrix<double, 6, 6>::Identity() * 0.01;
  publishPoseWithCovarianceData(stamp, "map", pose.matrix().cast<float>(), covariance, pose_pub_);
}

void RosNode::publishDebugMap(const rclcpp::Time & stamp)
{
  auto cloud = pcl::make_shared<pcl::PointCloud<pcl::PointXYZ>>();
  const auto map_points = map_db_.allMapPoints();
  cloud->points.reserve(map_points.size());
  for (const auto & point : map_points) {
    cloud->points.emplace_back(
      static_cast<float>(point.position.x()), static_cast<float>(point.position.y()),
      static_cast<float>(point.position.z()));
  }
  publishScanData(stamp, "map", cloud, map_points_pub_);

  visualization_msgs::msg::MarkerArray marker_array;
  visualization_msgs::msg::Marker node_marker;
  node_marker.header.frame_id = "map";
  node_marker.header.stamp = stamp;
  node_marker.ns = "pose_graph";
  node_marker.id = 0;
  node_marker.type = visualization_msgs::msg::Marker::SPHERE_LIST;
  node_marker.action = visualization_msgs::msg::Marker::ADD;
  node_marker.scale.x = 0.18;
  node_marker.scale.y = 0.18;
  node_marker.scale.z = 0.18;
  node_marker.color.r = 0.1F;
  node_marker.color.g = 0.9F;
  node_marker.color.b = 0.2F;
  node_marker.color.a = 0.9F;

  const auto keyframes = map_db_.allKeyframes();
  for (const auto & kf : keyframes) {
    geometry_msgs::msg::Point p;
    p.x = kf.pose.translation().x();
    p.y = kf.pose.translation().y();
    p.z = kf.pose.translation().z();
    node_marker.points.push_back(p);
  }

  visualization_msgs::msg::Marker edge_marker;
  edge_marker.header.frame_id = "map";
  edge_marker.header.stamp = stamp;
  edge_marker.ns = "pose_graph";
  edge_marker.id = 1;
  edge_marker.type = visualization_msgs::msg::Marker::LINE_LIST;
  edge_marker.action = visualization_msgs::msg::Marker::ADD;
  edge_marker.scale.x = 0.05;
  edge_marker.color.r = 0.9F;
  edge_marker.color.g = 0.3F;
  edge_marker.color.b = 0.1F;
  edge_marker.color.a = 0.95F;

  const auto edges = map_db_.poseGraphEdges();
  for (const auto & edge : edges) {
    if (edge.from >= keyframes.size() || edge.to >= keyframes.size()) {
      continue;
    }
    geometry_msgs::msg::Point p_from;
    p_from.x = keyframes[edge.from].pose.translation().x();
    p_from.y = keyframes[edge.from].pose.translation().y();
    p_from.z = keyframes[edge.from].pose.translation().z();

    geometry_msgs::msg::Point p_to;
    p_to.x = keyframes[edge.to].pose.translation().x();
    p_to.y = keyframes[edge.to].pose.translation().y();
    p_to.z = keyframes[edge.to].pose.translation().z();

    edge_marker.points.push_back(p_from);
    edge_marker.points.push_back(p_to);
  }

  marker_array.markers.push_back(node_marker);
  marker_array.markers.push_back(edge_marker);
  pose_graph_marker_pub_->publish(marker_array);
}
