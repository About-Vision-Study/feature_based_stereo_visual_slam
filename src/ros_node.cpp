#include "visual_slam/ros_node.hpp"

#include "visual_slam/map_io.hpp"

#include <Eigen/Dense>
#include <Eigen/Geometry>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <ctime>
#include <cstring>
#include <filesystem>

#include <geometry_msgs/msg/point.hpp>
#include <opencv2/calib3d.hpp>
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

bool projection34FromCameraInfo(const sensor_msgs::msg::CameraInfo & msg, cv::Mat & P34)
{
  if (msg.p.size() >= 12 && std::abs(msg.p[0]) > 1e-9) {
    P34.create(3, 4, CV_64F);
    for (int i = 0; i < 12; ++i) {
      P34.at<double>(i / 4, i % 4) = msg.p[static_cast<size_t>(i)];
    }
    return true;
  }
  if (msg.k.size() >= 9) {
    P34 = cv::Mat::zeros(3, 4, CV_64F);
    P34.at<double>(0, 0) = msg.k[0];
    P34.at<double>(0, 2) = msg.k[2];
    P34.at<double>(1, 1) = msg.k[4];
    P34.at<double>(1, 2) = msg.k[5];
    P34.at<double>(2, 2) = 1.0;
    return true;
  }
  return false;
}

bool k33FromCameraInfo(const sensor_msgs::msg::CameraInfo & msg, Eigen::Matrix3d & K)
{
  if (msg.k.size() < 9) {
    return false;
  }
  K << msg.k[0], msg.k[1], msg.k[2],
       msg.k[3], msg.k[4], msg.k[5],
       msg.k[6], msg.k[7], msg.k[8];
  return true;
}

void mat34EigenToCv(const Eigen::Matrix<double, 3, 4> & P, cv::Mat & out)
{
  out.create(3, 4, CV_64F);
  for (int r = 0; r < 3; ++r) {
    for (int c = 0; c < 4; ++c) {
      out.at<double>(r, c) = P(r, c);
    }
  }
}

std::vector<cv::DMatch> stereoOrbMatches(
  const std::vector<cv::KeyPoint> & kpl, const std::vector<cv::KeyPoint> & kpr, const cv::Mat & dl,
  const cv::Mat & dr, double max_vertical_px)
{
  if (dl.empty() || dr.empty()) {
    return {};
  }
  cv::BFMatcher matcher(cv::NORM_HAMMING, true);
  std::vector<cv::DMatch> matches;
  matcher.match(dl, dr, matches);
  std::sort(matches.begin(), matches.end(), [](const auto & a, const auto & b) { return a.distance < b.distance; });

  std::vector<cv::DMatch> filtered;
  filtered.reserve(matches.size());
  for (const auto & m : matches) {
    const auto & pl = kpl[static_cast<size_t>(m.queryIdx)].pt;
    const auto & pr = kpr[static_cast<size_t>(m.trainIdx)].pt;
    if (std::abs(pl.y - pr.y) > max_vertical_px) {
      continue;
    }
    filtered.push_back(m);
  }
  return filtered;
}

std::vector<visual_slam::map::MapPoint> triangulateStereoKeyframePoints(
  const cv::Mat & P_left_34, const cv::Mat & P_right_34, const std::vector<cv::KeyPoint> & kpl,
  const std::vector<cv::KeyPoint> & kpr, const cv::Mat & dl, const cv::Mat & dr,
  const Eigen::Isometry3d & pose_world_to_cam, size_t keyframe_id, size_t & next_point_id,
  double max_vertical_px, double min_depth_m, double max_depth_m)
{
  const auto matches = stereoOrbMatches(kpl, kpr, dl, dr, max_vertical_px);
  if (matches.size() < 8) {
    return {};
  }

  std::vector<cv::Point2f> pts_l;
  std::vector<cv::Point2f> pts_r;
  pts_l.reserve(matches.size());
  pts_r.reserve(matches.size());
  for (const auto & m : matches) {
    pts_l.push_back(kpl[static_cast<size_t>(m.queryIdx)].pt);
    pts_r.push_back(kpr[static_cast<size_t>(m.trainIdx)].pt);
  }

  cv::Mat points_4d;
  cv::triangulatePoints(P_left_34, P_right_34, pts_l, pts_r, points_4d);
  const Eigen::Isometry3d pose_cam_to_world = pose_world_to_cam.inverse();

  std::vector<visual_slam::map::MapPoint> points;
  points.reserve(static_cast<size_t>(points_4d.cols));
  for (int i = 0; i < points_4d.cols; ++i) {
    const double w = points_4d.at<double>(3, i);
    if (std::abs(w) < 1e-9) {
      continue;
    }
    const Eigen::Vector3d p_cam(
      points_4d.at<double>(0, i) / w, points_4d.at<double>(1, i) / w, points_4d.at<double>(2, i) / w);
    if (!p_cam.allFinite() || p_cam.z() < min_depth_m || p_cam.z() > max_depth_m) {
      continue;
    }

    visual_slam::map::MapPoint point;
    point.id = next_point_id++;
    point.source_keyframe_id = keyframe_id;
    point.position = pose_cam_to_world * p_cam;
    point.observation_count = 2;
    const auto & desc_row = dl.row(matches[static_cast<size_t>(i)].queryIdx);
    std::memcpy(point.descriptor.data(), desc_row.ptr<uint8_t>(0), point.descriptor.size());
    points.push_back(point);
  }
  return points;
}
}  // namespace

RosNode::RosNode(const rclcpp::NodeOptions & options)
: Node("visual_slam", options),
  param_(this),
  feature_(param_.tracking_min_feature_count_),
  initialization_(
    param_.stereo_min_matches_, param_.stereo_min_initial_map_points_, param_.stereo_max_vertical_disparity_px_,
    param_.stereo_init_min_depth_m_, param_.stereo_init_max_depth_m_, param_.stereo_init_median_span_ratio_),
  pose_optimization_(
    param_.tracking_min_feature_count_, param_.camera_fx_, param_.camera_fy_, param_.camera_cx_, param_.camera_cy_,
    param_.gravity_, param_.tracking_use_imu_preintegration_, param_.tracking_stereo_vo_enable_,
    param_.tracking_stereo_vo_max_vertical_disparity_px_, param_.tracking_stereo_vo_min_correspondences_),
  submap_(param_.submap_window_size_),
  loop_(
    param_.loop_min_inliers_, param_.loop_candidate_distance_m_, param_.loop_lm_max_iterations_)
{
  map_save_root_ = param_.map_save_directory_.empty()
                     ? (std::filesystem::current_path() / "visual_slam_map_dumps").string()
                     : param_.map_save_directory_;

  const rclcpp::QoS qos = param_.paramQosPolicy(param_.history_policy_, param_.reliability_policy_);
  const rmw_qos_profile_t rmw_qos = qos.get_rmw_qos_profile();

  left_image_sub_.subscribe(this, param_.input_left_cam_topic_, rmw_qos);
  right_image_sub_.subscribe(this, param_.input_right_cam_topic_, rmw_qos);

  const unsigned sync_queue = static_cast<unsigned>(std::max(1, param_.stereo_sync_queue_size_));
  stereo_sync_ = std::make_shared<message_filters::Synchronizer<StereoSyncPolicy>>(
    StereoSyncPolicy(sync_queue), left_image_sub_, right_image_sub_);
  stereo_sync_->registerCallback(&RosNode::stereoImageCallback, this);

  left_cam_info_sub_ = create_subscription<sensor_msgs::msg::CameraInfo>(
    param_.input_left_camera_info_topic_, qos,
    std::bind(&RosNode::leftCameraInfoCallback, this, std::placeholders::_1));
  right_cam_info_sub_ = create_subscription<sensor_msgs::msg::CameraInfo>(
    param_.input_right_camera_info_topic_, qos,
    std::bind(&RosNode::rightCameraInfoCallback, this, std::placeholders::_1));

  if (param_.tracking_use_imu_preintegration_) {
    imu_sub_ = create_subscription<sensor_msgs::msg::Imu>(
      param_.input_imu_topic_, 10, std::bind(&RosNode::imuCallback, this, std::placeholders::_1));
    RCLCPP_INFO(get_logger(), "IMU preintegration enabled on topic \"%s\"", param_.input_imu_topic_.c_str());
  } else {
    RCLCPP_INFO(get_logger(), "Visual-only mode: tracking.use_imu_preintegration=false (pose prediction = last pose)");
  }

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

  submapping_thread_ = std::thread(&RosNode::submappingLoop, this);
  loop_closing_thread_ = std::thread(&RosNode::loopClosingLoop, this);

  RCLCPP_INFO(
    get_logger(),
    "Visual SLAM started: stereo ApproximateTime sync (queue=%u) on \"%s\" + \"%s\"; submapping + loop-closing threads",
    sync_queue, param_.input_left_cam_topic_.c_str(), param_.input_right_cam_topic_.c_str());

  if (param_.stereo_projection_source_ == "param_extrinsic") {
    RCLCPP_INFO(
      get_logger(),
      "Stereo triangulation projection: param_extrinsic (P_left=K_left[I|0], P_right=K_right[R|t], "
      "p_right = R*p_left + t from stereo.right_in_left.*)");
  } else {
    RCLCPP_INFO(
      get_logger(),
      "Stereo triangulation projection: camera_info (P_left / P_right from each CameraInfo message)");
  }
  if (param_.tracking_stereo_vo_enable_) {
    RCLCPP_INFO(
      get_logger(),
      "Stereo visual odometry: ON (min correspondences=%d, max |Δy| epipolar=%.2f px). "
      "Disable with tracking.stereo_vo.enable=false to use left-only + map only.",
      param_.tracking_stereo_vo_min_correspondences_, param_.tracking_stereo_vo_max_vertical_disparity_px_);
  } else {
    RCLCPP_INFO(get_logger(), "Stereo visual odometry: OFF (left camera + map projection only).");
  }
}

RosNode::~RosNode()
{
  running_ = false;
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

void RosNode::applyLeftIntrinsicsFromCameraInfo(const sensor_msgs::msg::CameraInfo & msg)
{
  if (msg.k.size() < 9) {
    RCLCPP_WARN_THROTTLE(get_logger(), *get_clock(), 5000, "Left CameraInfo.k has insufficient length");
    return;
  }

  constexpr double skew_eps = 1e-6;
  if (std::abs(msg.k[1]) > skew_eps || std::abs(msg.k[3]) > skew_eps) {
    RCLCPP_WARN_THROTTLE(
      get_logger(), *get_clock(), 10000,
      "Left CameraInfo reports non-zero skew; tracking assumes fx, fy, cx, cy from K only (skew ignored).");
  }

  const double fx = msg.k[0];
  const double fy = msg.k[4];
  const double cx = msg.k[2];
  const double cy = msg.k[5];

  if (!(fx > 1e-6 && fy > 1e-6 && std::isfinite(cx) && std::isfinite(cy))) {
    RCLCPP_WARN_THROTTLE(get_logger(), *get_clock(), 5000, "Left CameraInfo contained invalid intrinsic values");
    return;
  }

  pose_optimization_.setCameraIntrinsics(fx, fy, cx, cy);

  if (!camera_intrinsics_logged_) {
    RCLCPP_INFO(
      get_logger(), "Left camera intrinsics from CameraInfo (fx fy cx cy): %.4f %.4f %.4f %.4f", fx, fy, cx, cy);
    camera_intrinsics_logged_ = true;
  }
}

void RosNode::tryRefreshStereoProjectionLocked()
{
  if (!last_left_cam_info_ || !last_right_cam_info_) {
    stereo_projection_ready_ = false;
    return;
  }

  if (param_.stereo_projection_source_ == "camera_info") {
    cv::Mat Pl;
    cv::Mat Pr;
    if (!projection34FromCameraInfo(*last_left_cam_info_, Pl) ||
        !projection34FromCameraInfo(*last_right_cam_info_, Pr)) {
      stereo_projection_ready_ = false;
      return;
    }
    P_left_34_ = std::move(Pl);
    P_right_34_ = std::move(Pr);
    stereo_projection_ready_ = true;
    if (!stereo_projection_logged_) {
      const double fx_l = P_left_34_.at<double>(0, 0);
      const double fx_r = P_right_34_.at<double>(0, 0);
      const double tx_l = std::abs(fx_l) > 1e-9 ? P_left_34_.at<double>(0, 3) / fx_l : 0.0;
      const double tx_r = std::abs(fx_r) > 1e-9 ? P_right_34_.at<double>(0, 3) / fx_r : 0.0;
      RCLCPP_INFO(
        get_logger(), "Stereo CameraInfo P ready: fx_l=%.3f fx_r=%.3f Tx_l=%.6f Tx_r=%.6f baseline≈%.6f m",
        fx_l, fx_r, tx_l, tx_r, std::abs(tx_r - tx_l));
      stereo_projection_logged_ = true;
    }
    return;
  }

  if (param_.stereo_projection_source_ == "param_extrinsic") {
    Eigen::Matrix3d Kl;
    Eigen::Matrix3d Kr;
    if (!k33FromCameraInfo(*last_left_cam_info_, Kl) || !k33FromCameraInfo(*last_right_cam_info_, Kr)) {
      stereo_projection_ready_ = false;
      return;
    }

    Eigen::Quaterniond q(
      param_.stereo_right_in_left_qw_, param_.stereo_right_in_left_qx_, param_.stereo_right_in_left_qy_,
      param_.stereo_right_in_left_qz_);
    if (!q.coeffs().allFinite()) {
      stereo_projection_ready_ = false;
      return;
    }
    if (q.squaredNorm() < 1e-24) {
      q = Eigen::Quaterniond::Identity();
    } else {
      q.normalize();
    }

    const Eigen::Matrix3d R = q.toRotationMatrix();
    const Eigen::Vector3d t(
      param_.stereo_right_in_left_tx_, param_.stereo_right_in_left_ty_, param_.stereo_right_in_left_tz_);

    if (t.norm() < 1e-9) {
      RCLCPP_WARN_THROTTLE(
        get_logger(), *get_clock(), 10000,
        "stereo.projection.source=param_extrinsic but stereo.right_in_left translation is ~zero; "
        "triangulation will be ill-conditioned. Set tx,ty,tz (meters) for your rig.");
    }

    Eigen::Matrix<double, 3, 4> Rt;
    Rt.block<3, 3>(0, 0) = R;
    Rt.col(3) = t;

    Eigen::Matrix<double, 3, 4> Plm = Eigen::Matrix<double, 3, 4>::Zero();
    Plm.block<3, 3>(0, 0) = Kl;
    const Eigen::Matrix<double, 3, 4> Prm = Kr * Rt;

    mat34EigenToCv(Plm, P_left_34_);
    mat34EigenToCv(Prm, P_right_34_);
    stereo_projection_ready_ = true;
    if (!stereo_projection_logged_) {
      RCLCPP_INFO(
        get_logger(), "Stereo param_extrinsic P ready: right_in_left translation=(%.6f, %.6f, %.6f), baseline=%.6f m",
        t.x(), t.y(), t.z(), t.norm());
      stereo_projection_logged_ = true;
    }
    return;
  }

  stereo_projection_ready_ = false;
}

void RosNode::leftCameraInfoCallback(const sensor_msgs::msg::CameraInfo::SharedPtr msg)
{
  applyLeftIntrinsicsFromCameraInfo(*msg);
  std::lock_guard<std::mutex> lock(stereo_proj_mutex_);
  last_left_cam_info_ = msg;
  tryRefreshStereoProjectionLocked();
}

void RosNode::rightCameraInfoCallback(const sensor_msgs::msg::CameraInfo::SharedPtr msg)
{
  std::lock_guard<std::mutex> lock(stereo_proj_mutex_);
  last_right_cam_info_ = msg;
  tryRefreshStereoProjectionLocked();
}

void RosNode::imuCallback(const sensor_msgs::msg::Imu::SharedPtr msg)
{
  if (!param_.tracking_use_imu_preintegration_) {
    return;
  }
  pose_optimization_.integrateImu(*msg);
}

void RosNode::stereoImageCallback(
  const sensor_msgs::msg::Image::ConstSharedPtr & left, const sensor_msgs::msg::Image::ConstSharedPtr & right)
{
  const bool emit_orb_overlay = static_cast<bool>(orb_debug_image_pub_);
  std::vector<cv::KeyPoint> kpl;
  std::vector<cv::KeyPoint> kpr;
  cv::Mat dl;
  cv::Mat dr;
  cv::Mat gray_l;
  cv::Mat gray_r;

  if (!feature_.extractStereo(*left, *right, kpl, kpr, dl, dr, gray_l, gray_r)) {
    RCLCPP_WARN_THROTTLE(
      get_logger(), *get_clock(), 2500,
      "Stereo ORB extraction failed (encoding?). left_enc=%s right_enc=%s", left->encoding.c_str(),
      right->encoding.c_str());
    return;
  }

  feature_.enqueueStereoOrbDebugIfRequested(
    emit_orb_overlay, left->header, gray_l, kpl, gray_r, kpr, initialization_.isInitialized());
  if (orb_debug_image_pub_) {
    sensor_msgs::msg::Image dbg;
    if (feature_.takeOrbDebugOverlay(dbg)) {
      orb_debug_image_pub_->publish(std::move(dbg));
    }
  }

  cv::Mat P_left;
  cv::Mat P_right;
  {
    std::lock_guard<std::mutex> lock(stereo_proj_mutex_);
    if (!stereo_projection_ready_ || P_left_34_.empty() || P_right_34_.empty()) {
      RCLCPP_WARN_THROTTLE(
        get_logger(), *get_clock(), 3000,
        "Waiting for left+right CameraInfo to build stereo projection matrices (P_left, P_right).");
      return;
    }
    P_left_34_.copyTo(P_left);
    P_right_34_.copyTo(P_right);
  }

  if (!initialization_.isInitialized()) {
    const Eigen::Isometry3d first_pose = Eigen::Isometry3d::Identity();
    if (!initialization_.tryStereoFirstKeyframe(
          P_left, P_right, kpl, kpr, dl, dr, map_db_, keyframe_id_, rclcpp::Time(left->header.stamp).seconds(),
          first_pose)) {
      RCLCPP_WARN_THROTTLE(
        get_logger(), *get_clock(), 2500, "Stereo initialization pending: %s",
        initialization_.lastStage().c_str());
    } else {
      ++keyframe_id_;
      map_point_id_ = map_db_.allMapPoints().size();
      current_pose_ = first_pose;
      last_keyframe_pose_ = first_pose;
      RCLCPP_INFO(get_logger(), "Stereo map initialized (%s)", initialization_.lastStage().c_str());
    }

    publishCurrentState(left->header.stamp, current_pose_);
    publishDebugMap(left->header.stamp);
    return;
  }

  visual_slam::map::Frame frame;
  if (param_.tracking_stereo_vo_enable_) {
    frame = pose_optimization_.processStereoTrackingFrame(
      *left, kpl, dl, kpr, dr, P_left, P_right, current_pose_, map_db_);
  } else {
    frame = pose_optimization_.processLeftFrame(*left, kpl, dl, current_pose_, map_db_);
  }

  current_pose_ = frame.pose;

  if (visual_slam::map::Keyframe::shouldCreateSuccessor(
        frame.pose, last_keyframe_pose_, param_.keyframe_distance_m_,
        pose_optimization_.lastCorrespondenceCount(), param_.tracking_stereo_vo_min_correspondences_)) {
    const auto previous_keyframe = map_db_.latestKeyframe();
    const size_t new_keyframe_id = keyframe_id_++;
    map_db_.addKeyframe(visual_slam::map::Keyframe(new_keyframe_id, frame.stamp_sec, frame.pose, dl));

    const auto new_points = triangulateStereoKeyframePoints(
      P_left, P_right, kpl, kpr, dl, dr, frame.pose, new_keyframe_id, map_point_id_,
      param_.stereo_max_vertical_disparity_px_, param_.stereo_init_min_depth_m_, param_.stereo_init_max_depth_m_);
    if (!new_points.empty()) {
      map_db_.addMapPoints(new_points);
    }

    if (previous_keyframe.has_value()) {
      visual_slam::map::PoseGraphEdge edge;
      edge.from = previous_keyframe->id;
      edge.to = new_keyframe_id;
      edge.relative_pose = gtsam::Pose3(previous_keyframe->pose.matrix().inverse() * frame.pose.matrix());
      edge.is_loop = false;
      map_db_.addPoseGraphEdge(edge);
    }
    last_keyframe_pose_ = frame.pose;
    RCLCPP_INFO(
      get_logger(), "New keyframe %zu: map_points +%zu, tracking=%s (%d correspondences)", new_keyframe_id,
      new_points.size(), pose_optimization_.lastTrackStage().c_str(), pose_optimization_.lastCorrespondenceCount());
  }

  publishCurrentState(left->header.stamp, current_pose_);
  publishDebugMap(left->header.stamp);
}

void RosNode::submappingLoop()
{
  using namespace std::chrono_literals;
  while (running_ && rclcpp::ok()) {
    submap_.runFullBundleAdjustment(map_db_);
    std::this_thread::sleep_for(250ms);
  }
}

void RosNode::loopClosingLoop()
{
  using namespace std::chrono_literals;
  while (running_ && rclcpp::ok()) {
    loop_.runOnce(map_db_);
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
