#include "visual_slam/ros_node.hpp"

#include <algorithm>
#include <cmath>
#include <utility>

#include <cv_bridge/cv_bridge.h>
#include <geometry_msgs/msg/transform_stamped.hpp>
#include <opencv2/calib3d.hpp>
#include <opencv2/imgproc.hpp>
#include <sensor_msgs/image_encodings.hpp>
#include <tf2/LinearMath/Quaternion.h>

#include "visual_slam/util.hpp"

namespace ros_node_util = visual_slam::util::ros_node;

namespace
{

double rotationAngleDeg(const Eigen::Matrix3d & rotation)
{
  const double trace = rotation.trace();
  const double cos_angle = std::clamp((trace - 1.0) * 0.5, -1.0, 1.0);
  return std::acos(cos_angle) * 180.0 / M_PI;
}

double normalizeAngle(double angle)
{
  while (angle > M_PI) {
    angle -= 2.0 * M_PI;
  }
  while (angle < -M_PI) {
    angle += 2.0 * M_PI;
  }
  return angle;
}

double yawFromRotation(const Eigen::Matrix3d & rotation)
{
  return std::atan2(rotation(1, 0), rotation(0, 0));
}

bool finiteIsometry(const Eigen::Isometry3d & pose)
{
  return pose.matrix().allFinite();
}

bool trackingPoseAccepted(const std::string & track_stage)
{
  return track_stage == "coarse_3d_motion_only_ba" ||
         track_stage == "submap_motion_only_ba";
}

std::optional<Eigen::Isometry3d> predictConstantVelocityPose(
  const Eigen::Isometry3d & previous_pose_world_to_cam,
  const Eigen::Isometry3d & current_pose_world_to_cam,
  double dt_s,
  double max_translation_m,
  double max_rotation_deg)
{
  if (!finiteIsometry(previous_pose_world_to_cam) || !finiteIsometry(current_pose_world_to_cam) ||
    dt_s < 1e-6)
  {
    return std::nullopt;
  }

  const Eigen::Isometry3d previous_pose_cam_to_world = previous_pose_world_to_cam.inverse();
  const Eigen::Isometry3d current_pose_cam_to_world = current_pose_world_to_cam.inverse();
  const Eigen::Vector3d previous_position = previous_pose_cam_to_world.translation();
  const Eigen::Vector3d current_position = current_pose_cam_to_world.translation();
  const Eigen::Vector2d planar_delta =
    (current_position - previous_position).head<2>();
  const double translation_m = planar_delta.norm();
  const double previous_yaw = yawFromRotation(previous_pose_cam_to_world.linear());
  const double current_yaw = yawFromRotation(current_pose_cam_to_world.linear());
  const double yaw_delta = normalizeAngle(current_yaw - previous_yaw);
  const double rotation_deg = std::abs(yaw_delta) * 180.0 / M_PI;

  if (translation_m > max_translation_m || rotation_deg > max_rotation_deg) {
    return std::nullopt;
  }

  const Eigen::Vector2d current_forward(
    std::cos(current_yaw), std::sin(current_yaw));
  const double direction =
    planar_delta.dot(current_forward) < 0.0 ? -1.0 : 1.0;
  const double velocity_mps = direction * translation_m / dt_s;
  const double yaw_rate_radps = yaw_delta / dt_s;
  const double predicted_yaw_delta = yaw_rate_radps * dt_s;

  Eigen::Vector2d predicted_delta;
  if (std::abs(yaw_rate_radps) < 1e-6) {
    predicted_delta = velocity_mps * dt_s * current_forward;
  } else {
    const double predicted_yaw = current_yaw + predicted_yaw_delta;
    predicted_delta.x() =
      velocity_mps / yaw_rate_radps * (std::sin(predicted_yaw) - std::sin(current_yaw));
    predicted_delta.y() =
      -velocity_mps / yaw_rate_radps * (std::cos(predicted_yaw) - std::cos(current_yaw));
  }

  Eigen::Isometry3d predicted_pose_cam_to_world = current_pose_cam_to_world;
  predicted_pose_cam_to_world.translation().x() += predicted_delta.x();
  predicted_pose_cam_to_world.translation().y() += predicted_delta.y();
  predicted_pose_cam_to_world.linear() =
    Eigen::AngleAxisd(predicted_yaw_delta, Eigen::Vector3d::UnitZ()).toRotationMatrix() *
    current_pose_cam_to_world.linear();

  const Eigen::Isometry3d predicted_pose_world_to_cam = predicted_pose_cam_to_world.inverse();
  if (!finiteIsometry(predicted_pose_world_to_cam)) {
    return std::nullopt;
  }
  return predicted_pose_world_to_cam;
}

}  // namespace

RosNode::RosNode(const rclcpp::NodeOptions & options)
: Node("visual_slam", options), param_(this),
  submap_params_{param_.submap_window_size_,
    param_.submap_ba_min_observations_,
    param_.submap_ba_min_landmarks_,
    param_.submap_ba_min_active_poses_,
    param_.submap_ba_max_descriptor_distance_,
    param_.submap_ba_descriptor_ratio_,
    param_.submap_ba_reprojection_gate_px_,
    param_.submap_ba_reprojection_sigma_px_,
    param_.submap_ba_huber_k_,
    param_.submap_ba_max_iterations_,
    param_.submap_ba_lambda_initial_,
    param_.submap_ba_anchor_sigma_,
    param_.tracking_orb_scale_factor_,
    param_.tracking_orb_n_levels_,
    param_.submap_window_hysteresis_margin_,
    param_.submap_ba_optimize_landmarks_,
    param_.submap_ba_max_optimized_landmark_depth_m_,
    param_.submap_ba_landmark_prior_sigma_m_},
  local_mapping_params_{
    submap_params_,
    visual_slam::map::GlobalGraph::Params{
      param_.global_graph_enabled_,
      param_.global_graph_odometry_translation_sigma_m_,
      param_.global_graph_odometry_rotation_sigma_deg_,
      param_.global_graph_projection_sigma_px_,
      param_.global_graph_huber_k_,
      param_.global_graph_prior_sigma_,
      param_.global_graph_update_every_n_keyframes_},
    param_.submap_ba_enabled_,
    param_.submap_max_pending_keyframes_,
    param_.stereo_max_vertical_disparity_px_,
    param_.stereo_max_descriptor_distance_,
    param_.stereo_cross_check_,
    param_.stereo_init_min_depth_m_,
    param_.stereo_init_max_depth_m_,
    param_.stereo_init_median_span_ratio_,
    param_.stereo_disparity_sigma_px_,
    param_.stereo_max_depth_uncertainty_ratio_,
    param_.submap_merge_distance_m_,
    param_.submap_merge_max_descriptor_distance_,
    param_.dense_map_enabled_,
    param_.dense_map_max_points_per_keyframe_,
    param_.dense_map_min_depth_m_,
    param_.dense_map_max_depth_m_,
    param_.dense_map_publish_every_n_keyframes_,
    param_.dense_map_voxel_size_m_},
  feature_(
    param_.tracking_min_feature_count_,
    visual_slam::tracking::Feature::OrbParams{
  param_.tracking_orb_n_features_,
  param_.tracking_orb_scale_factor_, param_.tracking_orb_n_levels_,
  param_.tracking_orb_edge_threshold_,
  param_.tracking_orb_first_level_, param_.tracking_orb_wta_k_,
  param_.tracking_orb_score_type_, param_.tracking_orb_patch_size_,
  param_.tracking_orb_fast_threshold_}),
  initialization_(
    param_.stereo_min_matches_, param_.stereo_min_initial_map_points_,
    param_.stereo_max_vertical_disparity_px_,
    param_.stereo_init_min_depth_m_, param_.stereo_init_max_depth_m_,
    param_.stereo_init_median_span_ratio_),
  pose_optimization_(param_.tracking_min_feature_count_,
    param_.tracking_stereo_vo_min_correspondences_,
    submap_params_,
    visual_slam::tracking::PoseOptimization::CoarseTrackingParams{
      param_.coarse_tracking_enabled_,
      param_.coarse_tracking_spatial_gate_m_,
      param_.coarse_tracking_max_descriptor_distance_,
      param_.coarse_tracking_descriptor_ratio_,
      param_.coarse_tracking_minimum_correspondences_,
      param_.coarse_tracking_minimum_inliers_,
      param_.coarse_tracking_minimum_inlier_ratio_,
      param_.coarse_tracking_inlier_residual_m_,
      param_.coarse_tracking_maximum_mean_residual_m_,
      param_.coarse_tracking_maximum_translation_increment_m_,
      param_.coarse_tracking_maximum_rotation_increment_deg_,
      param_.coarse_tracking_noise_sigma_m_,
      param_.coarse_tracking_huber_k_,
      param_.coarse_tracking_max_iterations_}),
  stereo_debug_visualizer_(
    *this, param_.debug_mode_ ? param_.output_orb_debug_image_topic_ : "",
    param_.debug_mode_ ? param_.output_map_points_topic_ : "",
    param_.debug_mode_ ? param_.output_global_map_points_topic_ : "",
    param_.debug_mode_ ? param_.output_keyframe_poses_topic_ : "",
    param_.debug_mode_ ? param_.output_dense_depth_points_topic_ : "",
    param_.debug_mode_ ? param_.output_graph_markers_topic_ : "",
    param_.debug_mode_ ? param_.output_dense_map_points_topic_ : "",
    param_.stereo_max_vertical_disparity_px_)
{
  const bool left_projection_ready =
    ros_node_util::matFromVector(
    param_.tracking_rectification_left_p_, 3, 4,
    left_camera_manager_.rect_P_);
  const bool right_projection_ready =
    ros_node_util::matFromVector(
    param_.tracking_rectification_right_p_, 3, 4,
    right_camera_manager_.rect_P_);
  left_camera_manager_.rect_output_size_ = ros_node_util::sizeFromVector(
    param_.tracking_rectification_left_rect_size_);
  right_camera_manager_.rect_output_size_ = ros_node_util::sizeFromVector(
    param_.tracking_rectification_right_rect_size_);

  if (param_.tracking_rectification_enable_) {
    left_camera_manager_.rectification_ready_ =
      ros_node_util::matFromVector(
      param_.tracking_rectification_left_k_, 3,
      3, left_camera_manager_.rect_K_) &&
      ros_node_util::distCoeffsFromVector(
      param_.tracking_rectification_left_d_,
      left_camera_manager_.rect_D_) &&
      ros_node_util::matFromVector(
      param_.tracking_rectification_left_r_, 3,
      3, left_camera_manager_.rect_R_) &&
      left_projection_ready;
    right_camera_manager_.rectification_ready_ =
      ros_node_util::matFromVector(
      param_.tracking_rectification_right_k_, 3,
      3, right_camera_manager_.rect_K_) &&
      ros_node_util::distCoeffsFromVector(
      param_.tracking_rectification_right_d_,
      right_camera_manager_.rect_D_) &&
      ros_node_util::matFromVector(
      param_.tracking_rectification_right_r_, 3,
      3, right_camera_manager_.rect_R_) &&
      right_projection_ready;

    if (left_camera_manager_.rectification_ready_ &&
      right_camera_manager_.rectification_ready_)
    {
      RCLCPP_INFO(
        get_logger(),
        "Image rectification before ORB extraction: ON");
    } else {
      RCLCPP_WARN(
        get_logger(),
        "tracking.rectification.enable=true but left/right "
        "calibration arrays are incomplete; using raw images.");
    }
  } else {
    left_camera_manager_.rectification_ready_ = left_projection_ready;
    right_camera_manager_.rectification_ready_ = right_projection_ready;
    RCLCPP_INFO(get_logger(), "Image rectification before ORB extraction: OFF");
    if (!left_projection_ready || !right_projection_ready) {
      RCLCPP_WARN(
        get_logger(),
        "tracking.rectification.enable=false but left/right "
        "projection matrices are incomplete; stereo depth disabled.");
    }
  }

  const rclcpp::QoS qos =
    param_.paramQosPolicy(param_.history_policy_, param_.reliability_policy_);
  const rmw_qos_profile_t rmw_qos = qos.get_rmw_qos_profile();

  odometry_pub_ = create_publisher<nav_msgs::msg::Odometry>(
    param_.output_odometry_topic_, 10);
  if (param_.debug_mode_ &&
    !param_.output_projection_debug_image_topic_.empty())
  {
    projection_debug_image_pub_ = create_publisher<sensor_msgs::msg::Image>(
      param_.output_projection_debug_image_topic_, rclcpp::QoS(1).reliable());
    RCLCPP_INFO(
      get_logger(), "Map projection debug image enabled on \"%s\"",
      param_.output_projection_debug_image_topic_.c_str());
  }

  tf_broadcaster_ = std::make_unique<tf2_ros::TransformBroadcaster>(*this);
  static_tf_broadcaster_ =
    std::make_unique<tf2_ros::StaticTransformBroadcaster>(*this);

  left_image_sub_.subscribe(this, param_.input_left_cam_topic_, rmw_qos);
  right_image_sub_.subscribe(this, param_.input_right_cam_topic_, rmw_qos);

  const unsigned sync_queue =
    static_cast<unsigned>(std::max(1, param_.stereo_sync_queue_size_));
  stereo_sync_ =
    std::make_shared<message_filters::Synchronizer<StereoSyncPolicy>>(
    StereoSyncPolicy(sync_queue), left_image_sub_, right_image_sub_);
  stereo_sync_->registerCallback(&RosNode::stereoImageCallback, this);

  RCLCPP_INFO(
    get_logger(),
    "Tracking input ready: stereo ApproximateTime sync (queue=%u) on "
    "\"%s\" + \"%s\"",
    sync_queue, param_.input_left_cam_topic_.c_str(),
    param_.input_right_cam_topic_.c_str());

  local_mapping_ = std::make_unique<visual_slam::map::LocalMapping>(
    *this, local_mapping_params_, map_db_, feature_, initialization_,
    pose_optimization_, stereo_debug_visualizer_, initialization_mutex_,
    [this]() {
      std::lock_guard<std::mutex> lock(initialization_mutex_);
      initial_keyframe_pending_ = false;
    });
  local_mapping_->start();
}

RosNode::~RosNode()
{
  if (local_mapping_) {
    local_mapping_->requestFinish();
  }
}

bool RosNode::isInitialized() const
{
  std::lock_guard<std::mutex> lock(initialization_mutex_);
  return initialization_.isInitialized();
}

bool RosNode::rectifyImage(
  const sensor_msgs::msg::Image & src, bool left_camera,
  sensor_msgs::msg::Image & rectified)
{
  if (!param_.tracking_rectification_enable_) {
    rectified = src;
    return true;
  }

  const bool ready = left_camera ? left_camera_manager_.rectification_ready_ :
    right_camera_manager_.rectification_ready_;
  if (!ready) {
    RCLCPP_WARN(
      get_logger(),
      "Rectification requested but %s calibration is not ready",
      left_camera ? "left" : "right");
    return false;
  }

  cv::Mat & map1 = left_camera ? left_camera_manager_.rect_map1_ :
    right_camera_manager_.rect_map1_;
  cv::Mat & map2 = left_camera ? left_camera_manager_.rect_map2_ :
    right_camera_manager_.rect_map2_;
  cv::Size & cached_map_size = left_camera ?
    left_camera_manager_.rect_cached_map_size_ :
    right_camera_manager_.rect_cached_map_size_;
  const cv::Size & configured_output_size =
    left_camera ? left_camera_manager_.rect_output_size_ :
    right_camera_manager_.rect_output_size_;
  const cv::Size expected_input_size = ros_node_util::sizeFromVector(
    left_camera ? param_.tracking_rectification_left_size_ :
    param_.tracking_rectification_right_size_);
  const cv::Mat & K = left_camera ? left_camera_manager_.rect_K_ :
    right_camera_manager_.rect_K_;
  const cv::Mat & D = left_camera ? left_camera_manager_.rect_D_ :
    right_camera_manager_.rect_D_;
  const cv::Mat & R = left_camera ? left_camera_manager_.rect_R_ :
    right_camera_manager_.rect_R_;
  const cv::Mat & P = left_camera ? left_camera_manager_.rect_P_ :
    right_camera_manager_.rect_P_;

  cv_bridge::CvImageConstPtr src_cv;
  try {
    src_cv = cv_bridge::toCvCopy(src);
  } catch (const cv_bridge::Exception & e) {
    RCLCPP_WARN(
      get_logger(), "cv_bridge failed before rectification: %s",
      e.what());
    return false;
  }

  if (src_cv->image.empty()) {
    return false;
  }

  const cv::Size image_size(src_cv->image.cols, src_cv->image.rows);
  if (!expected_input_size.empty() && image_size != expected_input_size) {
    RCLCPP_WARN(
      get_logger(), "%s image size is %dx%d, but calibration expects %dx%d",
      left_camera ? "Left" : "Right", image_size.width, image_size.height,
      expected_input_size.width, expected_input_size.height);
  }

  const cv::Size output_size =
    configured_output_size.empty() ? image_size : configured_output_size;
  if (map1.empty() || map2.empty() || cached_map_size != output_size) {
    cv::initUndistortRectifyMap(
      K, D, R,
      ros_node_util::newCameraMatrixFromProjection(P),
      output_size, CV_16SC2, map1, map2);
    cached_map_size = output_size;
  }

  cv::Mat rectified_image;
  cv::remap(src_cv->image, rectified_image, map1, map2, cv::INTER_LINEAR);

  cv_bridge::CvImage out;
  out.header = src.header;
  out.encoding = src_cv->encoding.empty() ? src.encoding : src_cv->encoding;
  out.image = rectified_image;
  out.toImageMsg(rectified);

  if (!rectification_logged_) {
    RCLCPP_INFO(
      get_logger(),
      "First rectified image for ORB: raw=%dx%d rectified=%dx%d encoding=%s",
      image_size.width, image_size.height, output_size.width,
      output_size.height, out.encoding.c_str());
    rectification_logged_ = true;
  }
  return true;
}

void RosNode::publishStaticTfIfNeeded(const std_msgs::msg::Header & header)
{
  if (!static_tf_published_) {
    const tf2::Quaternion q_base_cam =
      ros_node_util::cameraOpticalRotationInBase();
    geometry_msgs::msg::TransformStamped base_to_cam;
    base_to_cam.header.stamp = header.stamp;
    base_to_cam.header.frame_id = "base_link";
    base_to_cam.child_frame_id = "cam0_link";
    base_to_cam.transform.translation.x = 0.0;
    base_to_cam.transform.translation.y = 0.0;
    base_to_cam.transform.translation.z = 0.0;
    base_to_cam.transform.rotation.x = q_base_cam.x();
    base_to_cam.transform.rotation.y = q_base_cam.y();
    base_to_cam.transform.rotation.z = q_base_cam.z();
    base_to_cam.transform.rotation.w = q_base_cam.w();
    static_tf_broadcaster_->sendTransform(base_to_cam);
    static_tf_published_ = true;
  }
}

void RosNode::publishPoseTf(
  const std_msgs::msg::Header & header,
  const Eigen::Isometry3d & pose_world_to_cam)
{
  const Eigen::Isometry3d pose_base_to_world = pose_world_to_cam.inverse();
  Eigen::Quaterniond q(pose_base_to_world.linear());
  q.normalize();

  geometry_msgs::msg::TransformStamped map_to_base;
  map_to_base.header.stamp = header.stamp;
  map_to_base.header.frame_id = "map";
  map_to_base.child_frame_id = "base_link";
  map_to_base.transform.translation.x = pose_base_to_world.translation().x();
  map_to_base.transform.translation.y = pose_base_to_world.translation().y();
  map_to_base.transform.translation.z = pose_base_to_world.translation().z();
  map_to_base.transform.rotation.x = q.x();
  map_to_base.transform.rotation.y = q.y();
  map_to_base.transform.rotation.z = q.z();
  map_to_base.transform.rotation.w = q.w();
  tf_broadcaster_->sendTransform(map_to_base);
}

void RosNode::publishOdometry(
  const std_msgs::msg::Header & header,
  const Eigen::Isometry3d & pose_world_to_cam)
{
  const Eigen::Isometry3d pose_base_to_world = pose_world_to_cam.inverse();
  Eigen::Quaterniond q(pose_base_to_world.linear());
  q.normalize();

  nav_msgs::msg::Odometry odom_msg;
  odom_msg.header.stamp = header.stamp;
  odom_msg.header.frame_id = "map";
  odom_msg.child_frame_id = "base_link";
  odom_msg.pose.pose.position.x = pose_base_to_world.translation().x();
  odom_msg.pose.pose.position.y = pose_base_to_world.translation().y();
  odom_msg.pose.pose.position.z = pose_base_to_world.translation().z();
  odom_msg.pose.pose.orientation.x = q.x();
  odom_msg.pose.pose.orientation.y = q.y();
  odom_msg.pose.pose.orientation.z = q.z();
  odom_msg.pose.pose.orientation.w = q.w();

  odometry_pub_->publish(odom_msg);
}

void RosNode::publishProjectionDebugImage(
  const std_msgs::msg::Header & header, const cv::Mat & left_gray_8u,
  const std::vector<cv::KeyPoint> & left_keypoints,
  const Eigen::Isometry3d & pose_world_to_cam)
{
  if (!projection_debug_image_pub_ || left_gray_8u.empty()) {
    return;
  }

  cv::Mat overlay;
  if (left_gray_8u.channels() == 1) {
    cv::cvtColor(left_gray_8u, overlay, cv::COLOR_GRAY2BGR);
  } else {
    overlay = left_gray_8u.clone();
  }

  for (const cv::KeyPoint & keypoint : left_keypoints) {
    cv::circle(
      overlay, keypoint.pt, 2, cv::Scalar(0, 220, 255), 1,
      cv::LINE_AA);
  }

  const std::vector<visual_slam::map::MapPoint> map_points =
    map_db_.allMapPoints();
  std::vector<cv::Point2f> projected_points;
  projected_points.reserve(map_points.size());
  const cv::Size image_size(overlay.cols, overlay.rows);
  for (const auto & point : map_points) {
    cv::Point2f pixel;
    if (!ros_node_util::projectMapPointToPixel(
        point, pose_world_to_cam,
        left_camera_manager_.rect_P_,
        image_size, pixel))
    {
      continue;
    }

    projected_points.push_back(pixel);
    cv::drawMarker(
      overlay, pixel, cv::Scalar(255, 0, 255), cv::MARKER_CROSS, 8,
      1, cv::LINE_AA);
    if (projected_points.size() >= ros_node_util::kMaxProjectedPoints) {
      break;
    }
  }

  int nearby_pairs = 0;
  for (const cv::Point2f & projected : projected_points) {
    double best_distance_sq = ros_node_util::kNearestFeatureGatePx *
      ros_node_util::kNearestFeatureGatePx;
    cv::Point2f best_feature;
    bool found = false;
    for (const cv::KeyPoint & keypoint : left_keypoints) {
      const double dx = static_cast<double>(projected.x - keypoint.pt.x);
      const double dy = static_cast<double>(projected.y - keypoint.pt.y);
      const double distance_sq = dx * dx + dy * dy;
      if (distance_sq < best_distance_sq) {
        best_distance_sq = distance_sq;
        best_feature = keypoint.pt;
        found = true;
      }
    }

    if (!found) {
      continue;
    }

    cv::line(
      overlay, projected, best_feature, cv::Scalar(0, 255, 0), 1,
      cv::LINE_AA);
    cv::circle(
      overlay, best_feature, 4, cv::Scalar(0, 120, 255), 1,
      cv::LINE_AA);
    ++nearby_pairs;
    if (nearby_pairs >= ros_node_util::kMaxDrawnPairs) {
      break;
    }
  }

  const std::string label =
    "2D features=" + std::to_string(left_keypoints.size()) +
    " projected_map_points=" + std::to_string(projected_points.size()) +
    " nearby=" + std::to_string(nearby_pairs);
  cv::putText(
    overlay, label, cv::Point(12, 24), cv::FONT_HERSHEY_SIMPLEX, 0.65,
    cv::Scalar(0, 0, 0), 3, cv::LINE_AA);
  cv::putText(
    overlay, label, cv::Point(12, 24), cv::FONT_HERSHEY_SIMPLEX, 0.65,
    cv::Scalar(255, 255, 255), 1, cv::LINE_AA);

  cv::circle(
    overlay, cv::Point(18, ros_node_util::kProjectionLegendY), 3,
    cv::Scalar(0, 220, 255), 1, cv::LINE_AA);
  cv::putText(
    overlay, "detected 2D feature",
    cv::Point(32, ros_node_util::kProjectionLegendY + 5),
    cv::FONT_HERSHEY_SIMPLEX, 0.5, cv::Scalar(255, 255, 255), 1,
    cv::LINE_AA);
  cv::drawMarker(
    overlay, cv::Point(18, ros_node_util::kProjectionLegendY + 22),
    cv::Scalar(255, 0, 255), cv::MARKER_CROSS, 8, 1, cv::LINE_AA);
  cv::putText(
    overlay, "projected 3D map point",
    cv::Point(32, ros_node_util::kProjectionLegendY + 27),
    cv::FONT_HERSHEY_SIMPLEX, 0.5, cv::Scalar(255, 255, 255), 1,
    cv::LINE_AA);

  cv_bridge::CvImage image_msg;
  image_msg.header = header;
  image_msg.encoding = sensor_msgs::image_encodings::BGR8;
  image_msg.image = overlay;
  projection_debug_image_pub_->publish(*image_msg.toImageMsg());
}

void RosNode::stereoImageCallback(
  const sensor_msgs::msg::Image::ConstSharedPtr & left,
  const sensor_msgs::msg::Image::ConstSharedPtr & right)
{
  sensor_msgs::msg::Image left_image;
  sensor_msgs::msg::Image right_image;
  if (!rectifyImage(*left, true, left_image) ||
    !rectifyImage(*right, false, right_image))
  {
    RCLCPP_WARN(
      get_logger(),
      "Failed to rectify stereo images before feature extraction");
    return;
  }

  publishStaticTfIfNeeded(left_image.header);

  std::vector<cv::KeyPoint> left_keypoints;
  std::vector<cv::KeyPoint> right_keypoints;
  cv::Mat left_descriptors;
  cv::Mat right_descriptors;
  cv::Mat left_gray_8u;
  cv::Mat right_gray_8u;
  cv::Mat left_color_bgr8;

  const bool left_ok = feature_.extract(
    left_image, left_keypoints,
    left_descriptors, left_gray_8u);
  const bool right_ok = feature_.extract(
    right_image, right_keypoints,
    right_descriptors, right_gray_8u);
  const bool left_color_ok =
    visual_slam::util::feature::imageToBgr8(left_image, left_color_bgr8);

  if (!left_ok || !right_ok || !left_color_ok) {
    RCLCPP_WARN(
      get_logger(),
      "Stereo image processing failed: left_orb=%s right_orb=%s "
      "left_color=%s "
      "left_encoding=%s right_encoding=%s left_features=%zu "
      "right_features=%zu",
      left_ok ? "ok" : "failed", right_ok ? "ok" : "failed",
      left_color_ok ? "ok" : "failed", left_image.encoding.c_str(),
      right_image.encoding.c_str(), left_keypoints.size(),
      right_keypoints.size());
    return;
  }

  RCLCPP_INFO(
    get_logger(), "ORB features: left=%zu right=%zu",
    left_keypoints.size(), right_keypoints.size());

  if (!ros_node_util::validProjectionMatrix(left_camera_manager_.rect_P_) ||
    !ros_node_util::validProjectionMatrix(right_camera_manager_.rect_P_))
  {
    RCLCPP_WARN(
      get_logger(), "Stereo projection matrices are unavailable; "
      "cannot compute feature depth/map points");

    stereo_debug_visualizer_.publishOrbMatches(
      left_image.header, left_gray_8u, left_keypoints, left_descriptors,
      right_gray_8u, right_keypoints, right_descriptors);
    return;
  }
  pose_optimization_.setCameraIntrinsics(
    left_camera_manager_.rect_P_.at<double>(0, 0),
    left_camera_manager_.rect_P_.at<double>(1, 1),
    left_camera_manager_.rect_P_.at<double>(0, 2),
    left_camera_manager_.rect_P_.at<double>(1, 2));

  Eigen::Isometry3d right_camera_pose_in_left;
  {
    std::lock_guard<std::mutex> lock(initialization_mutex_);
    initialization_.updateStereoGeometry(
      left_camera_manager_.rect_P_, right_camera_manager_.rect_P_,
      cv::Size(left_gray_8u.cols, left_gray_8u.rows));
    right_camera_pose_in_left = initialization_.rightCameraPoseInLeft();
  }
  if (!stereo_geometry_logged_) {
    RCLCPP_INFO(
      get_logger(),
      "Stereo geometry ready: using full left/right feature sets, "
      "right camera in left: tx=%.4f ty=%.4f tz=%.4f",
      right_camera_pose_in_left.translation().x(),
      right_camera_pose_in_left.translation().y(),
      right_camera_pose_in_left.translation().z());
    stereo_geometry_logged_ = true;
  }

  if (!isInitialized()) {
    bool enqueue_initial_keyframe = false;
    {
      std::lock_guard<std::mutex> lock(initialization_mutex_);
      if (!initial_keyframe_pending_) {
        initial_keyframe_pending_ = true;
        enqueue_initial_keyframe = true;
      }
    }

    if (enqueue_initial_keyframe) {
      visual_slam::map::LocalMapping::KeyframeJob job;
      job.initial = true;
      job.keyframe_id = next_keyframe_id_++;
      job.stamp_sec = rclcpp::Time(left_image.header.stamp).seconds();
      job.pose_world_to_cam = Eigen::Isometry3d::Identity();
      job.header = left_image.header;
      job.P_left_34 = left_camera_manager_.rect_P_;
      job.P_right_34 = right_camera_manager_.rect_P_;
      job.left_color_bgr8 = left_color_bgr8;
      job.left_gray_8u = left_gray_8u;
      job.right_gray_8u = right_gray_8u;
      job.keypoints_left = left_keypoints;
      job.keypoints_right = right_keypoints;
      job.descriptors_left = left_descriptors;
      job.descriptors_right = right_descriptors;
      last_selected_keyframe_pose_ = job.pose_world_to_cam.inverse();
      local_mapping_->insertKeyframe(std::move(job));
      RCLCPP_INFO(get_logger(), "Initial keyframe candidate queued for LocalMapping");
    }
  } else {
    const auto stereo_points = feature_.createStereoFeaturePoints(
      left_camera_manager_.rect_P_, right_camera_manager_.rect_P_,
      left_keypoints, left_descriptors, right_keypoints, right_descriptors,
      param_.stereo_max_vertical_disparity_px_,
      param_.stereo_max_descriptor_distance_, param_.stereo_cross_check_,
      param_.stereo_init_min_depth_m_, param_.stereo_init_max_depth_m_);
    Eigen::Isometry3d pose_prior = current_pose_;
    if (param_.motion_prediction_enabled_ && previous_tracking_pose_.has_value()) {
      const auto predicted_pose = predictConstantVelocityPose(
        previous_tracking_pose_.value(), current_pose_,
        param_.motion_prediction_dt_s_,
        param_.motion_prediction_max_translation_m_,
        param_.motion_prediction_max_rotation_deg_);
      if (predicted_pose.has_value()) {
        pose_prior = predicted_pose.value();
      }
    }
    const visual_slam::map::Frame frame = pose_optimization_.processStereoTrackingFrame(
      left_image, left_keypoints, left_descriptors, stereo_points, pose_prior,
      map_db_);
    const Eigen::Isometry3d last_pose = current_pose_;
    const bool tracking_pose_accepted =
      trackingPoseAccepted(pose_optimization_.lastTrackStage()) && finiteIsometry(frame.pose);
    if (tracking_pose_accepted) {
      current_pose_ = frame.pose;
      previous_tracking_pose_ = last_pose;
    }
    publishPoseTf(left_image.header, current_pose_);
    publishOdometry(left_image.header, current_pose_);
    publishProjectionDebugImage(
      left_image.header, left_gray_8u, left_keypoints,
      current_pose_);

    const auto latest_keyframe = map_db_.latestKeyframe();
    const Eigen::Isometry3d current_keyframe_pose = current_pose_.inverse();
    const Eigen::Isometry3d keyframe_selection_pose =
      last_selected_keyframe_pose_.value_or(
      latest_keyframe.has_value() ?
      latest_keyframe->pose :
      current_keyframe_pose);
    const std::string track_stage = pose_optimization_.lastTrackStage();
    size_t new_map_point_candidates = 0;
    size_t matched_existing_features = 0;
    if (latest_keyframe.has_value()) {
      visual_slam::map::Submap submap(submap_params_);
      const auto existing_matches = submap.matchExistingMapPoints(
        map_db_, left_keypoints, left_descriptors, current_pose_,
        left_camera_manager_.rect_P_, cv::Size(left_gray_8u.cols, left_gray_8u.rows),
        next_keyframe_id_);
      matched_existing_features = existing_matches.matched_count;
      new_map_point_candidates = feature_.countStereoMapPointCandidates(
        left_camera_manager_.rect_P_, right_camera_manager_.rect_P_,
        left_keypoints, left_descriptors, right_keypoints, right_descriptors,
        param_.stereo_max_vertical_disparity_px_,
        param_.stereo_max_descriptor_distance_, param_.stereo_cross_check_,
        existing_matches.unmatched_features);
    }
    visual_slam::map::Keyframe::SuccessorDecision keyframe_decision;
    if (latest_keyframe.has_value()) {
      keyframe_decision = visual_slam::map::Keyframe::evaluateSuccessor(
        current_keyframe_pose, keyframe_selection_pose,
        visual_slam::map::Keyframe::SuccessorParams{
        param_.keyframe_min_tracked_correspondences_,
        param_.keyframe_min_visible_map_points_,
        param_.keyframe_min_new_map_points_,
        param_.keyframe_view_change_deg_,
        param_.keyframe_min_feature_overlap_ratio_},
        pose_optimization_.lastCorrespondenceCount(),
        new_map_point_candidates,
        matched_existing_features,
        left_keypoints.size());
    }

    if (keyframe_decision.create) {
      visual_slam::map::LocalMapping::KeyframeJob job;
      job.initial = false;
      job.keyframe_id = next_keyframe_id_++;
      job.stamp_sec = rclcpp::Time(left_image.header.stamp).seconds();
      job.pose_world_to_cam = current_pose_;
      job.header = left_image.header;
      job.P_left_34 = left_camera_manager_.rect_P_;
      job.P_right_34 = right_camera_manager_.rect_P_;
      job.left_color_bgr8 = left_color_bgr8;
      job.left_gray_8u = left_gray_8u;
      job.right_gray_8u = right_gray_8u;
      job.keypoints_left = left_keypoints;
      job.keypoints_right = right_keypoints;
      job.descriptors_left = left_descriptors;
      job.descriptors_right = right_descriptors;
      last_selected_keyframe_pose_ = current_keyframe_pose;
      local_mapping_->insertKeyframe(std::move(job));
      RCLCPP_INFO(
        get_logger(),
        "Tracking selected keyframe candidate: id=%zu track=%s corr=%d "
        "visible_map_points=%zu overlap=%.2f new3d=%zu rot=%.2fdeg "
        "reason[low_track=%d low_visible=%d low_overlap=%d new=%d view=%d]",
        next_keyframe_id_ - 1, track_stage.c_str(),
        pose_optimization_.lastCorrespondenceCount(), matched_existing_features,
        keyframe_decision.feature_overlap_ratio, new_map_point_candidates,
        keyframe_decision.rotation_deg,
        keyframe_decision.tracking_quality_low ? 1 : 0,
        keyframe_decision.map_points_visible_low ? 1 : 0,
        keyframe_decision.feature_overlap_low ? 1 : 0,
        keyframe_decision.many_new_points ? 1 : 0,
        keyframe_decision.view_changed ? 1 : 0);
    }

    RCLCPP_INFO(
      get_logger(),
      "Tracking: stage=%s correspondences=%d keyframes=%zu map_points=%zu",
      pose_optimization_.lastTrackStage().c_str(),
      pose_optimization_.lastCorrespondenceCount(),
      map_db_.allKeyframes().size(), map_db_.allMapPoints().size());
  }

  stereo_debug_visualizer_.publishOrbMatches(
    left_image.header, left_gray_8u, left_keypoints, left_descriptors,
    right_gray_8u, right_keypoints, right_descriptors);
  // if (stereo_debug_visualizer_.densePointsEnabled())
  // {
  //   const auto stereo_points = feature_.createDenseStereoMapPoints(
  //     left_camera_manager_.rect_P_, right_camera_manager_.rect_P_,
  //     left_gray_8u, right_gray_8u,
  //     param_.stereo_init_min_depth_m_, param_.stereo_init_max_depth_m_, 0,
  //     0);
  //   stereo_debug_visualizer_.publishDenseStereoPoints(
  //     "base_link", left_image.header, stereo_points);
  // }
}
