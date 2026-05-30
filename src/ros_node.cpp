#include "visual_slam/ros_node.hpp"

#include <algorithm>
#include <cmath>

#include <cv_bridge/cv_bridge.h>
#include <geometry_msgs/msg/transform_stamped.hpp>
#include <opencv2/calib3d.hpp>
#include <opencv2/imgproc.hpp>
#include <tf2/LinearMath/Matrix3x3.h>
#include <tf2/LinearMath/Quaternion.h>

namespace
{
tf2::Quaternion cameraOpticalRotationInBase()
{
  tf2::Matrix3x3 R(
    0.0, 0.0, 1.0,
    -1.0, 0.0, 0.0,
    0.0, -1.0, 0.0);
  tf2::Quaternion q;
  R.getRotation(q);
  q.normalize();
  return q;
}
}

RosNode::RosNode(const rclcpp::NodeOptions & options)
: Node("visual_slam", options),
  param_(this),
  feature_(param_.tracking_min_feature_count_),
  initialization_(
    param_.stereo_min_matches_, param_.stereo_min_initial_map_points_, param_.stereo_max_vertical_disparity_px_,
    param_.stereo_init_min_depth_m_, param_.stereo_init_max_depth_m_, param_.stereo_init_median_span_ratio_),
  stereo_debug_visualizer_(
    *this, param_.debug_mode_ ? param_.output_orb_debug_image_topic_ : "",
    param_.debug_mode_ ? param_.output_map_points_topic_ : "",
    param_.stereo_max_vertical_disparity_px_)
{
  const rclcpp::QoS qos = param_.paramQosPolicy(param_.history_policy_, param_.reliability_policy_);
  const rmw_qos_profile_t rmw_qos = qos.get_rmw_qos_profile();
  tf_broadcaster_ = std::make_unique<tf2_ros::TransformBroadcaster>(*this);
  static_tf_broadcaster_ = std::make_unique<tf2_ros::StaticTransformBroadcaster>(*this);

  if (param_.tracking_rectification_enable_)
  {
    left_camera_manager_.rectification_ready_ =
      matFromVector(param_.tracking_rectification_left_k_, 3, 3, left_camera_manager_.rect_K_) &&
      distCoeffsFromVector(param_.tracking_rectification_left_d_, left_camera_manager_.rect_D_) &&
      matFromVector(param_.tracking_rectification_left_r_, 3, 3, left_camera_manager_.rect_R_) &&
      matFromVector(param_.tracking_rectification_left_p_, 3, 4, left_camera_manager_.rect_P_);
    right_camera_manager_.rectification_ready_ =
      matFromVector(param_.tracking_rectification_right_k_, 3, 3, right_camera_manager_.rect_K_) &&
      distCoeffsFromVector(param_.tracking_rectification_right_d_, right_camera_manager_.rect_D_) &&
      matFromVector(param_.tracking_rectification_right_r_, 3, 3, right_camera_manager_.rect_R_) &&
      matFromVector(param_.tracking_rectification_right_p_, 3, 4, right_camera_manager_.rect_P_);
    left_camera_manager_.rect_output_size_ = sizeFromVector(param_.tracking_rectification_left_rect_size_);
    right_camera_manager_.rect_output_size_ = sizeFromVector(param_.tracking_rectification_right_rect_size_);

    if (left_camera_manager_.rectification_ready_ && right_camera_manager_.rectification_ready_)
    {
      RCLCPP_INFO(get_logger(), "Image rectification before ORB extraction: ON");
    }
    else
    {
      RCLCPP_WARN(
        get_logger(),
        "tracking.rectification.enable=true but left/right calibration arrays are incomplete; using raw images.");
    }
  }
  else
  {
    RCLCPP_INFO(get_logger(), "Image rectification before ORB extraction: OFF");
  }

  left_image_sub_.subscribe(this, param_.input_left_cam_topic_, rmw_qos);
  right_image_sub_.subscribe(this, param_.input_right_cam_topic_, rmw_qos);

  const unsigned sync_queue = static_cast<unsigned>(std::max(1, param_.stereo_sync_queue_size_));
  stereo_sync_ = std::make_shared<message_filters::Synchronizer<StereoSyncPolicy>>(
    StereoSyncPolicy(sync_queue), left_image_sub_, right_image_sub_);
  stereo_sync_->registerCallback(&RosNode::stereoImageCallback, this);

  RCLCPP_INFO(
    get_logger(), "Tracking input ready: stereo ApproximateTime sync (queue=%u) on \"%s\" + \"%s\"", sync_queue,
    param_.input_left_cam_topic_.c_str(), param_.input_right_cam_topic_.c_str());
}

bool RosNode::rectifyImage(const sensor_msgs::msg::Image & src, bool left_camera, sensor_msgs::msg::Image & rectified)
{
  if (!param_.tracking_rectification_enable_)
  {
    rectified = src;
    return true;
  }

  const bool ready = left_camera ? left_camera_manager_.rectification_ready_ : right_camera_manager_.rectification_ready_;
  if (!ready)
  {
    RCLCPP_WARN_THROTTLE(
      get_logger(), *get_clock(), 5000, "Rectification requested but %s calibration is not ready",
      left_camera ? "left" : "right");
    return false;
  }

  cv::Mat & map1 = left_camera ? left_camera_manager_.rect_map1_ : right_camera_manager_.rect_map1_;
  cv::Mat & map2 = left_camera ? left_camera_manager_.rect_map2_ : right_camera_manager_.rect_map2_;
  cv::Size & cached_map_size = left_camera ? left_camera_manager_.rect_cached_map_size_ : right_camera_manager_.rect_cached_map_size_;
  const cv::Size & configured_output_size = left_camera ? left_camera_manager_.rect_output_size_ : right_camera_manager_.rect_output_size_;
  const cv::Size expected_input_size = sizeFromVector(
    left_camera ? param_.tracking_rectification_left_size_ : param_.tracking_rectification_right_size_);
  const cv::Mat & K = left_camera ? left_camera_manager_.rect_K_ : right_camera_manager_.rect_K_;
  const cv::Mat & D = left_camera ? left_camera_manager_.rect_D_ : right_camera_manager_.rect_D_;
  const cv::Mat & R = left_camera ? left_camera_manager_.rect_R_ : right_camera_manager_.rect_R_;
  const cv::Mat & P = left_camera ? left_camera_manager_.rect_P_ : right_camera_manager_.rect_P_;

  cv_bridge::CvImageConstPtr src_cv;
  try
  {
    src_cv = cv_bridge::toCvCopy(src);
  }
  catch (const cv_bridge::Exception & e)
  {
    RCLCPP_WARN_THROTTLE(get_logger(), *get_clock(), 5000, "cv_bridge failed before rectification: %s", e.what());
    return false;
  }

  if (src_cv->image.empty())
  {
    return false;
  }

  const cv::Size image_size(src_cv->image.cols, src_cv->image.rows);
  if (!expected_input_size.empty() && image_size != expected_input_size)
  {
    RCLCPP_WARN_THROTTLE(
      get_logger(), *get_clock(), 5000, "%s image size is %dx%d, but calibration expects %dx%d",
      left_camera ? "Left" : "Right", image_size.width, image_size.height, expected_input_size.width,
      expected_input_size.height);
  }

  const cv::Size output_size = configured_output_size.empty() ? image_size : configured_output_size;
  if (map1.empty() || map2.empty() || cached_map_size != output_size)
  {
    cv::initUndistortRectifyMap(K, D, R, newCameraMatrixFromProjection(P), output_size, CV_16SC2, map1, map2);
    cached_map_size = output_size;
  }

  cv::Mat rectified_image;
  cv::remap(src_cv->image, rectified_image, map1, map2, cv::INTER_LINEAR);

  cv_bridge::CvImage out;
  out.header = src.header;
  out.encoding = src_cv->encoding.empty() ? src.encoding : src_cv->encoding;
  out.image = rectified_image;
  out.toImageMsg(rectified);

  if (!rectification_logged_)
  {
    RCLCPP_INFO(
      get_logger(), "First rectified image for ORB: raw=%dx%d rectified=%dx%d encoding=%s", image_size.width,
      image_size.height, output_size.width, output_size.height, out.encoding.c_str());
    rectification_logged_ = true;
  }
  return true;
}

void RosNode::publishTfTree(const std_msgs::msg::Header & header)
{
  geometry_msgs::msg::TransformStamped map_to_base;
  map_to_base.header.stamp = header.stamp;
  map_to_base.header.frame_id = "map";
  map_to_base.child_frame_id = "base_link";
  map_to_base.transform.translation.x = 0.0;
  map_to_base.transform.translation.y = 0.0;
  map_to_base.transform.translation.z = 0.0;
  map_to_base.transform.rotation.x = 0.0;
  map_to_base.transform.rotation.y = 0.0;
  map_to_base.transform.rotation.z = 0.0;
  map_to_base.transform.rotation.w = 1.0;
  tf_broadcaster_->sendTransform(map_to_base);

  if (!static_tf_published_)
  {
    const tf2::Quaternion q_base_cam = cameraOpticalRotationInBase();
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

void RosNode::stereoImageCallback(
  const sensor_msgs::msg::Image::ConstSharedPtr & left, const sensor_msgs::msg::Image::ConstSharedPtr & right)
{
  sensor_msgs::msg::Image left_image;
  sensor_msgs::msg::Image right_image;
  if (!rectifyImage(*left, true, left_image) || !rectifyImage(*right, false, right_image))
  {
    RCLCPP_WARN_THROTTLE(get_logger(), *get_clock(), 5000, "Failed to rectify stereo images before feature extraction");
    return;
  }

  publishTfTree(left_image.header);

  std::vector<cv::KeyPoint> left_keypoints;
  std::vector<cv::KeyPoint> right_keypoints;
  cv::Mat left_descriptors;
  cv::Mat right_descriptors;
  cv::Mat left_gray_8u;
  cv::Mat right_gray_8u;

  const bool left_ok = feature_.extract(left_image, left_keypoints, left_descriptors, left_gray_8u);
  const bool right_ok = feature_.extract(right_image, right_keypoints, right_descriptors, right_gray_8u);

  if (!left_ok || !right_ok)
  {
    RCLCPP_WARN_THROTTLE(get_logger(), *get_clock(), 5000, "ORB extraction failed on stereo images");
    return;
  }

  RCLCPP_INFO_THROTTLE(
    get_logger(), *get_clock(), 2000, "ORB features: left=%zu right=%zu", left_keypoints.size(),
    right_keypoints.size());

  if (!validProjectionMatrix(left_camera_manager_.rect_P_) || !validProjectionMatrix(right_camera_manager_.rect_P_))
  {
    RCLCPP_WARN_THROTTLE(
      get_logger(), *get_clock(), 5000,
      "Stereo projection matrices are unavailable; cannot compute feature depth/map points");
    stereo_debug_visualizer_.publishOrbMatches(
      left_image.header, left_gray_8u, left_keypoints, left_descriptors, right_gray_8u, right_keypoints,
      right_descriptors);
    return;
  }

  const size_t keyframe_id = next_keyframe_id_;
  const std::vector<visual_slam::map::MapPoint> stereo_map_points = feature_.createStereoMapPoints(
    left_camera_manager_.rect_P_, right_camera_manager_.rect_P_, left_keypoints, left_descriptors,
    right_keypoints, right_descriptors, param_.stereo_max_vertical_disparity_px_, keyframe_id,
    next_map_point_id_);

  stereo_debug_visualizer_.publishMapPoints("map", left_image.header, stereo_map_points);
  RCLCPP_INFO_THROTTLE(
    get_logger(), *get_clock(), 2000, "Current stereo map points: %zu", stereo_map_points.size());

  if (!initialization_.isInitialized())
  {

    if (initialization_.tryStereoFirstKeyframe(
          stereo_map_points, left_descriptors, map_db_, keyframe_id, rclcpp::Time(left_image.header.stamp).seconds(),
          Eigen::Isometry3d::Identity()))
    {
      ++next_keyframe_id_;
      next_map_point_id_ += stereo_map_points.size();
      RCLCPP_INFO(
        get_logger(), "Stereo first keyframe accepted: map_points=%zu", map_db_.allMapPoints().size());
    }
    else
    {
      RCLCPP_WARN_THROTTLE(
        get_logger(), *get_clock(), 3000,
        "Stereo initialization pending: %s (candidate map_points=%zu)", initialization_.lastStage().c_str(),
        stereo_map_points.size());
    }
  }

  stereo_debug_visualizer_.publishOrbMatches(
    left_image.header, left_gray_8u, left_keypoints, left_descriptors, right_gray_8u, right_keypoints,
    right_descriptors);
}
