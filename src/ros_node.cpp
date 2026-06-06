#include "visual_slam/ros_node.hpp"

#include <algorithm>
#include <cmath>
#include <utility>

#include <cv_bridge/cv_bridge.h>
#include <geometry_msgs/msg/transform_stamped.hpp>
#include <opencv2/calib3d.hpp>
#include <opencv2/imgproc.hpp>
#include <sensor_msgs/image_encodings.hpp>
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

void filterFeaturesByRoi(
  const std::vector<cv::KeyPoint> & keypoints, const cv::Mat & descriptors, const cv::Rect & roi,
  std::vector<cv::KeyPoint> & filtered_keypoints, cv::Mat & filtered_descriptors)
{
  filtered_keypoints.clear();
  filtered_descriptors.release();
  if (keypoints.empty() || descriptors.empty()) {
    return;
  }

  const bool use_roi = roi.width > 0 && roi.height > 0;
  std::vector<int> accepted_rows;
  accepted_rows.reserve(keypoints.size());
  for (size_t i = 0; i < keypoints.size(); ++i) {
    const cv::Point rounded_point(
      static_cast<int>(std::lround(keypoints[i].pt.x)), static_cast<int>(std::lround(keypoints[i].pt.y)));
    if (!use_roi || roi.contains(rounded_point)) {
      filtered_keypoints.push_back(keypoints[i]);
      accepted_rows.push_back(static_cast<int>(i));
    }
  }

  if (accepted_rows.empty()) {
    return;
  }

  filtered_descriptors.create(static_cast<int>(accepted_rows.size()), descriptors.cols, descriptors.type());
  for (int row = 0; row < filtered_descriptors.rows; ++row) {
    descriptors.row(accepted_rows[static_cast<size_t>(row)]).copyTo(filtered_descriptors.row(row));
  }
}

void transformLocalMapPointsToWorld(
  std::vector<visual_slam::map::MapPoint> & points, const Eigen::Isometry3d & pose_world_to_cam)
{
  const Eigen::Isometry3d pose_cam_to_world = pose_world_to_cam.inverse();
  for (auto & point : points) {
    point.position = pose_cam_to_world * point.position;
  }
}
}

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
    param_.tracking_stereo_vo_max_vertical_disparity_px_, param_.tracking_stereo_vo_min_correspondences_,
    param_.submap_window_size_),
  stereo_debug_visualizer_(
    *this, param_.debug_mode_ ? param_.output_orb_debug_image_topic_ : "",
    param_.debug_mode_ ? param_.output_map_points_topic_ : "",
    param_.stereo_max_vertical_disparity_px_)
{
  const rclcpp::QoS qos = param_.paramQosPolicy(param_.history_policy_, param_.reliability_policy_);
  const rmw_qos_profile_t rmw_qos = qos.get_rmw_qos_profile();
  odometry_pub_ = create_publisher<nav_msgs::msg::Odometry>(param_.output_odometry_topic_, 10);
  if (param_.debug_mode_ && !param_.output_roi_image_topic_.empty())
  {
    roi_image_pub_ = create_publisher<sensor_msgs::msg::Image>(param_.output_roi_image_topic_, 10);
    RCLCPP_INFO(get_logger(), "Stereo ROI debug image enabled on \"%s\"", param_.output_roi_image_topic_.c_str());
  }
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

  submap_thread_ = std::thread(&RosNode::submapWorkerLoop, this);
}

RosNode::~RosNode()
{
  {
    std::lock_guard<std::mutex> lock(submap_queue_mutex_);
    submap_shutdown_ = true;
  }
  submap_queue_cv_.notify_all();
  if (submap_thread_.joinable())
  {
    submap_thread_.join();
  }
}

bool RosNode::isInitialized() const
{
  std::lock_guard<std::mutex> lock(initialization_mutex_);
  return initialization_.isInitialized();
}

void RosNode::enqueueKeyframeJob(KeyframeJob job)
{
  job.P_left_34 = job.P_left_34.clone();
  job.P_right_34 = job.P_right_34.clone();
  job.descriptors_left = job.descriptors_left.clone();
  job.descriptors_right = job.descriptors_right.clone();

  {
    std::lock_guard<std::mutex> lock(submap_queue_mutex_);
    submap_queue_.push_back(std::move(job));
  }
  submap_queue_cv_.notify_one();
}

void RosNode::submapWorkerLoop()
{
  while (rclcpp::ok())
  {
    KeyframeJob job;
    std::vector<KeyframeJob> batch;
    {
      std::unique_lock<std::mutex> lock(submap_queue_mutex_);
      submap_queue_cv_.wait(lock, [this]() {
        return submap_shutdown_ || !submap_queue_.empty();
      });
      if (submap_shutdown_ && submap_queue_.empty())
      {
        break;
      }
      job = std::move(submap_queue_.front());
      submap_queue_.pop_front();

      if (!job.initial)
      {
        batch.push_back(std::move(job));
        while (!submap_queue_.empty() && !submap_queue_.front().initial)
        {
          batch.push_back(std::move(submap_queue_.front()));
          submap_queue_.pop_front();
        }
      }
    }

    if (!batch.empty())
    {
      processSubmapJobs(batch);
    }
    else
    {
      processSubmapJob(job);
    }
  }
}

void RosNode::processSubmapJob(const KeyframeJob & job)
{
  const size_t first_point_id = next_map_point_id_;
  std::vector<visual_slam::map::MapPoint> stereo_map_points = feature_.createStereoMapPoints(
    job.P_left_34, job.P_right_34, job.keypoints_left, job.descriptors_left, job.keypoints_right,
    job.descriptors_right, param_.stereo_max_vertical_disparity_px_, job.keyframe_id, first_point_id);

  if (job.initial)
  {
    bool initialized = false;
    std::string last_stage;
    {
      std::lock_guard<std::mutex> lock(initialization_mutex_);
      initialized = initialization_.tryStereoFirstKeyframe(
        stereo_map_points, job.descriptors_left, map_db_, job.keyframe_id, job.stamp_sec,
        job.pose_world_to_cam.inverse());
      last_stage = initialization_.lastStage();
      initial_keyframe_pending_ = false;
    }

    if (initialized)
    {
      next_map_point_id_ += stereo_map_points.size();
      stereo_debug_visualizer_.publishMapPoints("map", job.header, map_db_.allMapPoints());
      RCLCPP_INFO(get_logger(), "Submap initialized first keyframe: map_points=%zu", map_db_.allMapPoints().size());
    }
    else
    {
      RCLCPP_WARN(
        get_logger(), "Submap initialization rejected: %s (candidate map_points=%zu)",
        last_stage.c_str(), stereo_map_points.size());
    }
    return;
  }

  transformLocalMapPointsToWorld(stereo_map_points, job.pose_world_to_cam);
  if (stereo_map_points.empty())
  {
    RCLCPP_WARN(get_logger(), "Submap keyframe rejected: stereo reconstruction produced no map points");
    return;
  }

  map_db_.addKeyframe(
    visual_slam::map::Keyframe(job.keyframe_id, job.stamp_sec, job.pose_world_to_cam.inverse(), job.descriptors_left));
  map_db_.addMapPoints(stereo_map_points);
  next_map_point_id_ += stereo_map_points.size();
  pose_optimization_.runFullBundleAdjustmentStub(map_db_);
  stereo_debug_visualizer_.publishMapPoints("map", job.header, map_db_.allMapPoints());
  RCLCPP_INFO(
    get_logger(), "Submap accepted keyframe: id=%zu new_points=%zu total_points=%zu",
    job.keyframe_id, stereo_map_points.size(), map_db_.allMapPoints().size());
}

void RosNode::processSubmapJobs(const std::vector<KeyframeJob> & jobs)
{
  size_t accepted_keyframes = 0;
  size_t accepted_points = 0;
  std_msgs::msg::Header latest_header;

  for (const auto & job : jobs)
  {
    const size_t first_point_id = next_map_point_id_;
    std::vector<visual_slam::map::MapPoint> stereo_map_points = feature_.createStereoMapPoints(
      job.P_left_34, job.P_right_34, job.keypoints_left, job.descriptors_left, job.keypoints_right,
      job.descriptors_right, param_.stereo_max_vertical_disparity_px_, job.keyframe_id, first_point_id);
    transformLocalMapPointsToWorld(stereo_map_points, job.pose_world_to_cam);

    if (stereo_map_points.empty())
    {
      RCLCPP_WARN(get_logger(), "Submap queued keyframe rejected: id=%zu produced no map points", job.keyframe_id);
      continue;
    }

    map_db_.addKeyframe(
      visual_slam::map::Keyframe(
        job.keyframe_id, job.stamp_sec, job.pose_world_to_cam.inverse(), job.descriptors_left));
    map_db_.addMapPoints(stereo_map_points);
    next_map_point_id_ += stereo_map_points.size();
    accepted_points += stereo_map_points.size();
    ++accepted_keyframes;
    latest_header = job.header;
  }

  if (accepted_keyframes == 0)
  {
    return;
  }

  pose_optimization_.runFullBundleAdjustmentStub(map_db_);
  stereo_debug_visualizer_.publishMapPoints("map", latest_header, map_db_.allMapPoints());
  RCLCPP_INFO(
    get_logger(), "Submap accepted queued keyframes: keyframes=%zu new_points=%zu total_points=%zu queue_batch=%zu",
    accepted_keyframes, accepted_points, map_db_.allMapPoints().size(), jobs.size());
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

void RosNode::publishStaticTfIfNeeded(const std_msgs::msg::Header & header)
{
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

void RosNode::publishPoseTf(const std_msgs::msg::Header & header, const Eigen::Isometry3d & pose_world_to_cam)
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

void RosNode::publishOdometry(const std_msgs::msg::Header & header, const Eigen::Isometry3d & pose_world_to_cam)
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

void RosNode::publishRoiImage(const std_msgs::msg::Header & header, const cv::Mat & image, const cv::Rect & roi)
{
  if (!roi_image_pub_ || image.empty())
  {
    return;
  }

  const cv::Rect image_bounds(0, 0, image.cols, image.rows);
  const cv::Rect valid_roi = roi & image_bounds;
  if (valid_roi.width <= 0 || valid_roi.height <= 0)
  {
    return;
  }

  cv_bridge::CvImage roi_msg;
  roi_msg.header = header;
  roi_msg.encoding = image.channels() == 1 ? sensor_msgs::image_encodings::MONO8 : sensor_msgs::image_encodings::BGR8;
  roi_msg.image = image(valid_roi).clone();

  sensor_msgs::msg::Image out;
  roi_msg.toImageMsg(out);
  roi_image_pub_->publish(out);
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

  publishStaticTfIfNeeded(left_image.header);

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

  cv::Rect overlap_roi;
  Eigen::Isometry3d right_camera_pose_in_left;
  {
    std::lock_guard<std::mutex> lock(initialization_mutex_);
    initialization_.updateStereoGeometry(
      left_camera_manager_.rect_P_, right_camera_manager_.rect_P_, cv::Size(left_gray_8u.cols, left_gray_8u.rows));
    overlap_roi = initialization_.overlapRoi();
    right_camera_pose_in_left = initialization_.rightCameraPoseInLeft();
  }
  if (!stereo_geometry_logged_)
  {
    RCLCPP_INFO(
      get_logger(), "Stereo overlap ROI: x=%d y=%d w=%d h=%d, right camera in left: tx=%.4f ty=%.4f tz=%.4f",
      overlap_roi.x, overlap_roi.y, overlap_roi.width, overlap_roi.height,
      right_camera_pose_in_left.translation().x(), right_camera_pose_in_left.translation().y(),
      right_camera_pose_in_left.translation().z());
    stereo_geometry_logged_ = true;
  }
  publishRoiImage(left_image.header, left_gray_8u, overlap_roi);

  std::vector<cv::KeyPoint> left_overlap_keypoints;
  std::vector<cv::KeyPoint> right_overlap_keypoints;
  cv::Mat left_overlap_descriptors;
  cv::Mat right_overlap_descriptors;
  filterFeaturesByRoi(left_keypoints, left_descriptors, overlap_roi, left_overlap_keypoints, left_overlap_descriptors);
  filterFeaturesByRoi(right_keypoints, right_descriptors, overlap_roi, right_overlap_keypoints, right_overlap_descriptors);

  if (!isInitialized())
  {
    bool enqueue_initial_keyframe = false;
    {
      std::lock_guard<std::mutex> lock(initialization_mutex_);
      if (!initial_keyframe_pending_)
      {
        initial_keyframe_pending_ = true;
        enqueue_initial_keyframe = true;
      }
    }

    if (enqueue_initial_keyframe)
    {
      KeyframeJob job;
      job.initial = true;
      job.keyframe_id = next_keyframe_id_++;
      job.stamp_sec = rclcpp::Time(left_image.header.stamp).seconds();
      job.pose_world_to_cam = Eigen::Isometry3d::Identity();
      job.header = left_image.header;
      job.P_left_34 = left_camera_manager_.rect_P_;
      job.P_right_34 = right_camera_manager_.rect_P_;
      job.keypoints_left = left_overlap_keypoints;
      job.keypoints_right = right_overlap_keypoints;
      job.descriptors_left = left_overlap_descriptors;
      job.descriptors_right = right_overlap_descriptors;
      last_selected_keyframe_pose_ = job.pose_world_to_cam.inverse();
      enqueueKeyframeJob(std::move(job));
      RCLCPP_INFO_THROTTLE(get_logger(), *get_clock(), 3000, "Initial keyframe candidate queued for submap");
    }
  }
  else
  {
    const visual_slam::map::Frame frame = pose_optimization_.processStereoTrackingFrame(
      left_image, left_keypoints, left_descriptors, right_keypoints, right_descriptors, left_camera_manager_.rect_P_,
      right_camera_manager_.rect_P_, current_pose_, map_db_);
    current_pose_ = frame.pose;
    publishPoseTf(left_image.header, current_pose_);
    publishOdometry(left_image.header, current_pose_);

    const auto latest_keyframe = map_db_.latestKeyframe();
    const Eigen::Isometry3d current_keyframe_pose = current_pose_.inverse();
    const Eigen::Isometry3d keyframe_selection_pose =
      last_selected_keyframe_pose_.value_or(
        latest_keyframe.has_value() ? latest_keyframe->pose : current_keyframe_pose);
    const bool should_create_keyframe =
      latest_keyframe.has_value() &&
      visual_slam::map::Keyframe::shouldCreateSuccessor(
        current_keyframe_pose, keyframe_selection_pose, param_.keyframe_distance_m_,
        pose_optimization_.lastCorrespondenceCount(), param_.tracking_stereo_vo_min_correspondences_);

    if (should_create_keyframe)
    {
      KeyframeJob job;
      job.initial = false;
      job.keyframe_id = next_keyframe_id_++;
      job.stamp_sec = rclcpp::Time(left_image.header.stamp).seconds();
      job.pose_world_to_cam = current_pose_;
      job.header = left_image.header;
      job.P_left_34 = left_camera_manager_.rect_P_;
      job.P_right_34 = right_camera_manager_.rect_P_;
      job.keypoints_left = left_overlap_keypoints;
      job.keypoints_right = right_overlap_keypoints;
      job.descriptors_left = left_overlap_descriptors;
      job.descriptors_right = right_overlap_descriptors;
      last_selected_keyframe_pose_ = current_keyframe_pose;
      enqueueKeyframeJob(std::move(job));
      RCLCPP_INFO(
        get_logger(), "Tracking selected keyframe candidate: id=%zu track=%s corr=%d",
        next_keyframe_id_ - 1, pose_optimization_.lastTrackStage().c_str(),
        pose_optimization_.lastCorrespondenceCount());
    }

    RCLCPP_INFO(
      get_logger(), "Tracking: stage=%s correspondences=%d keyframes=%zu map_points=%zu",
      pose_optimization_.lastTrackStage().c_str(), pose_optimization_.lastCorrespondenceCount(),
      map_db_.allKeyframes().size(), map_db_.allMapPoints().size());
  }

  stereo_debug_visualizer_.publishOrbMatches(
    left_image.header, left_gray_8u, left_keypoints, left_descriptors, right_gray_8u, right_keypoints,
    right_descriptors);
}
