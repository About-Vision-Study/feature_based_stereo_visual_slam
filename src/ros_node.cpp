#include "visual_slam/ros_node.hpp"

#include <algorithm>

RosNode::RosNode(const rclcpp::NodeOptions & options)
: Node("visual_slam", options),
  param_(this),
  rectifier_(param_.rectifierParams(), get_logger()),
  feature_(param_.tracking_min_feature_count_, param_.orbParams()),
  initialization_(
    param_.stereo_min_matches_, param_.stereo_min_initial_map_points_,
    param_.stereo_max_vertical_disparity_px_,
    param_.stereo_init_min_depth_m_, param_.stereo_init_max_depth_m_,
    param_.stereo_init_median_span_ratio_),
  pose_optimization_(
    param_.tracking_min_feature_count_,
    param_.tracking_stereo_vo_min_correspondences_,
    param_.submapParams(), param_.coarseTrackingParams()),
  stereo_debug_visualizer_(
    *this, param_.debug_mode_ ? param_.output_orb_debug_image_topic_ : "",
    param_.debug_mode_ ? param_.output_map_points_topic_ : "",
    param_.debug_mode_ ? param_.output_global_map_points_topic_ : "",
    param_.debug_mode_ ? param_.output_keyframe_poses_topic_ : "",
    param_.debug_mode_ ? param_.output_graph_markers_topic_ : "",
    param_.debug_mode_ ? param_.output_dense_map_points_topic_ : "",
    param_.stereo_max_vertical_disparity_px_)
{
  output_publisher_ = std::make_unique<visual_slam::OutputPublisher>(
    *this, param_.output_odometry_topic_,
    param_.debug_mode_ ? param_.output_projection_debug_image_topic_ : "",
    map_db_);

  // The LocalMapping callback runs on the mapping thread but only after the
  // frontend (created right below) has queued the initial keyframe.
  local_mapping_ = std::make_unique<visual_slam::map::LocalMapping>(
    *this, param_.localMappingParams(), map_db_, feature_, initialization_,
    pose_optimization_, stereo_debug_visualizer_, initialization_mutex_,
    [this]() {frontend_->onInitialKeyframeProcessed();});

  frontend_ = std::make_unique<visual_slam::tracking::TrackingFrontend>(
    param_.trackingFrontendParams(), rectifier_, feature_, initialization_,
    pose_optimization_, map_db_, *local_mapping_, initialization_mutex_,
    get_logger());

  local_mapping_->start();

  const rclcpp::QoS qos =
    param_.paramQosPolicy(param_.history_policy_, param_.reliability_policy_);
  const rmw_qos_profile_t rmw_qos = qos.get_rmw_qos_profile();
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
}

RosNode::~RosNode()
{
  if (local_mapping_) {
    local_mapping_->requestFinish();
  }
}

void RosNode::stereoImageCallback(
  const sensor_msgs::msg::Image::ConstSharedPtr & left,
  const sensor_msgs::msg::Image::ConstSharedPtr & right)
{
  sensor_msgs::msg::Image left_image;
  sensor_msgs::msg::Image right_image;
  if (!rectifier_.rectifyPair(*left, *right, left_image, right_image)) {
    RCLCPP_WARN(
      get_logger(),
      "Failed to rectify stereo images before feature extraction");
    return;
  }

  output_publisher_->publishStaticTfIfNeeded(left_image.header);

  visual_slam::tracking::StereoFrame frame;
  if (!frontend_->prepareFrame(left_image, right_image, frame)) {
    return;
  }

  if (!rectifier_.projectionsValid()) {
    RCLCPP_WARN(
      get_logger(), "Stereo projection matrices are unavailable; "
      "cannot compute feature depth/map points");
  } else if (!frontend_->isInitialized()) {
    frontend_->enqueueInitialKeyframeOnce(frame);
  } else {
    const Eigen::Isometry3d pose = frontend_->trackFrame(frame);
    output_publisher_->publishPose(frame.left_image.header, pose);
    output_publisher_->publishProjectionDebugImage(
      frame.left_image.header, frame.left_gray_8u, frame.keypoints_left,
      pose, rectifier_.leftProjection());
    frontend_->selectKeyframe(frame);
  }

  stereo_debug_visualizer_.publishOrbMatches(
    frame.left_image.header, frame.left_gray_8u, frame.keypoints_left,
    frame.descriptors_left, frame.right_gray_8u, frame.keypoints_right,
    frame.descriptors_right);
}
