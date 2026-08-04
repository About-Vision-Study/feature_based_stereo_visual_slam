#include "visual_slam/ros/ros_node.hpp"

#include <algorithm>

#include "visual_slam/ros/params/local_mapping_params.hpp"
#include "visual_slam/ros/params/rectifier_params.hpp"
#include "visual_slam/ros/params/tracking_frontend_params.hpp"

RosNode::RosNode(const rclcpp::NodeOptions & options)
: Node("visual_slam", options),
  node_params_(visual_slam::params::loadNodeParams(*this)),
  stereo_params_(visual_slam::params::loadStereoParams(*this)),
  pose_optimization_params_(visual_slam::params::loadPoseOptimizationParams(*this)),
  components_(visual_slam::assembleSlamComponents(*this)),
  rectifier_(visual_slam::params::loadRectifierParams(*this), get_logger()),
  initialization_(
    stereo_params_.min_matches, stereo_params_.min_initial_map_points,
    stereo_params_.max_vertical_disparity_px,
    stereo_params_.init_min_depth_m, stereo_params_.init_max_depth_m,
    stereo_params_.init_median_span_ratio),
  pose_optimization_(
    pose_optimization_params_.min_feature_count,
    pose_optimization_params_.stereo_vo_min_correspondences,
    *components_.local_refiner_factory,
    pose_optimization_params_.coarse_tracking),
  stereo_debug_visualizer_(
    *this, node_params_.debug_mode ? node_params_.output_orb_debug_image_topic : "",
    node_params_.debug_mode ? node_params_.output_map_points_topic : "",
    node_params_.debug_mode ? node_params_.output_global_map_points_topic : "",
    node_params_.debug_mode ? node_params_.output_keyframe_poses_topic : "",
    node_params_.debug_mode ? node_params_.output_graph_markers_topic : "",
    node_params_.debug_mode ? node_params_.output_covisibility_markers_topic : "",
    node_params_.debug_mode ? node_params_.output_dense_map_points_topic : "",
    node_params_.debug_mode ? node_params_.output_keyframe_path_topic : "",
    stereo_params_.max_vertical_disparity_px)
{
  output_publisher_ = std::make_unique<visual_slam::OutputPublisher>(
    *this, node_params_.output_odometry_topic,
    node_params_.debug_mode ? node_params_.output_projection_debug_image_topic : "",
    *components_.map_store, *components_.local_refiner_factory,
    node_params_.output_path_topic);

  if (!node_params_.input_gps_fix_topic.empty() &&
    !node_params_.output_ground_truth_path_topic.empty())
  {
    visual_slam::GpsGroundTruth::Params ground_truth_params;
    ground_truth_params.fix_topic = node_params_.input_gps_fix_topic;
    ground_truth_params.imu_topic = node_params_.input_imu_topic;
    ground_truth_params.path_topic = node_params_.output_ground_truth_path_topic;
    ground_truth_params.min_heading_distance_m =
      node_params_.ground_truth_min_heading_distance_m;
    gps_ground_truth_ = std::make_unique<visual_slam::GpsGroundTruth>(
      *this, ground_truth_params,
      [this]() {return output_publisher_->lastPosition();});
  }

  // The LocalMapping callback runs on the mapping thread but only after the
  // frontend (created right below) has queued the initial keyframe.
  local_mapping_ = std::make_unique<visual_slam::map::LocalMapping>(
    *this, visual_slam::params::loadLocalMappingParams(*this),
    *components_.map_store,
    *components_.stereo_triangulator, *components_.dense_stereo_mapper,
    initialization_, pose_optimization_, *components_.local_refiner_factory,
    stereo_debug_visualizer_, initialization_mutex_,
    [this]() {frontend_->onInitialKeyframeProcessed();});

  frontend_ = std::make_unique<visual_slam::tracking::TrackingFrontend>(
    visual_slam::params::loadTrackingFrontendParams(*this), rectifier_,
    *components_.feature_extractor, *components_.stereo_triangulator,
    initialization_, pose_optimization_, *components_.local_refiner_factory,
    *components_.map_store, *local_mapping_,
    initialization_mutex_, get_logger());

  local_mapping_->start();

  if (!node_params_.input_imu_topic.empty()) {
    imu_sub_ = create_subscription<sensor_msgs::msg::Imu>(
      node_params_.input_imu_topic, rclcpp::SensorDataQoS(),
      [this](const sensor_msgs::msg::Imu::ConstSharedPtr msg) {
        const auto & q = msg->orientation;
        frontend_->addImuOrientation(
          rclcpp::Time(msg->header.stamp).seconds(),
          Eigen::Quaterniond(q.w, q.x, q.y, q.z));
      });
    RCLCPP_INFO(
      get_logger(), "IMU rotation prior enabled on \"%s\"",
      node_params_.input_imu_topic.c_str());
  }

  const rclcpp::QoS qos = visual_slam::params::qosFromPolicy(
    node_params_.history_policy, node_params_.reliability_policy);
  const rmw_qos_profile_t rmw_qos = qos.get_rmw_qos_profile();
  left_image_sub_.subscribe(this, node_params_.input_left_cam_topic, rmw_qos);
  right_image_sub_.subscribe(this, node_params_.input_right_cam_topic, rmw_qos);

  const unsigned sync_queue = static_cast<unsigned>(std::max(1, node_params_.stereo_sync_queue_size));
  stereo_sync_ = std::make_shared<message_filters::Synchronizer<StereoSyncPolicy>>(StereoSyncPolicy(sync_queue), left_image_sub_, right_image_sub_);
  stereo_sync_->registerCallback(&RosNode::stereoImageCallback, this);

  RCLCPP_INFO(
    get_logger(),
    "Tracking input ready: stereo ApproximateTime sync (queue=%u) on "
    "\"%s\" + \"%s\"",
    sync_queue, node_params_.input_left_cam_topic.c_str(),
    node_params_.input_right_cam_topic.c_str());
}

RosNode::~RosNode()
{
  if (local_mapping_)
    local_mapping_->requestFinish();
}

void RosNode::stereoImageCallback(
  const sensor_msgs::msg::Image::ConstSharedPtr & left,
  const sensor_msgs::msg::Image::ConstSharedPtr & right)
{
  sensor_msgs::msg::Image left_image;
  sensor_msgs::msg::Image right_image;
  if (!rectifier_.rectifyPair(*left, *right, left_image, right_image))
  {
    RCLCPP_WARN(get_logger(),
      "Failed to rectify stereo images before feature extraction");
    return;
  }

  output_publisher_->publishStaticTfIfNeeded(left_image.header);

  visual_slam::tracking::StereoFrame frame;
  if (!frontend_->prepareFrame(left_image, right_image, frame))
    return;


  if (!rectifier_.projectionsValid())
  {
    RCLCPP_WARN(
      get_logger(), "Stereo projection matrices are unavailable; "
      "cannot compute feature depth/map points");
  }
  else if (!frontend_->isInitialized())
  {
    frontend_->enqueueInitialKeyframeOnce(frame);
  }
  else
  {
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
