#include "visual_slam/ros/ros_node.hpp"

#include <opencv2/imgproc.hpp>
#include <sensor_msgs/image_encodings.hpp>

#include "visual_slam/core/image_utils.hpp"
#include "visual_slam/optimization/ceres_bundle_adjuster.hpp"
#include "visual_slam/optimization/ceres_pose_solver.hpp"

namespace visual_slam
{

RosNode::RosNode(const rclcpp::NodeOptions & options)
: Node("visual_slam", options),
  params_(loadParams(*this)),
  feature_extractor_(std::make_unique<OrbExtractor>(params_.orb)),
  stereo_triangulator_(std::make_unique<BfStereoTriangulator>(params_.stereo)),
  pose_solver_(std::make_unique<CeresPoseSolver>(CeresPoseSolver::Params{})),
  bundle_adjuster_(std::make_unique<CeresBundleAdjuster>()),
  pose_graph_(std::make_unique<CeresPoseGraph>(params_.pose_graph)),
  loop_detector_(std::make_unique<PnpLoopDetector>(params_.loop)),
  rectifier_(params_.rectifier, get_logger()),
  submap_(params_.submap),
  local_ba_(params_.local_ba, *bundle_adjuster_),
  dense_map_(params_.dense_map),
  local_mapping_(
      params_.mapping, rectifier_.camera(), map_, submap_, local_ba_, *pose_graph_, *loop_detector_, [this](const KeyframeJob & job) { onKeyframe(job); },
      get_logger().get_child("local_mapping")),
  pose_tracker_(params_.tracker, *pose_solver_),
  frontend_(params_.frontend, rectifier_.camera(), *feature_extractor_, *stereo_triangulator_, pose_tracker_, *loop_detector_, submap_, map_, local_mapping_,
            get_logger()),
  output_publisher_(*this)
{
  if(params_.debug_mode)
  {
    visualizer_ = std::make_unique<DebugVisualizer>(*this);
  }
  if(!params_.gps_fix_topic.empty())
  {
    GpsGroundTruth::Params ground_truth;
    ground_truth.fix_topic = params_.gps_fix_topic;
    ground_truth.imu_topic = params_.imu_topic;
    gps_ground_truth_ = std::make_unique<GpsGroundTruth>(*this, ground_truth, [this]() { return output_publisher_.lastPosition(); });
  }
  local_mapping_.start();
  subscribe();
}

RosNode::~RosNode()
{
  local_mapping_.stop();
}

void RosNode::subscribe()
{
  if(!params_.imu_topic.empty())
  {
    imu_sub_ = create_subscription<sensor_msgs::msg::Imu>(params_.imu_topic, rclcpp::SensorDataQoS(), [this](const sensor_msgs::msg::Imu::ConstSharedPtr msg) {
      const auto & q = msg->orientation;
      frontend_.addImuOrientation(rclcpp::Time(msg->header.stamp).seconds(), Eigen::Quaterniond(q.w, q.x, q.y, q.z));
    });
  }

  constexpr uint32_t kSyncQueueSize = 30;
  const auto qos = rclcpp::QoS(rclcpp::KeepLast(10)).best_effort().get_rmw_qos_profile();
  left_image_sub_.subscribe(this, params_.left_cam_topic, qos);
  right_image_sub_.subscribe(this, params_.right_cam_topic, qos);
  stereo_sync_ = std::make_unique<message_filters::Synchronizer<StereoSyncPolicy>>(StereoSyncPolicy(kSyncQueueSize), left_image_sub_, right_image_sub_);
  stereo_sync_->registerCallback(&RosNode::stereoCallback, this);
  RCLCPP_INFO(get_logger(), "Stereo input: \"%s\" + \"%s\"", params_.left_cam_topic.c_str(), params_.right_cam_topic.c_str());
}

void RosNode::stereoCallback(const Image::ConstSharedPtr & left, const Image::ConstSharedPtr & right)
{
  auto frame = std::make_shared<StereoFrame>();
  frame->header = left->header;
  frame->left_bgr = convertImage(*left, sensor_msgs::image_encodings::BGR8);
  frame->right_gray = convertImage(*right, sensor_msgs::image_encodings::MONO8);
  if(frame->left_bgr.empty() || frame->right_gray.empty())
  {
    RCLCPP_WARN(get_logger(), "Unsupported image encoding: left=%s right=%s", left->encoding.c_str(), right->encoding.c_str());
    return;
  }
  if(!rectifier_.camera().valid() || !rectifier_.rectify(frame->left_bgr, frame->right_gray))
  {
    RCLCPP_WARN_THROTTLE(get_logger(), *get_clock(), 5000, "Stereo calibration is incomplete; skipping frames");
    return;
  }
  cv::cvtColor(frame->left_bgr, frame->left_gray, cv::COLOR_BGR2GRAY);
  if(!frontend_.extract(*frame))
  {
    return;
  }

  const auto pose = frontend_.process(frame);
  if(pose)
  {
    output_publisher_.publishPose(frame->header, *pose);
  }
  if(visualizer_)
  {
    visualizer_->publishStereoOverlay(*frame);
    if(pose)
    {
      visualizer_->publishProjectionOverlay(*frame, *pose, rectifier_.camera().left, map_);
    }
  }
}

void RosNode::onKeyframe(const KeyframeJob & job)
{
  constexpr size_t kDensePublishEveryNKeyframes = 3;
  if(!visualizer_)
  {
    return;
  }
  visualizer_->publishMap(job.frame->header, map_, submap_, *pose_graph_);
  if(dense_map_.enabled())
  {
    dense_map_.addKeyframe(job.keyframe_id, *job.frame, rectifier_.camera());
    if(++keyframes_since_dense_publish_ >= kDensePublishEveryNKeyframes)
    {
      keyframes_since_dense_publish_ = 0;
      visualizer_->publishDenseMap(job.frame->header, dense_map_.worldPoints(map_));
    }
  }
}

}  // namespace visual_slam
