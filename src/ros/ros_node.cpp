#include "visual_slam/ros/ros_node.hpp"

#include <algorithm>
#include <cmath>
#include <functional>
#include <iterator>
#include <stdexcept>

#include <opencv2/imgproc.hpp>
#include <sensor_msgs/image_encodings.hpp>

#include "visual_slam/core/image_utils.hpp"

namespace visual_slam
{

RosNode::RosNode(const rclcpp::NodeOptions & options)
: Node("visual_slam", options),
  params_(loadParams(*this)),
  feature_extractor_(std::make_unique<OrbExtractor>(params_.orb)),
  stereo_triangulator_(std::make_unique<BfStereoTriangulator>(params_.stereo)),
  pose_graph_(std::make_unique<CeresPoseGraph>(params_.pose_graph)),
  loop_detector_(std::make_unique<PnpLoopDetector>(params_.loop)),
  rectifiers_(makeRectifiers(params_, get_logger())),
  rig_(makeRig(params_, rectifiers_)),
  vio_optimizer_(std::make_unique<CeresVioOptimizer>(params_.optimizer, params_.vio.noise, rig_)),
  dense_map_(params_.dense_map),
  local_mapping_(
      rig_, map_, *pose_graph_, *loop_detector_, [this](const KeyframeJob & job, bool caught_up) { onKeyframe(job, caught_up); },
      get_logger().get_child("local_mapping")),
  vio_estimator_(params_.vio, rig_, *vio_optimizer_),
  frontend_(params_.frontend, rig_, *feature_extractor_, *stereo_triangulator_, vio_estimator_, local_mapping_, get_logger()),
  output_publisher_(*this)
{
  constexpr size_t kMaxWaitingFrames = 20;
  if(params_.debug_mode)
  {
    visualizer_ = std::make_unique<DebugVisualizer>(*this);
    // Only the newest frame is drawn when the overlays cannot keep up.
    overlay_worker_ = std::make_unique<Worker<Overlay>>(1, [this](const Overlay & overlay) {
      visualizer_->publishStereoOverlay(*overlay.frame);
      if(overlay.pose)
      {
        visualizer_->publishProjectionOverlay(*overlay.frame, *overlay.pose, rig_, map_);
      }
    });
  }
  if(!params_.gps_fix_topic.empty())
  {
    GpsGroundTruth::Params ground_truth;
    ground_truth.fix_topic = params_.gps_fix_topic;
    ground_truth.imu_topic = params_.imu_topic;
    gps_ground_truth_ = std::make_unique<GpsGroundTruth>(*this, ground_truth, [this]() { return output_publisher_.lastPosition(); });
  }
  local_mapping_.start();
  tracking_worker_ = std::make_unique<Worker<FramePtr>>(kMaxWaitingFrames, [this](const FramePtr & frame) { track(frame); });
  extraction_worker_ = std::make_unique<Worker<RigImages>>(kMaxWaitingFrames, [this](const RigImages & images) { extract(images); });
  subscribe();
}

RosNode::~RosNode()
{
  {
    std::lock_guard<std::mutex> lock(imu_mutex_);
    stopping_ = true;
  }
  imu_arrived_.notify_all();
  extraction_worker_->stop();
  tracking_worker_->stop();
  if(overlay_worker_)
  {
    overlay_worker_->stop();
  }
  local_mapping_.stop();
}

std::vector<StereoRectifier> RosNode::makeRectifiers(const NodeParams & params, const rclcpp::Logger & logger)
{
  std::vector<StereoRectifier> rectifiers;
  for(const auto & pair : params.pairs)
  {
    rectifiers.emplace_back(pair.rectifier, logger);
  }
  return rectifiers;
}

CameraRig RosNode::makeRig(const NodeParams & params, const std::vector<StereoRectifier> & rectifiers)
{
  CameraRig rig;
  for(size_t i = 0; i < rectifiers.size(); ++i)
  {
    const StereoPairParams & pair = params.pairs[i];
    if(pair.imu_from_camera_rotation.size() != 9 || pair.imu_from_camera_translation.size() != 3)
    {
      throw std::invalid_argument("camera_rotation needs 9 values and camera_translation 3");
    }
    const Eigen::Matrix3d R = Eigen::Map<const Eigen::Matrix<double, 3, 3, Eigen::RowMajor>>(pair.imu_from_camera_rotation.data());
    if((R * R.transpose() - Eigen::Matrix3d::Identity()).norm() > 1e-2 || R.determinant() < 0.0)
    {
      throw std::invalid_argument("camera_rotation is not a rotation matrix");
    }
    Eigen::Isometry3d imu_from_camera = Eigen::Isometry3d::Identity();
    imu_from_camera.linear() = Eigen::Quaterniond(R).normalized().toRotationMatrix();
    imu_from_camera.translation() = Eigen::Map<const Eigen::Vector3d>(pair.imu_from_camera_translation.data());

    RigCamera camera;
    camera.stereo = rectifiers[i].camera();
    camera.optical_from_imu = imu_from_camera.inverse();
    const Eigen::Isometry3d & first = rig.empty() ? camera.optical_from_imu : rig.front().optical_from_imu;
    camera.from_body = opticalInBody() * camera.optical_from_imu * first.inverse() * opticalInBody().inverse();
    rig.push_back(camera);
  }
  return rig;
}

void RosNode::subscribe()
{
  if(params_.imu_topic.empty())
  {
    RCLCPP_ERROR(get_logger(), "input.imu_topic is empty: tracking is visual-inertial and cannot run without an IMU");
  }
  else
  {
    const auto imu_qos = rclcpp::QoS(rclcpp::KeepLast(2000)).best_effort();
    imu_sub_ = create_subscription<sensor_msgs::msg::Imu>(params_.imu_topic, imu_qos, [this](const sensor_msgs::msg::Imu::ConstSharedPtr msg) { onImu(*msg); });
  }

  constexpr uint32_t kSyncQueueSize = 30;
  const auto qos = rclcpp::QoS(rclcpp::KeepLast(10)).best_effort().get_rmw_qos_profile();
  for(size_t i = 0; i < params_.pairs.size(); ++i)
  {
    const StereoPairParams & pair = params_.pairs[i];
    auto input = std::make_unique<StereoInput>();
    input->left.subscribe(this, pair.left_cam_topic, qos);
    input->right.subscribe(this, pair.right_cam_topic, qos);
    input->sync = std::make_unique<message_filters::Synchronizer<StereoSyncPolicy>>(StereoSyncPolicy(kSyncQueueSize), input->left, input->right);
    input->sync->registerCallback(std::bind(&RosNode::onStereoPair, this, i, std::placeholders::_1, std::placeholders::_2));
    stereo_inputs_.push_back(std::move(input));
    RCLCPP_INFO(get_logger(), "Stereo input: \"%s\" + \"%s\"", pair.left_cam_topic.c_str(), pair.right_cam_topic.c_str());
  }
}

void RosNode::onImu(const sensor_msgs::msg::Imu & msg)
{
  const auto & w = msg.angular_velocity;
  const auto & a = msg.linear_acceleration;
  const double stamp_sec = rclcpp::Time(msg.header.stamp).seconds();
  {
    std::lock_guard<std::mutex> lock(imu_mutex_);
    imu_queue_.push_back({stamp_sec, {w.x, w.y, w.z}, {a.x, a.y, a.z}});
    latest_imu_sec_ = std::max(latest_imu_sec_, stamp_sec);
  }
  imu_arrived_.notify_one();
}

void RosNode::onStereoPair(size_t view, const Image::ConstSharedPtr & left, const Image::ConstSharedPtr & right)
{
  constexpr double kMaxStampDifferenceS = 0.005;
  constexpr size_t kMaxIncomplete = 20;
  const double stamp_sec = rclcpp::Time(left->header.stamp).seconds();
  auto set =
      std::find_if(incomplete_.begin(), incomplete_.end(), [&](const auto & entry) { return std::abs(entry.first - stamp_sec) <= kMaxStampDifferenceS; });
  if(set == incomplete_.end())
  {
    incomplete_.emplace_back(stamp_sec, RigImages(params_.pairs.size()));
    set = std::prev(incomplete_.end());
  }
  set->second[view] = {left, right};
  if(std::all_of(set->second.begin(), set->second.end(), [](const StereoImages & images) { return images.left != nullptr; }))
  {
    if(!extraction_worker_->push(std::move(set->second)))
    {
      RCLCPP_WARN_THROTTLE(get_logger(), *get_clock(), 5000, "Dropping frames: feature extraction cannot keep up");
    }
    // Sets older than a complete one stay incomplete.
    incomplete_.erase(incomplete_.begin(), std::next(set));
  }
  else if(incomplete_.size() > kMaxIncomplete)
  {
    incomplete_.pop_front();
    RCLCPP_WARN_THROTTLE(get_logger(), *get_clock(), 5000, "Dropping frames: the stereo pairs do not arrive with the same stamps");
  }
}

void RosNode::extract(const RigImages & images)
{
  auto frame = std::make_shared<StereoFrame>();
  frame->header = images.front().left->header;
  frame->views.resize(images.size());
  for(size_t i = 0; i < images.size(); ++i)
  {
    StereoView & view = frame->views[i];
    view.left_bgr = convertImage(*images[i].left, sensor_msgs::image_encodings::BGR8);
    view.right_gray = convertImage(*images[i].right, sensor_msgs::image_encodings::MONO8);
    if(view.left_bgr.empty() || view.right_gray.empty())
    {
      RCLCPP_WARN(get_logger(), "Unsupported image encoding: left=%s right=%s", images[i].left->encoding.c_str(), images[i].right->encoding.c_str());
      return;
    }
    if(!rig_[i].stereo.valid() || !rectifiers_[i].rectify(view.left_bgr, view.right_gray))
    {
      RCLCPP_WARN_THROTTLE(get_logger(), *get_clock(), 5000, "Stereo calibration is incomplete; skipping frames");
      return;
    }
    cv::cvtColor(view.left_bgr, view.left_gray, cv::COLOR_BGR2GRAY);
  }
  frontend_.extract(*frame);
  if(!tracking_worker_->push(frame))
  {
    RCLCPP_WARN_THROTTLE(get_logger(), *get_clock(), 5000, "Dropping frames: tracking cannot keep up, or no IMU data on \"%s\" up to their stamp",
                         params_.imu_topic.c_str());
  }
}

bool RosNode::waitForImu(double stamp_sec)
{
  std::vector<ImuSample> samples;
  {
    std::unique_lock<std::mutex> lock(imu_mutex_);
    imu_arrived_.wait(lock, [&]() { return stopping_ || latest_imu_sec_ >= stamp_sec; });
    if(stopping_)
    {
      return false;
    }
    samples.swap(imu_queue_);
  }
  for(const auto & sample : samples)
  {
    vio_estimator_.addImu(sample);
  }
  return true;
}

void RosNode::track(const FramePtr & frame)
{
  if(!waitForImu(rclcpp::Time(frame->header.stamp).seconds()))
  {
    return;
  }
  const auto pose = frontend_.process(frame);
  if(pose)
  {
    output_publisher_.publishPose(frame->header, *pose);
  }
  if(overlay_worker_)
  {
    overlay_worker_->push({frame, pose});
  }
}

void RosNode::onKeyframe(const KeyframeJob & job, bool caught_up)
{
  constexpr size_t kDensePublishEveryNKeyframes = 3;
  if(!visualizer_)
  {
    return;
  }
  // The map clouds grow with the run: they wait until the mapping thread has caught up.
  if(caught_up)
  {
    visualizer_->publishMap(job.frame->header, map_, *pose_graph_);
  }
  if(dense_map_.enabled())
  {
    dense_map_.addKeyframe(job.keyframe_id, *job.frame, rig_);
    if(++keyframes_since_dense_publish_ >= kDensePublishEveryNKeyframes)
    {
      keyframes_since_dense_publish_ = 0;
      visualizer_->publishDenseMap(job.frame->header, dense_map_.worldPoints(map_));
    }
  }
}

}  // namespace visual_slam
