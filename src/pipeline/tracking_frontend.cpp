#include "visual_slam/pipeline/tracking_frontend.hpp"

#include <algorithm>
#include <cmath>
#include <utility>

#include <rclcpp/logging.hpp>
#include <rclcpp/time.hpp>

#include "visual_slam/modules/features/feature_utils.hpp"

namespace visual_slam::tracking
{

namespace
{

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

/**
 * Constant-turn-rate constant-velocity prediction in the ground plane,
 * derived from the last two accepted tracking poses. Returns nullopt when
 * the implied motion is implausible (gates) or the poses are unusable.
 */
std::optional<Eigen::Isometry3d> predictConstantVelocityPose(
  const Eigen::Isometry3d & previous_pose_world_to_cam,
  const Eigen::Isometry3d & current_pose_world_to_cam,
  double dt_s,
  double max_translation_m,
  double max_rotation_deg)
{
  if (!finiteIsometry(previous_pose_world_to_cam) ||
    !finiteIsometry(current_pose_world_to_cam) || dt_s < 1e-6)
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

TrackingFrontend::TrackingFrontend(
  const Params & params,
  const camera::StereoRectifier & rectifier,
  IFeatureExtractor & extractor,
  IStereoTriangulator & triangulator,
  Initialization & initialization,
  PoseOptimization & pose_optimization,
  const map::ILocalRefinerFactory & refiner_factory,
  map::IMapStore & map_db,
  map::LocalMapping & local_mapping,
  std::mutex & initialization_mutex,
  rclcpp::Logger logger)
: params_(params),
  rectifier_(rectifier),
  extractor_(extractor),
  triangulator_(triangulator),
  initialization_(initialization),
  pose_optimization_(pose_optimization),
  refiner_factory_(refiner_factory),
  map_db_(map_db),
  local_mapping_(local_mapping),
  initialization_mutex_(initialization_mutex),
  logger_(std::move(logger))
{
}

bool TrackingFrontend::prepareFrame(
  const sensor_msgs::msg::Image & left_image,
  const sensor_msgs::msg::Image & right_image, StereoFrame & frame)
{
  frame.left_image = left_image;

  const bool left_ok = extractor_.extract(
    frame.left_image, frame.keypoints_left,
    frame.descriptors_left, frame.left_gray_8u);
  const bool right_ok = extractor_.extract(
    right_image, frame.keypoints_right,
    frame.descriptors_right, frame.right_gray_8u);
  const bool left_color_ok = visual_slam::util::feature::imageToBgr8(
    frame.left_image, frame.left_color_bgr8);

  if (!left_ok || !right_ok || !left_color_ok) {
    RCLCPP_WARN(
      logger_,
      "Stereo image processing failed: left_orb=%s right_orb=%s "
      "left_color=%s "
      "left_encoding=%s right_encoding=%s left_features=%zu "
      "right_features=%zu",
      left_ok ? "ok" : "failed", right_ok ? "ok" : "failed",
      left_color_ok ? "ok" : "failed", frame.left_image.encoding.c_str(),
      right_image.encoding.c_str(), frame.keypoints_left.size(),
      frame.keypoints_right.size());
    return false;
  }

  RCLCPP_INFO(
    logger_, "ORB features: left=%zu right=%zu",
    frame.keypoints_left.size(), frame.keypoints_right.size());

  if (!rectifier_.projectionsValid()) {
    return true;
  }

  const cv::Mat & P_left = rectifier_.leftProjection();
  pose_optimization_.setCameraIntrinsics(
    P_left.at<double>(0, 0), P_left.at<double>(1, 1),
    P_left.at<double>(0, 2), P_left.at<double>(1, 2));

  Eigen::Isometry3d right_camera_pose_in_left;
  {
    std::lock_guard<std::mutex> lock(initialization_mutex_);
    initialization_.updateStereoGeometry(
      P_left, rectifier_.rightProjection(),
      cv::Size(frame.left_gray_8u.cols, frame.left_gray_8u.rows));
    right_camera_pose_in_left = initialization_.rightCameraPoseInLeft();
  }
  if (!stereo_geometry_logged_) {
    RCLCPP_INFO(
      logger_,
      "Stereo geometry ready: using full left/right feature sets, "
      "right camera in left: tx=%.4f ty=%.4f tz=%.4f",
      right_camera_pose_in_left.translation().x(),
      right_camera_pose_in_left.translation().y(),
      right_camera_pose_in_left.translation().z());
    stereo_geometry_logged_ = true;
  }
  return true;
}

bool TrackingFrontend::isInitialized() const
{
  std::lock_guard<std::mutex> lock(initialization_mutex_);
  return initialization_.isInitialized();
}

void TrackingFrontend::enqueueInitialKeyframeOnce(const StereoFrame & frame)
{
  {
    std::lock_guard<std::mutex> lock(initialization_mutex_);
    if (initial_keyframe_pending_) {
      return;
    }
    initial_keyframe_pending_ = true;
  }

  auto job = makeKeyframeJob(frame, true, Eigen::Isometry3d::Identity());
  last_selected_keyframe_pose_ = job.pose_world_to_cam.inverse();
  local_mapping_.insertKeyframe(std::move(job));
  RCLCPP_INFO(logger_, "Initial keyframe candidate queued for LocalMapping");
}

void TrackingFrontend::onInitialKeyframeProcessed()
{
  std::lock_guard<std::mutex> lock(initialization_mutex_);
  initial_keyframe_pending_ = false;
}

Eigen::Isometry3d TrackingFrontend::trackFrame(const StereoFrame & frame)
{
  const auto stereo_points = triangulator_.createStereoFeaturePoints(
    rectifier_.leftProjection(), rectifier_.rightProjection(),
    frame.keypoints_left, frame.descriptors_left, frame.keypoints_right,
    frame.descriptors_right, params_.stereo_max_vertical_disparity_px,
    params_.stereo_max_descriptor_distance, params_.stereo_cross_check,
    params_.stereo_min_depth_m, params_.stereo_max_depth_m);

  Eigen::Isometry3d pose_prior = current_pose_;
  if (params_.motion_prediction_enabled && previous_tracking_pose_.has_value()) {
    const auto predicted_pose = predictConstantVelocityPose(
      previous_tracking_pose_.value(), current_pose_,
      params_.motion_prediction_dt_s,
      params_.motion_prediction_max_translation_m,
      params_.motion_prediction_max_rotation_deg);
    if (predicted_pose.has_value()) {
      pose_prior = predicted_pose.value();
    }
  }

  const visual_slam::map::Frame tracked =
    pose_optimization_.processStereoTrackingFrame(
    frame.left_image, frame.keypoints_left, frame.descriptors_left,
    stereo_points, pose_prior, map_db_);
  const Eigen::Isometry3d last_pose = current_pose_;
  const bool tracking_pose_accepted =
    trackingPoseAccepted(pose_optimization_.lastTrackStage()) &&
    finiteIsometry(tracked.pose);
  if (tracking_pose_accepted) {
    current_pose_ = tracked.pose;
    previous_tracking_pose_ = last_pose;
  }

  RCLCPP_INFO(
    logger_,
    "Tracking: stage=%s correspondences=%d keyframes=%zu map_points=%zu",
    pose_optimization_.lastTrackStage().c_str(),
    pose_optimization_.lastCorrespondenceCount(),
    map_db_.allKeyframes().size(), map_db_.allMapPoints().size());
  return current_pose_;
}

void TrackingFrontend::selectKeyframe(const StereoFrame & frame)
{
  const auto latest_keyframe = map_db_.latestKeyframe();
  if (!latest_keyframe.has_value()) {
    return;
  }

  const Eigen::Isometry3d current_keyframe_pose = current_pose_.inverse();
  const Eigen::Isometry3d keyframe_selection_pose =
    last_selected_keyframe_pose_.value_or(latest_keyframe->pose);

  const auto existing_matches = refiner_factory_.create()->matchExistingMapPoints(
    map_db_, frame.keypoints_left, frame.descriptors_left, current_pose_,
    rectifier_.leftProjection(),
    cv::Size(frame.left_gray_8u.cols, frame.left_gray_8u.rows),
    next_keyframe_id_);
  const size_t matched_existing_features = existing_matches.matched_count;
  const size_t new_map_point_candidates = triangulator_.countStereoMapPointCandidates(
    rectifier_.leftProjection(), rectifier_.rightProjection(),
    frame.keypoints_left, frame.descriptors_left, frame.keypoints_right,
    frame.descriptors_right, params_.stereo_max_vertical_disparity_px,
    params_.stereo_max_descriptor_distance, params_.stereo_cross_check,
    existing_matches.unmatched_features);

  const auto keyframe_decision = visual_slam::map::Keyframe::evaluateSuccessor(
    current_keyframe_pose, keyframe_selection_pose, params_.keyframe,
    pose_optimization_.lastCorrespondenceCount(),
    new_map_point_candidates,
    matched_existing_features,
    frame.keypoints_left.size());
  if (!keyframe_decision.create) {
    return;
  }

  auto job = makeKeyframeJob(frame, false, current_pose_);
  const size_t keyframe_id = job.keyframe_id;
  last_selected_keyframe_pose_ = current_keyframe_pose;
  local_mapping_.insertKeyframe(std::move(job));
  RCLCPP_INFO(
    logger_,
    "Tracking selected keyframe candidate: id=%zu track=%s corr=%d "
    "visible_map_points=%zu overlap=%.2f new3d=%zu rot=%.2fdeg "
    "reason[low_track=%d low_visible=%d low_overlap=%d new=%d view=%d]",
    keyframe_id, pose_optimization_.lastTrackStage().c_str(),
    pose_optimization_.lastCorrespondenceCount(), matched_existing_features,
    keyframe_decision.feature_overlap_ratio, new_map_point_candidates,
    keyframe_decision.rotation_deg,
    keyframe_decision.tracking_quality_low ? 1 : 0,
    keyframe_decision.map_points_visible_low ? 1 : 0,
    keyframe_decision.feature_overlap_low ? 1 : 0,
    keyframe_decision.many_new_points ? 1 : 0,
    keyframe_decision.view_changed ? 1 : 0);
}

map::LocalMapping::KeyframeJob TrackingFrontend::makeKeyframeJob(
  const StereoFrame & frame, bool initial,
  const Eigen::Isometry3d & pose_world_to_cam)
{
  map::LocalMapping::KeyframeJob job;
  job.initial = initial;
  job.keyframe_id = next_keyframe_id_++;
  job.stamp_sec = rclcpp::Time(frame.left_image.header.stamp).seconds();
  job.pose_world_to_cam = pose_world_to_cam;
  job.header = frame.left_image.header;
  job.P_left_34 = rectifier_.leftProjection();
  job.P_right_34 = rectifier_.rightProjection();
  job.left_color_bgr8 = frame.left_color_bgr8;
  job.left_gray_8u = frame.left_gray_8u;
  job.right_gray_8u = frame.right_gray_8u;
  job.keypoints_left = frame.keypoints_left;
  job.keypoints_right = frame.keypoints_right;
  job.descriptors_left = frame.descriptors_left;
  job.descriptors_right = frame.descriptors_right;
  return job;
}

}  // namespace visual_slam::tracking
