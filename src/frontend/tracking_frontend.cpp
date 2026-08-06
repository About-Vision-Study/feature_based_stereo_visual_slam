#include "visual_slam/frontend/tracking_frontend.hpp"

#include <algorithm>
#include <cmath>
#include <utility>

#include <rclcpp/logging.hpp>
#include <rclcpp/time.hpp>

#include "visual_slam/core/feature_utils.hpp"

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

const char * okOrFailed(bool ok)
{
  if (ok) {
    return "ok";
  }
  return "failed";
}

/**
 * Confidence-weighted blend of the measured pose with the motion prediction
 * (alpha = weight of the measurement). Translation is interpolated linearly,
 * rotation via quaternion slerp. Returns the measured pose unchanged when the
 * blend produces a non-finite result.
 */
Eigen::Isometry3d fuseMeasuredWithPredicted(
  const Eigen::Isometry3d & measured_world_to_cam,
  const Eigen::Isometry3d & predicted_world_to_cam, double alpha)
{
  const Eigen::Isometry3d measured = measured_world_to_cam.inverse();
  const Eigen::Isometry3d predicted = predicted_world_to_cam.inverse();
  Eigen::Isometry3d fused = Eigen::Isometry3d::Identity();
  fused.translation() =
    alpha * measured.translation() + (1.0 - alpha) * predicted.translation();
  const Eigen::Quaterniond q_measured(measured.linear());
  const Eigen::Quaterniond q_predicted(predicted.linear());
  fused.linear() =
    q_predicted.slerp(alpha, q_measured).normalized().toRotationMatrix();
  if (!finiteIsometry(fused)) {
    return measured_world_to_cam;
  }
  return fused.inverse();
}

bool trackingPoseAccepted(const std::string & track_stage)
{
  return track_stage == "coarse_3d_motion_only_ba" ||
         track_stage == "submap_motion_only_ba" ||
         track_stage == "frame_to_frame_vo";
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
  double direction = 1.0;
  if (planar_delta.dot(current_forward) < 0.0) {
    direction = -1.0;
  }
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
  const map::Submap & submap,
  map::MapStore & map_db,
  map::LocalMapping & local_mapping,
  std::mutex & initialization_mutex,
  rclcpp::Logger logger)
: params_(params),
  rectifier_(rectifier),
  extractor_(extractor),
  triangulator_(triangulator),
  initialization_(initialization),
  pose_optimization_(pose_optimization),
  submap_(submap),
  map_db_(map_db),
  local_mapping_(local_mapping),
  initialization_mutex_(initialization_mutex),
  logger_(std::move(logger)),
  relocalizer_(params.loop_closure)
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
      okOrFailed(left_ok), okOrFailed(right_ok),
      okOrFailed(left_color_ok), frame.left_image.encoding.c_str(),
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

void TrackingFrontend::applyMapCorrection()
{
  std::optional<Eigen::Isometry3d> consumed_reference_pose;
  if (reference_keyframe_pose_.has_value()) {
    const auto updated_pose =
      map_db_.keyframePose(reference_keyframe_pose_->first);
    if (updated_pose.has_value() && finiteIsometry(updated_pose.value())) {
      consumed_reference_pose = updated_pose;
      const Eigen::Isometry3d correction =
        updated_pose.value() * reference_keyframe_pose_->second.inverse();
      const double correction_m = correction.translation().norm();
      // Must stay above loop_closure.max_correction_m: a legitimate loop
      // correction can move keyframes by tens of meters, and refusing it
      // strands tracking in the pre-correction frame.
      if (correction_m > 60.0) {
        // A jump this size is not a plausible optimization update; adopting
        // it would teleport tracking. Re-cache below and keep the local pose.
        RCLCPP_WARN(
          logger_,
          "Ignoring implausible map correction: reference_keyframe=%zu "
          "correction=%.1fm",
          reference_keyframe_pose_->first, correction_m);
      } else if (finiteIsometry(correction) && correction_m > 1e-9) {
        const Eigen::Isometry3d correction_inverse = correction.inverse();
        current_pose_ = current_pose_ * correction_inverse;
        if (previous_tracking_pose_.has_value()) {
          previous_tracking_pose_ =
            previous_tracking_pose_.value() * correction_inverse;
        }
        if (last_selected_keyframe_pose_.has_value()) {
          last_selected_keyframe_pose_ =
            correction * last_selected_keyframe_pose_.value();
        }
        if (correction_m > 0.05) {
          RCLCPP_INFO(
            logger_,
            "Tracking re-anchored to corrected map: reference_keyframe=%zu "
            "correction=%.3fm",
            reference_keyframe_pose_->first, correction_m);
        }
      }
    }
  }

  const auto latest_keyframe = map_db_.latestKeyframe();
  if (!latest_keyframe.has_value()) {
    return;
  }
  if (reference_keyframe_pose_.has_value() &&
    latest_keyframe->id == reference_keyframe_pose_->first &&
    consumed_reference_pose.has_value())
  {
    // Same reference keyframe: re-cache the exact pose the correction was
    // computed from, not a second (possibly concurrently updated) read —
    // otherwise the same delta can be applied twice.
    reference_keyframe_pose_ =
      std::make_pair(latest_keyframe->id, consumed_reference_pose.value());
  } else {
    reference_keyframe_pose_ =
      std::make_pair(latest_keyframe->id, latest_keyframe->pose);
  }
}

void TrackingFrontend::addImuOrientation(
  double stamp_sec, const Eigen::Quaterniond & orientation)
{
  if (!std::isfinite(stamp_sec) || !orientation.coeffs().allFinite() ||
    orientation.norm() < 1e-6)
  {
    return;
  }
  std::lock_guard<std::mutex> lock(imu_mutex_);
  if (!imu_reference_orientation_.has_value()) {
    imu_reference_orientation_ = orientation.normalized();
  }
  imu_orientations_.emplace_back(stamp_sec, orientation.normalized());
  while (imu_orientations_.size() > 1 &&
    stamp_sec - imu_orientations_.front().first > 60.0)
  {
    imu_orientations_.pop_front();
  }
}

std::optional<Eigen::Isometry3d> TrackingFrontend::imuWorldRotationPriorAt(
  double stamp_sec) const
{
  constexpr double kMaxSampleOffsetS = 0.25;
  std::lock_guard<std::mutex> lock(imu_mutex_);
  if (!imu_reference_orientation_.has_value()) {
    return std::nullopt;
  }
  const Eigen::Quaterniond * best = nullptr;
  double best_offset = kMaxSampleOffsetS;
  for (const auto & [sample_stamp, orientation] : imu_orientations_) {
    const double offset = std::abs(sample_stamp - stamp_sec);
    if (offset <= best_offset) {
      best_offset = offset;
      best = &orientation;
    }
    if (sample_stamp > stamp_sec + kMaxSampleOffsetS) {
      break;
    }
  }
  if (best == nullptr) {
    return std::nullopt;
  }
  // Body rotation relative to the first sample = body-in-world rotation.
  const Eigen::Matrix3d rotation_body_to_world =
    (imu_reference_orientation_->conjugate() * *best).toRotationMatrix();
  if (!rotation_body_to_world.allFinite()) {
    return std::nullopt;
  }
  Eigen::Isometry3d world_to_cam = Eigen::Isometry3d::Identity();
  world_to_cam.linear() = rotation_body_to_world.transpose();
  return world_to_cam;
}

std::optional<Eigen::Quaterniond> TrackingFrontend::imuOrientationAt(
  double stamp_sec) const
{
  constexpr double kMaxSampleOffsetS = 0.25;
  std::lock_guard<std::mutex> lock(imu_mutex_);
  const Eigen::Quaterniond * best = nullptr;
  double best_offset = kMaxSampleOffsetS;
  for (const auto & [sample_stamp, orientation] : imu_orientations_) {
    const double offset = std::abs(sample_stamp - stamp_sec);
    if (offset <= best_offset) {
      best_offset = offset;
      best = &orientation;
    }
    if (sample_stamp > stamp_sec + kMaxSampleOffsetS) {
      break;
    }
  }
  if (best == nullptr) {
    return std::nullopt;
  }
  return *best;
}

std::optional<Eigen::Isometry3d> TrackingFrontend::predictPoseWithImu(
  double stamp_sec) const
{
  if (!previous_frame_stamp_sec_.has_value()) {
    return std::nullopt;
  }
  const double dt_s = stamp_sec - previous_frame_stamp_sec_.value();
  if (dt_s < 1e-3 || dt_s > 0.5) {
    return std::nullopt;
  }
  const auto previous_orientation =
    imuOrientationAt(previous_frame_stamp_sec_.value());
  const auto current_orientation = imuOrientationAt(stamp_sec);
  if (!previous_orientation.has_value() || !current_orientation.has_value()) {
    return std::nullopt;
  }
  // Body-frame rotation between the two frames; the IMU body convention
  // (x forward, y left, z up) matches the camera-body/map convention.
  const Eigen::Matrix3d relative_rotation =
    (previous_orientation->conjugate() * current_orientation.value())
    .toRotationMatrix();
  const double relative_angle_deg =
    Eigen::AngleAxisd(relative_rotation).angle() * 180.0 / M_PI;
  if (!relative_rotation.allFinite() ||
    relative_angle_deg > params_.motion_prediction_max_rotation_deg)
  {
    return std::nullopt;
  }

  const Eigen::Isometry3d current_cam_to_world = current_pose_.inverse();
  if (!finiteIsometry(current_cam_to_world)) {
    return std::nullopt;
  }

  Eigen::Vector3d velocity_body = Eigen::Vector3d::Zero();
  if (previous_tracking_pose_.has_value()) {
    const Eigen::Isometry3d previous_cam_to_world =
      previous_tracking_pose_->inverse();
    // Frame spacing is uniform enough that the last inter-frame dt stands in
    // for the previous one (per-pose stamps are not tracked).
    const Eigen::Vector3d velocity_world =
      (current_cam_to_world.translation() -
      previous_cam_to_world.translation()) / dt_s;
    velocity_body = current_cam_to_world.linear().transpose() * velocity_world;
    if (!velocity_body.allFinite() ||
      velocity_body.norm() * dt_s > params_.motion_prediction_max_translation_m)
    {
      velocity_body = Eigen::Vector3d::Zero();
    }
  }

  Eigen::Isometry3d predicted_cam_to_world = Eigen::Isometry3d::Identity();
  predicted_cam_to_world.linear() =
    current_cam_to_world.linear() * relative_rotation;
  predicted_cam_to_world.translation() =
    current_cam_to_world.translation() +
    predicted_cam_to_world.linear() * (velocity_body * dt_s);
  if (!finiteIsometry(predicted_cam_to_world)) {
    return std::nullopt;
  }
  return predicted_cam_to_world.inverse();
}

void TrackingFrontend::maybeRelocalize(const StereoFrame & frame)
{
  constexpr int kMinMissesBeforeRelocalization = 8;
  constexpr int kAttemptEveryNFrames = 4;
  constexpr size_t kRelocalizedWindowSize = 7;

  if (!params_.loop_closure.relocalization_enabled ||
    consecutive_tracking_misses_ < kMinMissesBeforeRelocalization)
  {
    return;
  }
  if (++frames_since_relocalization_attempt_ < kAttemptEveryNFrames) {
    return;
  }
  frames_since_relocalization_attempt_ = 0;

  const cv::Mat & P_left = rectifier_.leftProjection();
  if (!util::feature::validProjectionMatrix(P_left)) {
    return;
  }
  const auto result = relocalizer_.relocalize(
    frame.keypoints_left, frame.descriptors_left, map_db_,
    P_left.at<double>(0, 0), P_left.at<double>(1, 1),
    P_left.at<double>(0, 2), P_left.at<double>(1, 2));
  if (!result.has_value()) {
    return;
  }

  current_pose_ = result->pose_world_to_cam;
  // The velocity estimate and keyframe-selection reference belong to the
  // pre-loss trajectory; drop them instead of predicting across the jump.
  previous_tracking_pose_.reset();
  last_selected_keyframe_pose_.reset();
  consecutive_tracking_misses_ = 0;

  // Re-point the active submap at the relocalized area: per-frame matching
  // reads the cached window, which still holds the pre-loss neighborhood.
  const Eigen::Vector3d position = current_pose_.inverse().translation();
  std::vector<std::pair<double, size_t>> keyframes_by_distance;
  for (const auto & keyframe : map_db_.allKeyframes()) {
    keyframes_by_distance.emplace_back(
      (keyframe.pose.translation() - position).norm(), keyframe.id);
  }
  std::sort(keyframes_by_distance.begin(), keyframes_by_distance.end());
  std::vector<size_t> window_ids;
  window_ids.reserve(kRelocalizedWindowSize);
  for (const auto & [distance_m, keyframe_id] : keyframes_by_distance) {
    window_ids.push_back(keyframe_id);
    if (window_ids.size() >= kRelocalizedWindowSize) {
      break;
    }
  }
  map_db_.setActiveWindow(window_ids);

  // Re-cache the map-correction reference at the relocalized area too, so
  // the next applyMapCorrection() does not fold a stale delta into the
  // freshly recovered pose.
  const auto matched_pose = map_db_.keyframePose(result->matched_keyframe_id);
  if (matched_pose.has_value()) {
    reference_keyframe_pose_ =
      std::make_pair(result->matched_keyframe_id, matched_pose.value());
  }

  RCLCPP_INFO(
    logger_,
    "Tracking relocalized: matched_keyframe=%zu inliers=%d "
    "position=(%.1f, %.1f, %.1f) window=%zu",
    result->matched_keyframe_id, result->inliers, position.x(), position.y(),
    position.z(), window_ids.size());
}

Eigen::Isometry3d TrackingFrontend::trackFrame(const StereoFrame & frame)
{
  applyMapCorrection();

  const auto stereo_points = triangulator_.createStereoFeaturePoints(
    rectifier_.leftProjection(), rectifier_.rightProjection(),
    frame.keypoints_left, frame.descriptors_left, frame.keypoints_right,
    frame.descriptors_right, params_.stereo_max_vertical_disparity_px,
    params_.stereo_max_descriptor_distance, params_.stereo_cross_check,
    params_.stereo_min_depth_m, params_.stereo_max_depth_m);

  const double frame_stamp_sec =
    rclcpp::Time(frame.left_image.header.stamp).seconds();
  Eigen::Isometry3d pose_prior = current_pose_;
  if (params_.motion_prediction_enabled) {
    // Constant-turn-rate fallback first, then the IMU-aided prior (exact
    // inter-frame rotation) overrides it whenever samples are available.
    if (previous_tracking_pose_.has_value()) {
      const auto predicted_pose = predictConstantVelocityPose(
        previous_tracking_pose_.value(), current_pose_,
        params_.motion_prediction_dt_s,
        params_.motion_prediction_max_translation_m,
        params_.motion_prediction_max_rotation_deg);
      if (predicted_pose.has_value()) {
        pose_prior = predicted_pose.value();
      }
    }
    if (params_.use_imu_orientation) {
      const auto imu_predicted_pose = predictPoseWithImu(frame_stamp_sec);
      if (imu_predicted_pose.has_value()) {
        pose_prior = imu_predicted_pose.value();
      }
      // Rotation constraint fed to motion-only BA. Prefer the absolute
      // world-frame IMU rotation (available from the first frame, no drift).
      std::optional<Eigen::Isometry3d> rotation_prior =
        imuWorldRotationPriorAt(frame_stamp_sec);
      if (!rotation_prior.has_value()) {
        rotation_prior = imu_predicted_pose;
      }
      pose_optimization_.setRotationPrior(
        rotation_prior, params_.imu_rotation_prior_sigma_deg * M_PI / 180.0);
    } else {
      pose_optimization_.setRotationPrior(std::nullopt, 0.0);
    }
  } else {
    pose_optimization_.setRotationPrior(std::nullopt, 0.0);
  }

  const visual_slam::map::Frame tracked =
    pose_optimization_.processStereoTrackingFrame(
    frame.left_image, frame.keypoints_left, frame.descriptors_left,
    stereo_points, pose_prior, map_db_);
  const Eigen::Isometry3d last_pose = current_pose_;
  const bool tracking_pose_accepted =
    trackingPoseAccepted(pose_optimization_.lastTrackStage()) &&
    finiteIsometry(tracked.pose);
  last_tracking_accepted_ = tracking_pose_accepted;
  if (tracking_pose_accepted) {
    Eigen::Isometry3d accepted_pose = tracked.pose;
    if (params_.pose_fusion_enabled && finiteIsometry(pose_prior)) {
      // Measurement weight grows with correspondence count: a well-supported
      // pose is taken as-is, a weakly-supported one is pulled toward the
      // motion prediction instead of being published raw.
      const double support =
        static_cast<double>(pose_optimization_.lastCorrespondenceCount()) /
        std::max(1, params_.pose_fusion_full_confidence_correspondences);
      const double min_alpha = std::clamp(params_.pose_fusion_min_alpha, 0.0, 1.0);
      const double alpha = std::clamp(support, min_alpha, 1.0);
      if (alpha < 1.0) {
        accepted_pose = fuseMeasuredWithPredicted(tracked.pose, pose_prior, alpha);
      }
    }
    current_pose_ = accepted_pose;
    previous_tracking_pose_ = last_pose;
    consecutive_tracking_misses_ = 0;
  } else {
    ++consecutive_tracking_misses_;
    // 30 frames (~3s): the IMU keeps the extrapolated rotation exact, so the
    // constant-speed assumption is the only thing degrading here.
    if (params_.motion_prediction_enabled &&
      consecutive_tracking_misses_ <= 30 &&
      finiteIsometry(pose_prior) && !pose_prior.isApprox(current_pose_))
    {
      // Tracking miss: dead-reckon on the constant-velocity prediction
      // instead of freezing. A frozen pose makes the next frame's prior fall
      // further behind the real motion every frame, which turns one missed
      // frame into an unrecoverable loss; extrapolating keeps the projection
      // gates near the true pose so matching can re-acquire the map.
      current_pose_ = pose_prior;
      previous_tracking_pose_ = last_pose;
      RCLCPP_DEBUG(
        logger_, "Tracking miss (%s): dead-reckoning on motion prediction",
        pose_optimization_.lastTrackStage().c_str());
    }
    maybeRelocalize(frame);
  }
  previous_frame_stamp_sec_ = frame_stamp_sec;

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

  // Cooldown after a selection. Counted before the tracking-accepted check so
  // frames lost to tracking still burn it down — otherwise a loss followed by
  // relocalization would find the cooldown untouched and delay the keyframe
  // needed to re-seed the map. Returning here also skips the two expensive
  // per-frame calls below (existing-point matching + stereo candidate count),
  // which only ever feed the selection decision.
  ++frames_since_keyframe_;
  if (params_.keyframe.cooldown_frames > 0 &&
    frames_since_keyframe_ <=
    static_cast<size_t>(params_.keyframe.cooldown_frames))
  {
    return;
  }

  // Never mint keyframes from a rejected tracking pose: a keyframe at a
  // stale/garbage pose seeds map points at wrong world positions, which
  // poisons matching for every later frame and can blow up local BA.
  if (!last_tracking_accepted_ || !finiteIsometry(current_pose_)) {
    return;
  }

  const Eigen::Isometry3d current_keyframe_pose = current_pose_.inverse();
  const Eigen::Isometry3d keyframe_selection_pose =
    last_selected_keyframe_pose_.value_or(latest_keyframe->pose);

  const auto existing_matches = submap_.matchExistingMapPoints(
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
  frames_since_keyframe_ = 0;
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
    static_cast<int>(keyframe_decision.tracking_quality_low),
    static_cast<int>(keyframe_decision.map_points_visible_low),
    static_cast<int>(keyframe_decision.feature_overlap_low),
    static_cast<int>(keyframe_decision.many_new_points),
    static_cast<int>(keyframe_decision.view_changed));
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
