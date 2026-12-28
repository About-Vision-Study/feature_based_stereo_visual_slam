#include "visual_slam/frontend/tracking_frontend.hpp"

#include <algorithm>
#include <chrono>
#include <utility>

#include <rclcpp/logging.hpp>
#include <rclcpp/time.hpp>

namespace visual_slam
{

namespace
{

/** Must exceed loop_closure.max_correction_m, or tracking strands itself in the pre-correction frame. */
constexpr double kMaxMapCorrectionM = 60.0;
constexpr int kMaxDeadReckoningFrames = 30;

double elapsedMs(const std::chrono::steady_clock::time_point & start)
{
  return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
}

}  // namespace

TrackingFrontend::TrackingFrontend(const Params & params, const StereoCamera & camera, IFeatureExtractor & extractor, const IStereoTriangulator & triangulator,
                                   PoseTracker & tracker, const ILoopDetector & loop_detector, const Submap & submap, MapStore & map,
                                   LocalMapping & local_mapping, rclcpp::Logger logger)
: params_(params),
  camera_(camera),
  extractor_(extractor),
  triangulator_(triangulator),
  tracker_(tracker),
  loop_detector_(loop_detector),
  submap_(submap),
  map_(map),
  local_mapping_(local_mapping),
  logger_(std::move(logger))
{}

bool TrackingFrontend::extract(StereoFrame & frame)
{
  const auto start = std::chrono::steady_clock::now();
  frame.left = extractor_.extract(frame.left_gray);
  frame.right = extractor_.extract(frame.right_gray);
  if(frame.left.empty() || frame.right.empty())
  {
    RCLCPP_WARN(logger_, "Feature extraction failed: left=%zu right=%zu", frame.left.keypoints.size(), frame.right.keypoints.size());
    return false;
  }
  frame.stereo_points = triangulator_.triangulate(frame.left, frame.right, camera_);
  RCLCPP_INFO(logger_, "Features: left=%zu right=%zu stereo_points=%zu extract_ms=%.2f", frame.left.keypoints.size(), frame.right.keypoints.size(),
              frame.stereo_points.size(), elapsedMs(start));
  return true;
}

std::optional<Eigen::Isometry3d> TrackingFrontend::process(const std::shared_ptr<const StereoFrame> & frame)
{
  if(!local_mapping_.initialized())
  {
    if(local_mapping_.readyForInitialKeyframe())
    {
      queueKeyframe(frame);
    }
    return std::nullopt;
  }
  track(*frame);
  selectKeyframe(frame);
  return current_pose_;
}

void TrackingFrontend::addImuOrientation(double stamp_sec, const Eigen::Quaterniond & orientation)
{
  imu_.add(stamp_sec, orientation);
}

void TrackingFrontend::track(const StereoFrame & frame)
{
  const auto start = std::chrono::steady_clock::now();
  const double stamp_sec = rclcpp::Time(frame.header.stamp).seconds();
  applyMapCorrection();

  Eigen::Isometry3d prior = current_pose_;
  std::optional<RotationPrior> rotation_prior;
  if(params_.motion_prediction_enabled)
  {
    if(previous_pose_)
    {
      prior = predictConstantVelocity(*previous_pose_, current_pose_, params_.motion_limits).value_or(prior);
    }
    if(params_.use_imu_orientation)
    {
      const auto imu_pose =
          previous_stamp_sec_ ? imu_.predict(*previous_stamp_sec_, stamp_sec, previous_pose_, current_pose_, params_.motion_limits) : std::nullopt;
      prior = imu_pose.value_or(prior);
      const auto absolute_rotation = imu_.worldToCamAt(stamp_sec);
      if(absolute_rotation || imu_pose)
      {
        rotation_prior = RotationPrior{absolute_rotation ? *absolute_rotation : *imu_pose, params_.imu_rotation_prior_sigma_deg * M_PI / 180.0};
      }
    }
  }

  std::vector<StereoPoint> stereo_points;
  std::copy_if(frame.stereo_points.begin(), frame.stereo_points.end(), std::back_inserter(stereo_points),
               [this](const StereoPoint & point) { return point.position.x() >= params_.min_depth_m && point.position.x() <= params_.max_depth_m; });
  last_result_ = tracker_.track(frame.left, stereo_points, prior, rotation_prior, map_, camera_.left);

  if(last_result_.accepted)
  {
    Eigen::Isometry3d pose = last_result_.pose;
    if(params_.pose_fusion_enabled)
    {
      const double support = static_cast<double>(last_result_.correspondences) / std::max(1, params_.pose_fusion_full_confidence_correspondences);
      const double alpha = std::clamp(support, std::clamp(params_.pose_fusion_min_alpha, 0.0, 1.0), 1.0);
      pose = alpha < 1.0 ? blendPoses(pose, prior, alpha) : pose;
    }
    previous_pose_ = std::exchange(current_pose_, pose);
    consecutive_misses_ = 0;
  }
  else
  {
    ++consecutive_misses_;
    if(params_.motion_prediction_enabled && consecutive_misses_ <= kMaxDeadReckoningFrames && !prior.isApprox(current_pose_))
    {
      previous_pose_ = std::exchange(current_pose_, prior);
    }
    relocalize(frame);
  }
  previous_stamp_sec_ = stamp_sec;

  RCLCPP_INFO(logger_, "Tracking: stage=%s correspondences=%d keyframes=%zu map_points=%zu track_ms=%.2f", last_result_.stage.c_str(),
              last_result_.correspondences, map_.keyframeCount(), map_.mapPointCount(), elapsedMs(start));
}

void TrackingFrontend::relocalize(const StereoFrame & frame)
{
  constexpr int kMinMisses = 8;
  constexpr int kAttemptEveryNFrames = 4;
  constexpr size_t kWindowSize = 7;
  if(!params_.relocalization_enabled || consecutive_misses_ < kMinMisses || ++frames_since_relocalization_ < kAttemptEveryNFrames)
  {
    return;
  }
  frames_since_relocalization_ = 0;
  const auto result = loop_detector_.relocalize(frame.left, map_, camera_.left);
  if(!result)
  {
    return;
  }

  current_pose_ = result->world_to_cam;
  previous_pose_.reset();
  last_keyframe_pose_.reset();
  consecutive_misses_ = 0;

  // Point the active submap at the keyframes around the recovered position.
  const Eigen::Vector3d position = current_pose_.inverse().translation();
  auto keyframes = map_.keyframePoses();
  std::sort(keyframes.begin(), keyframes.end(), [&](const KeyframePose & a, const KeyframePose & b) {
    return (a.second.translation() - position).squaredNorm() < (b.second.translation() - position).squaredNorm();
  });
  std::vector<size_t> window;
  for(size_t i = 0; i < std::min(kWindowSize, keyframes.size()); ++i)
  {
    window.push_back(keyframes[i].first);
  }
  map_.setActiveWindow(window);
  if(const auto matched_pose = map_.keyframePose(result->matched_id))
  {
    reference_keyframe_ = KeyframePose(result->matched_id, *matched_pose);
  }
  RCLCPP_INFO(logger_, "Tracking relocalized: matched_keyframe=%zu inliers=%zu position=(%.1f, %.1f, %.1f)", result->matched_id, result->inliers, position.x(),
              position.y(), position.z());
}

void TrackingFrontend::applyMapCorrection()
{
  std::optional<Eigen::Isometry3d> updated_pose;
  if(reference_keyframe_)
  {
    updated_pose = map_.keyframePose(reference_keyframe_->first);
  }
  if(updated_pose && isFinite(*updated_pose))
  {
    const Eigen::Isometry3d correction = *updated_pose * reference_keyframe_->second.inverse();
    const double correction_m = correction.translation().norm();
    if(correction_m > kMaxMapCorrectionM)
    {
      RCLCPP_WARN(logger_, "Ignoring implausible map correction: keyframe=%zu correction=%.1fm", reference_keyframe_->first, correction_m);
    }
    else if(correction_m > 1e-9)
    {
      const Eigen::Isometry3d correction_inverse = correction.inverse();
      current_pose_ = current_pose_ * correction_inverse;
      if(previous_pose_)
      {
        previous_pose_ = *previous_pose_ * correction_inverse;
      }
      if(last_keyframe_pose_)
      {
        last_keyframe_pose_ = correction * *last_keyframe_pose_;
      }
      if(correction_m > 0.05)
      {
        RCLCPP_INFO(logger_, "Tracking re-anchored to corrected map: keyframe=%zu correction=%.3fm", reference_keyframe_->first, correction_m);
      }
    }
  }

  const auto latest = map_.latestKeyframePose();
  if(latest && reference_keyframe_ && updated_pose && latest->first == reference_keyframe_->first)
  {
    // Keep the pose consumed above: a concurrent update must show up as next frame's correction.
    reference_keyframe_->second = *updated_pose;
  }
  else if(latest)
  {
    reference_keyframe_ = latest;
  }
}

void TrackingFrontend::selectKeyframe(const std::shared_ptr<const StereoFrame> & frame)
{
  const KeyframeParams & params = params_.keyframe;
  ++frames_since_keyframe_;
  if(frames_since_keyframe_ <= params.cooldown_frames || !last_result_.accepted)
  {
    return;
  }
  const auto latest = map_.latestKeyframePose();
  if(!latest)
  {
    return;
  }

  const size_t matched =
      submap_.matchExistingMapPoints(map_, frame->left, current_pose_, camera_.left, frame->left_gray.size(), next_keyframe_id_).updated_points.size();
  const double overlap = static_cast<double>(matched) / static_cast<double>(frame->left.keypoints.size());
  const Eigen::Isometry3d relative_pose = current_pose_ * last_keyframe_pose_.value_or(latest->second);
  const double rotation_deg = rotationAngleDeg(relative_pose.linear());

  const bool low_track = last_result_.correspondences < params.min_tracked_correspondences;
  const bool low_visible = matched < static_cast<size_t>(std::max(1, params.min_visible_map_points));
  const bool low_overlap = overlap < params.min_feature_overlap_ratio;
  const bool view_changed = rotation_deg >= params.view_change_deg;
  if(!low_track && !low_visible && !low_overlap && !view_changed)
  {
    return;
  }
  RCLCPP_INFO(logger_, "Keyframe selected: id=%zu matched=%zu overlap=%.2f rot=%.2fdeg reason[low_track=%d low_visible=%d low_overlap=%d view=%d]",
              next_keyframe_id_, matched, overlap, rotation_deg, low_track, low_visible, low_overlap, view_changed);
  queueKeyframe(frame);
}

void TrackingFrontend::queueKeyframe(const std::shared_ptr<const StereoFrame> & frame)
{
  last_keyframe_pose_ = current_pose_.inverse();
  frames_since_keyframe_ = 0;
  local_mapping_.insertKeyframe({next_keyframe_id_++, current_pose_, frame});
}

}  // namespace visual_slam
