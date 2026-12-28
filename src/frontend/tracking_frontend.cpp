#include "visual_slam/frontend/tracking_frontend.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <future>
#include <limits>
#include <numeric>
#include <utility>

#include <rclcpp/logging.hpp>
#include <rclcpp/time.hpp>

#include "visual_slam/core/pnp.hpp"

namespace visual_slam
{

namespace
{

double elapsedMs(const std::chrono::steady_clock::time_point & start)
{
  return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
}

}  // namespace

TrackingFrontend::TrackingFrontend(const Params & params, const CameraRig & rig, const IFeatureExtractor & extractor, const IStereoTriangulator & triangulator,
                                   VioEstimator & estimator, LocalMapping & local_mapping, rclcpp::Logger logger)
: params_(params),
  rig_(rig),
  extractor_(extractor),
  triangulator_(triangulator),
  estimator_(estimator),
  local_mapping_(local_mapping),
  logger_(std::move(logger))
{}

void TrackingFrontend::extract(StereoFrame & frame) const
{
  const auto start = std::chrono::steady_clock::now();
  std::vector<std::future<void>> others;
  for(size_t i = 1; i < frame.views.size(); ++i)
  {
    others.push_back(std::async(std::launch::async, [&, i]() { extractView(frame.views[i], rig_[i].stereo); }));
  }
  extractView(frame.views.front(), rig_.front().stereo);
  size_t left = frame.views.front().left.keypoints.size();
  size_t right = frame.views.front().right.keypoints.size();
  for(size_t i = 1; i < frame.views.size(); ++i)
  {
    others[i - 1].get();
    left += frame.views[i].left.keypoints.size();
    right += frame.views[i].right.keypoints.size();
  }
  RCLCPP_INFO(logger_, "Features: stamp=%.6f left=%zu right=%zu stereo_points=%zu extract_ms=%.2f", rclcpp::Time(frame.header.stamp).seconds(), left, right,
              stereoPointCount(frame), elapsedMs(start));
}

void TrackingFrontend::extractView(StereoView & view, const StereoCamera & camera) const
{
  auto right = std::async(std::launch::async, [&]() { return extractor_.extract(view.right_gray); });
  view.left = extractor_.extract(view.left_gray);
  view.right = right.get();
  view.right_columns.assign(view.left.keypoints.size(), std::numeric_limits<double>::quiet_NaN());
  if(!view.left.empty() && !view.right.empty())
  {
    view.stereo_points = triangulator_.triangulate(view.left, view.right, camera);
  }
  for(const auto & point : view.stereo_points)
  {
    view.right_columns[point.left_index] = point.right_pixel.x;
  }
}

size_t TrackingFrontend::stereoPointCount(const StereoFrame & frame)
{
  return std::accumulate(frame.views.begin(), frame.views.end(), size_t{0},
                         [](size_t count, const StereoView & view) { return count + view.stereo_points.size(); });
}

std::optional<Eigen::Isometry3d> TrackingFrontend::process(const std::shared_ptr<const StereoFrame> & frame)
{
  const auto start = std::chrono::steady_clock::now();
  std::string stage = "init";
  Matches matches;
  if(estimator_.initialized())
  {
    stage = track(*frame, matches);
    if(stage != "no_imu" && needsKeyframe(*frame, matches))
    {
      insertKeyframe(frame, matches);
    }
  }
  else if(stereoPointCount(*frame) < static_cast<size_t>(params_.min_initial_landmarks) || !estimator_.initialize(rclcpp::Time(frame->header.stamp).seconds()))
  {
    return std::nullopt;
  }
  else
  {
    insertKeyframe(frame, matches);
  }

  const NavState & state = estimator_.window().frames.back().state;
  const Eigen::Vector3d & g = estimator_.window().gravity;
  const Eigen::Isometry3d vio_pose = estimator_.cameraToWorld(estimator_.window().frames.back());
  const Eigen::Quaterniond q(vio_pose.linear());
  RCLCPP_INFO(
      logger_,
      "Tracking: stamp=%.6f stage=%s tracked=%zu landmarks=%zu track_ms=%.2f v=[%.3f %.3f %.3f] bg=[%.5f %.5f %.5f] ba=[%.4f %.4f %.4f] g=[%.4f %.4f %.4f] "
      "vio=[%.5f %.5f %.5f %.7f %.7f %.7f %.7f]",
      rclcpp::Time(frame->header.stamp).seconds(), stage.c_str(), matches.size(), estimator_.window().landmarks.size(), elapsedMs(start), state.velocity.x(),
      state.velocity.y(), state.velocity.z(), state.gyro_bias.x(), state.gyro_bias.y(), state.gyro_bias.z(), state.accel_bias.x(), state.accel_bias.y(),
      state.accel_bias.z(), g.x(), g.y(), g.z(), vio_pose.translation().x(), vio_pose.translation().y(), vio_pose.translation().z(), q.x(), q.y(), q.z(),
      q.w());
  return vio_pose.inverse() * local_mapping_.mapFromVio().inverse();
}

std::string TrackingFrontend::track(const StereoFrame & frame, Matches & matches)
{
  const double stamp_sec = rclcpp::Time(frame.header.stamp).seconds();
  if(!estimator_.predict(stamp_sec))
  {
    RCLCPP_WARN(logger_, "No IMU data for the frame at %.3f; keeping the last pose", stamp_sec);
    return "no_imu";
  }
  matches = estimator_.update(associate(frame, 1.0));
  if(matches.empty())
  {
    matches = estimator_.update(associateWide(frame));
  }
  best_tracked_ = std::max(best_tracked_, matches.size());
  imu_only_since_keyframe_ |= matches.empty();
  return matches.empty() ? "imu_only" : "vio";
}

TrackingFrontend::Matches TrackingFrontend::associate(const StereoFrame & frame, double gate_scale) const
{
  ProjectionMatchParams matching = params_.matching;
  matching.gate_px *= gate_scale;
  const auto & landmarks = estimator_.window().landmarks;
  const Eigen::Isometry3d world_to_body = estimator_.worldToCamera();
  std::vector<bool> matched(landmarks.size(), false);
  Matches matches;
  for(size_t i = 0; i < frame.views.size(); ++i)
  {
    const StereoView & view = frame.views[i];
    for(const auto & match : matchByProjection(landmarks, view.left, rig_[i].from_body * world_to_body, rig_[i].stereo.left, view.left_gray.size(), matching))
    {
      if(!matched[match.point_index])
      {
        matched[match.point_index] = true;
        matches.emplace_back(match.point_index, observe(frame, i, match.feature_index));
      }
    }
  }
  return matches;
}

TrackingFrontend::Matches TrackingFrontend::associateWide(const StereoFrame & frame) const
{
  constexpr double kWideGateScale = 4.0;
  PnpOptions options;
  options.min_inlier_ratio = 0.3;
  const Matches matches = associate(frame, kWideGateScale);
  Matches inliers;
  for(size_t i = 0; i < frame.views.size(); ++i)
  {
    Matches in_view;
    std::vector<Eigen::Vector3d> positions;
    std::vector<cv::Point2f> pixels;
    for(const auto & match : matches)
    {
      if(match.second.view == i)
      {
        in_view.push_back(match);
        positions.push_back(estimator_.window().landmarks[match.first].position);
        pixels.push_back(frame.views[i].left.keypoints[match.second.feature_index].pt);
      }
    }
    if(const auto pnp = solvePnp(positions, pixels, rig_[i].stereo.left, options))
    {
      std::transform(pnp->inliers.begin(), pnp->inliers.end(), std::back_inserter(inliers), [&](int index) { return in_view[static_cast<size_t>(index)]; });
    }
  }
  return inliers;
}

Observation TrackingFrontend::observe(const StereoFrame & frame, size_t view, size_t feature_index) const
{
  const cv::KeyPoint & keypoint = frame.views[view].left.keypoints[feature_index];
  return {estimator_.currentId(), view, feature_index, Eigen::Vector3d(keypoint.pt.x, keypoint.pt.y, frame.views[view].right_columns[feature_index]),
          params_.pixel_sigma * std::pow(params_.orb_scale_factor, std::max(0, keypoint.octave))};
}

double TrackingFrontend::parallaxPx(const Matches & matches) const
{
  std::vector<double> motions;
  for(const auto & [index, observation] : matches)
  {
    for(const auto & other : estimator_.window().landmarks[index].observations)
    {
      if(other.keyframe_id + 1 == observation.keyframe_id && other.view == observation.view)
      {
        motions.push_back((other.pixel - observation.pixel).head<2>().norm());
      }
    }
  }
  if(motions.empty())
  {
    return 0.0;
  }
  const auto median = motions.begin() + static_cast<long>(motions.size() / 2);
  std::nth_element(motions.begin(), median, motions.end());
  return *median;
}

bool TrackingFrontend::needsKeyframe(const StereoFrame & frame, const Matches & matches) const
{
  const KeyframeParams & params = params_.keyframe;
  const auto & frames = estimator_.window().frames;
  const double interval_s = frames.back().stamp_sec - frames[frames.size() - 2].stamp_sec;
  const double parallax_px = parallaxPx(matches);
  const size_t low_limit =
      std::max(static_cast<size_t>(std::max(0, params.min_tracked_points)), static_cast<size_t>(params.min_tracked_ratio * static_cast<double>(best_tracked_)));
  // Few tracked landmarks only help when the frame has stereo points to replace them.
  const bool low_track = matches.size() < low_limit && stereoPointCount(frame) >= static_cast<size_t>(params_.min_initial_landmarks);
  const bool moved = parallax_px >= params.min_parallax_px;
  // Fill the window quickly after the start: until then little constrains velocity, biases and gravity.
  const bool filling = frames.size() <= static_cast<size_t>(estimator_.windowSize());
  const bool late = interval_s >= (filling ? params.start_interval_s : params.max_interval_s);
  if(low_track || moved || late)
  {
    RCLCPP_INFO(logger_, "Keyframe selected: id=%zu tracked=%zu best=%zu parallax=%.1fpx interval=%.2fs reason[low_track=%d parallax=%d interval=%d]",
                estimator_.currentId(), matches.size(), best_tracked_, parallax_px, interval_s, low_track, moved, late);
  }
  return low_track || moved || late;
}

void TrackingFrontend::insertKeyframe(const std::shared_ptr<const StereoFrame> & frame, const Matches & matches)
{
  KeyframeJob job;
  job.keyframe_id = estimator_.currentId();
  job.frame = frame;
  job.imu_only = std::exchange(imu_only_since_keyframe_, false);
  best_tracked_ = 0;

  const auto & frames = estimator_.window().frames;
  job.vio_pose = estimator_.cameraToWorld(frames.back());
  if(frames.size() > 1)
  {
    job.previous_to_current = estimator_.cameraToWorld(frames[frames.size() - 2]).inverse() * job.vio_pose;
  }
  for(const auto & window_frame : frames)
  {
    job.window_ids.push_back(window_frame.id);
  }
  // Landmarks seen twice enter the map, relative to this keyframe.
  const Eigen::Isometry3d world_to_cam = job.vio_pose.inverse();
  for(const auto & [index, observation] : matches)
  {
    job.landmarks.push_back(estimator_.window().landmarks[index]);
    job.landmarks.back().position = world_to_cam * job.landmarks.back().position;
  }
  estimator_.keepAsKeyframe(createLandmarks(*frame, matches));
  local_mapping_.insertKeyframe(std::move(job));
}

std::vector<MapPoint> TrackingFrontend::createLandmarks(const StereoFrame & frame, const Matches & matches)
{
  const int cell_px = std::max(1, params_.landmark_cell_px);
  const Eigen::Isometry3d body_to_world = estimator_.worldToCamera().inverse();
  std::vector<MapPoint> landmarks;
  for(size_t i = 0; i < frame.views.size(); ++i)
  {
    const StereoView & view = frame.views[i];
    const Eigen::Isometry3d cam_to_world = body_to_world * rig_[i].from_body.inverse();
    cv::Mat1b occupied = cv::Mat1b::zeros(view.left_gray.rows / cell_px + 1, view.left_gray.cols / cell_px + 1);
    const auto cellOf = [&](double u, double v) -> uint8_t & { return occupied(static_cast<int>(v) / cell_px, static_cast<int>(u) / cell_px); };
    size_t count = 0;
    for(const auto & match : matches)
    {
      if(match.second.view == i)
      {
        cellOf(match.second.pixel.x(), match.second.pixel.y()) = 1;
        ++count;
      }
    }
    for(const auto & point : view.stereo_points)
    {
      if(count >= static_cast<size_t>(std::max(0, params_.max_landmarks)))
      {
        break;
      }
      const cv::Point2f & pixel = point.left_pixel;
      uint8_t & cell = cellOf(pixel.x, pixel.y);
      if(cell != 0 || point.position.x() < params_.min_depth_m || point.position.x() > params_.max_depth_m)
      {
        continue;
      }
      cell = 1;
      ++count;
      MapPoint landmark;
      landmark.id = next_landmark_id_++;
      landmark.source_keyframe_id = estimator_.currentId();
      landmark.position = cam_to_world * point.position;
      landmark.observations = {observe(frame, i, point.left_index)};
      landmark.descriptor = point.descriptor;
      const cv::Vec3b color = view.left_bgr.at<cv::Vec3b>(cv::Point(static_cast<int>(pixel.x), static_cast<int>(pixel.y)));
      landmark.b = color[0];
      landmark.g = color[1];
      landmark.r = color[2];
      landmarks.push_back(landmark);
    }
  }
  return landmarks;
}

}  // namespace visual_slam
