#include "visual_slam/tracking.hpp"

#include <cmath>
#include <cstring>
#include <limits>

#include <cv_bridge/cv_bridge.h>
#include <gtsam/geometry/Pose3.h>
#include <opencv2/calib3d.hpp>
#include <opencv2/features2d.hpp>
#include <opencv2/imgproc.hpp>

#include <string>
#include <rclcpp/rclcpp.hpp>
#include <sensor_msgs/image_encodings.hpp>

#include "visual_slam/slam_types.hpp"

namespace
{
Eigen::Matrix3d skew(const Eigen::Vector3d & v)
{
  Eigen::Matrix3d S = Eigen::Matrix3d::Zero();
  S(0, 1) = -v.z();
  S(0, 2) = v.y();
  S(1, 0) = v.z();
  S(1, 2) = -v.x();
  S(2, 0) = -v.y();
  S(2, 1) = v.x();
  return S;
}

Eigen::Isometry3d se3Exp(const Eigen::Matrix<double, 6, 1> & xi)
{
  const Eigen::Vector3d omega = xi.head<3>();
  const Eigen::Vector3d upsilon = xi.tail<3>();

  const double theta = omega.norm();
  Eigen::Matrix3d R = Eigen::Matrix3d::Identity();
  Eigen::Matrix3d V = Eigen::Matrix3d::Identity();

  if (theta > 1e-12) {
    const Eigen::Matrix3d Omega = skew(omega);
    const Eigen::Matrix3d Omega2 = Omega * Omega;
    R = Eigen::AngleAxisd(theta, omega / theta).toRotationMatrix();
    V += ((1.0 - std::cos(theta)) / (theta * theta)) * Omega +
         ((theta - std::sin(theta)) / (theta * theta * theta)) * Omega2;
  } else {
    R += skew(omega);
    V += 0.5 * skew(omega);
  }

  Eigen::Isometry3d T = Eigen::Isometry3d::Identity();
  T.linear() = R;
  T.translation() = V * upsilon;
  return T;
}

inline bool poseInlierAt(const cv::Mat & mask, int i)
{
  if (mask.empty()) {
    return true;
  }
  if (mask.rows >= i + 1 && mask.cols >= 1) {
    return mask.at<unsigned char>(i, 0) != 0;
  }
  if (mask.cols >= i + 1 && mask.rows >= 1) {
    return mask.at<unsigned char>(0, i) != 0;
  }
  return true;
}
}  // namespace

Tracking::Tracking(
  int init_min_frames, int min_feature_count, double keyframe_distance_m, double fx, double fy, double cx,
  double cy, double gravity)
: init_min_frames_(init_min_frames),
  min_feature_count_(min_feature_count),
  keyframe_distance_m_(keyframe_distance_m),
  fx_(fx),
  fy_(fy),
  cx_(cx),
  cy_(cy)
{
  orb_ = cv::ORB::create(std::max(1000, min_feature_count_ * 3));

  auto imu_params = gtsam::PreintegrationParams::MakeSharedU(static_cast<double>(gravity));
  imu_params->accelerometerCovariance = gtsam::Matrix33::Identity(3, 3) * std::pow(0.1, 2);
  imu_params->gyroscopeCovariance = gtsam::Matrix33::Identity(3, 3) * std::pow(0.01, 2);
  imu_params->integrationCovariance = gtsam::Matrix33::Identity(3, 3) * std::pow(1e-4, 2);
  preintegrated_imu_ = std::make_shared<gtsam::PreintegratedImuMeasurements>(imu_params, current_bias_);
}

void Tracking::setCameraIntrinsics(double fx, double fy, double cx, double cy)
{
  std::lock_guard<std::mutex> lock(intrinsics_mutex_);
  fx_ = fx;
  fy_ = fy;
  cx_ = cx;
  cy_ = cy;
}

void Tracking::integrateImu(const sensor_msgs::msg::Imu & msg)
{
  std::lock_guard<std::mutex> lock(imu_mutex_);
  const double current_time = msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9;
  if (last_imu_time_ < 0.0) {
    last_imu_time_ = current_time;
    return;
  }

  const double dt = current_time - last_imu_time_;
  last_imu_time_ = current_time;
  if (dt <= 0.0) {
    return;
  }

  const Eigen::Vector3d linear_acceleration(
    msg.linear_acceleration.x, msg.linear_acceleration.y, msg.linear_acceleration.z);
  const Eigen::Vector3d angular_velocity(
    msg.angular_velocity.x, msg.angular_velocity.y, msg.angular_velocity.z);

  preintegrated_imu_->integrateMeasurement(linear_acceleration, angular_velocity, dt);
}

gtsam::Pose3 Tracking::consumePosePrediction()
{
  std::lock_guard<std::mutex> lock(imu_mutex_);
  gtsam::NavState initial_state(gtsam::Pose3(), gtsam::Vector3::Zero());
  const gtsam::NavState predicted = preintegrated_imu_->predict(initial_state, current_bias_);
  preintegrated_imu_->resetIntegrationAndSetBias(current_bias_);
  return predicted.pose();
}

bool Tracking::extractOrbFeatures(
  const sensor_msgs::msg::Image & msg, std::vector<cv::KeyPoint> & keypoints, cv::Mat & descriptors,
  cv::Mat & grayscale_8u_out)
{
  grayscale_8u_out.release();
  cv_bridge::CvImageConstPtr cv_ptr;
  try {
    cv_ptr = cv_bridge::toCvCopy(msg);
  } catch (const cv_bridge::Exception &) {
    return false;
  }

  const cv::Mat & img = cv_ptr->image;
  const std::string & enc =
    cv_ptr->encoding.empty() ? std::string(msg.encoding) : std::string(cv_ptr->encoding);
  cv::Mat gray;

  if (sensor_msgs::image_encodings::isMono(enc)) {
    if (enc == sensor_msgs::image_encodings::TYPE_16UC1 || img.depth() == CV_16U) {
      img.convertTo(gray, CV_8UC1, 1.0 / 256.0);
    } else {
      gray = img;
      if (gray.type() != CV_8UC1) {
        gray.convertTo(gray, CV_8UC1);
      }
    }
  } else if (enc == sensor_msgs::image_encodings::BGR8 || enc == sensor_msgs::image_encodings::BGR16) {
    cv::cvtColor(img, gray, cv::COLOR_BGR2GRAY);
    if (gray.depth() != CV_8U) {
      gray.convertTo(gray, CV_8UC1);
    }
  } else if (enc == sensor_msgs::image_encodings::RGB8 || enc == sensor_msgs::image_encodings::RGB16) {
    cv::cvtColor(img, gray, cv::COLOR_RGB2GRAY);
    if (gray.depth() != CV_8U) {
      gray.convertTo(gray, CV_8UC1);
    }
  } else if (enc == sensor_msgs::image_encodings::BGRA8) {
    cv::cvtColor(img, gray, cv::COLOR_BGRA2GRAY);
  } else if (enc == sensor_msgs::image_encodings::RGBA8) {
    cv::cvtColor(img, gray, cv::COLOR_RGBA2GRAY);
  } else {
    const int channels = img.channels();
    const int depth = img.depth();
    if (channels == 1 && depth == CV_8U) {
      gray = img;
    } else if (channels == 3 && depth == CV_8U) {
      cv::cvtColor(img, gray, cv::COLOR_BGR2GRAY);
    } else if (channels == 4 && depth == CV_8U) {
      cv::cvtColor(img, gray, cv::COLOR_BGRA2GRAY);
    } else {
      return false;
    }
  }

  if (gray.empty() || gray.type() != CV_8UC1) {
    return false;
  }

  grayscale_8u_out = gray;
  orb_->detectAndCompute(gray, cv::noArray(), keypoints, descriptors);
  return !keypoints.empty() && !descriptors.empty();
}

bool Tracking::takeOrbDebugOverlay(sensor_msgs::msg::Image & out)
{
  std::lock_guard<std::mutex> lock(orb_debug_mutex_);
  if (!pending_orb_overlay_.has_value()) {
    return false;
  }
  out = std::move(*pending_orb_overlay_);
  pending_orb_overlay_.reset();
  return true;
}

void Tracking::enqueueOrbDebugImage(
  const std_msgs::msg::Header & header, const cv::Mat & gray8_uc1, const std::vector<cv::KeyPoint> & keypoints)
{
  if (gray8_uc1.empty() || gray8_uc1.type() != CV_8UC1) {
    return;
  }
  cv::Mat bgr;
  cv::cvtColor(gray8_uc1, bgr, cv::COLOR_GRAY2BGR);
  cv::Mat drawn;
  cv::drawKeypoints(
    bgr, keypoints, drawn, cv::Scalar(0, 255, 0), cv::DrawMatchesFlags::DRAW_RICH_KEYPOINTS);

  const std::string label =
    "ORB features: " + std::to_string(keypoints.size()) + "  init_ok=" + (initialized_ ? "yes" : "no");
  cv::putText(
    drawn, label, cv::Point(8, 28), cv::FONT_HERSHEY_SIMPLEX, 0.65, cv::Scalar(0, 255, 255), 2, cv::LINE_AA);

  cv_bridge::CvImage viz;
  viz.header = header;
  viz.encoding = sensor_msgs::image_encodings::BGR8;
  viz.image = drawn;

  sensor_msgs::msg::Image msg;
  viz.toImageMsg(msg);

  std::lock_guard<std::mutex> lock(orb_debug_mutex_);
  pending_orb_overlay_ = std::move(msg);
}

bool Tracking::tryInitializeWithEpipolar(
  const Frame & frame, const std::vector<cv::KeyPoint> & keypoints, const cv::Mat & descriptors,
  MapDatabase & map_db)
{
  initialization_frames_.push_back(frame);
  initialization_keypoints_.push_back(keypoints);
  initialization_descriptors_.push_back(descriptors.clone());

  last_init_stage_ = "accumulating_views_" + std::to_string(initialization_frames_.size()) + "/" +
                     std::to_string(init_min_frames_);

  if (static_cast<int>(initialization_frames_.size()) < init_min_frames_) {
    return false;
  }

  // Pair (ref, latest): always init_min_frames_ apart within the buffered sequence.
  // Matching only frame 0 vs latest caused almost no overlaps once the rig moved — good≈few forever.
  const size_t cur_idx = initialization_frames_.size() - 1;
  const size_t ref_idx =
    initialization_frames_.size() > static_cast<size_t>(init_min_frames_)
      ? initialization_frames_.size() - static_cast<size_t>(init_min_frames_)
      : 0;
  last_init_stage_ = "matching_ref_" + std::to_string(ref_idx) + "_to_cur_" + std::to_string(cur_idx);
  std::vector<std::vector<cv::DMatch>> knn_matches;
  matcher_.knnMatch(initialization_descriptors_[ref_idx], initialization_descriptors_[cur_idx], knn_matches, 2);

  std::vector<cv::DMatch> good_matches;
  for (const auto & pair : knn_matches) {
    if (pair.size() < 2) {
      continue;
    }
    if (pair[0].distance < 0.75f * pair[1].distance) {
      good_matches.push_back(pair[0]);
    }
  }
  last_init_stage_ = "descriptor_matches_count_" + std::to_string(good_matches.size());

  if (good_matches.size() < 30) {
    last_init_stage_ =
      "few_descriptor_matches_need_parallax_overlap_fx_matches_image_size_good=" + std::to_string(good_matches.size());
    return false;
  }

  std::vector<cv::Point2f> ref_pts;
  std::vector<cv::Point2f> cur_pts;
  ref_pts.reserve(good_matches.size());
  cur_pts.reserve(good_matches.size());
  for (const auto & m : good_matches) {
    ref_pts.push_back(initialization_keypoints_[ref_idx][m.queryIdx].pt);
    cur_pts.push_back(initialization_keypoints_[cur_idx][m.trainIdx].pt);
  }

  const cv::Mat K = (cv::Mat_<double>(3, 3) << fx_, 0.0, cx_, 0.0, fy_, cy_, 0.0, 0.0, 1.0);
  cv::Mat inlier_mask;
  const cv::Mat essential =
    cv::findEssentialMat(ref_pts, cur_pts, K, cv::RANSAC, 0.999, 1.0, inlier_mask);
  if (essential.empty()) {
    last_init_stage_ = "findEssentialMat_failed_check_intrinsics_baseline_motion";
    return false;
  }

  cv::Mat R;
  cv::Mat t;
  const int inliers = cv::recoverPose(essential, ref_pts, cur_pts, K, R, t, inlier_mask);
  last_init_stage_ = "recoverPose_inliers_" + std::to_string(inliers);
  if (inliers < 25) {
    last_init_stage_ = "recoverPose_too_few_inliers_need_strong_epi_geometry";
    return false;
  }

  cv::Mat P0 = cv::Mat::zeros(3, 4, CV_64F);
  P0.at<double>(0, 0) = 1.0;
  P0.at<double>(1, 1) = 1.0;
  P0.at<double>(2, 2) = 1.0;
  cv::Mat P1 = cv::Mat::zeros(3, 4, CV_64F);
  R.copyTo(P1(cv::Rect(0, 0, 3, 3)));
  t.copyTo(P1(cv::Rect(3, 0, 1, 3)));
  P0 = K * P0;
  P1 = K * P1;

  cv::Mat points_4d;
  cv::triangulatePoints(P0, P1, ref_pts, cur_pts, points_4d);

  // recoverPose uses ||t||=1; triangulated Z spans a wide numeric range. Tight [0.05,200] often
  // discards almost everything — tune with diagnostics in last_init_stage_ when init fails.
  constexpr double min_depth = 1e-4;
  constexpr double max_depth = 1e5;
  constexpr size_t kMinInitialMapPoints = 15;

  std::vector<MapPoint> initial_map_points;
  initial_map_points.reserve(static_cast<size_t>(points_4d.cols));
  size_t point_id = 0;
  size_t skipped_epi = 0;
  size_t skipped_w = 0;
  size_t skipped_behind = 0;
  size_t skipped_depth = 0;
  double z_min = std::numeric_limits<double>::infinity();
  double z_max = -std::numeric_limits<double>::infinity();

  for (int i = 0; i < points_4d.cols; ++i) {
    if (!poseInlierAt(inlier_mask, i)) {
      ++skipped_epi;
      continue;
    }
    const double w = points_4d.at<double>(3, i);
    if (std::abs(w) < 1e-6) {
      ++skipped_w;
      continue;
    }
    const double x = points_4d.at<double>(0, i) / w;
    const double y = points_4d.at<double>(1, i) / w;
    const double z = points_4d.at<double>(2, i) / w;
    z_min = std::min(z_min, z);
    z_max = std::max(z_max, z);
    if (z <= 0.0) {
      ++skipped_behind;
      continue;
    }
    if (!(z >= min_depth && z <= max_depth)) {
      ++skipped_depth;
      continue;
    }

    MapPoint point;
    point.id = point_id++;
    point.position = Eigen::Vector3d(x, y, z);
    point.observation_count = 2;
    const auto & desc = initialization_descriptors_[ref_idx].row(good_matches[static_cast<size_t>(i)].queryIdx);
    std::memcpy(point.descriptor.data(), desc.data, point.descriptor.size());
    initial_map_points.push_back(point);
  }

  if (initial_map_points.size() < kMinInitialMapPoints) {
    last_init_stage_ =
      "tri_after_filter pts=" + std::to_string(initial_map_points.size()) + " need>=" +
      std::to_string(kMinInitialMapPoints) + " | skip_epi=" + std::to_string(skipped_epi) +
      " skip_w=" + std::to_string(skipped_w) + " skip_z<=0=" + std::to_string(skipped_behind) +
      " skip_depth_range=" + std::to_string(skipped_depth) + " z_span=[" +
      (std::isfinite(z_min) ? std::to_string(z_min) : std::string("nan")) + "," +
      (std::isfinite(z_max) ? std::to_string(z_max) : std::string("nan")) + "]";
    return false;
  }
  map_db.addMapPoints(initial_map_points);

  const auto & anchor = initialization_frames_[ref_idx];
  Keyframe first_keyframe;
  first_keyframe.id = keyframe_id_++;
  first_keyframe.stamp_sec = anchor.stamp_sec;
  first_keyframe.pose = anchor.pose;
  map_db.addKeyframe(first_keyframe);
  last_keyframe_pose_ = first_keyframe.pose;
  initialized_ = true;
  initialization_frames_.clear();
  initialization_keypoints_.clear();
  initialization_descriptors_.clear();
  last_init_stage_ = "initialized";
  return true;
}

bool Tracking::trackByProjection(
  const std::vector<cv::KeyPoint> & keypoints, const cv::Mat & descriptors, const MapDatabase & map_db,
  std::vector<Eigen::Vector3d> & points_3d, std::vector<cv::Point2f> & points_2d)
{
  const auto map_points = map_db.allMapPoints();
  if (map_points.empty() || descriptors.empty()) {
    return false;
  }

  cv::Mat map_descriptors(static_cast<int>(map_points.size()), 32, CV_8U);
  for (size_t i = 0; i < map_points.size(); ++i) {
    std::memcpy(map_descriptors.ptr(static_cast<int>(i)), map_points[i].descriptor.data(), 32);
  }

  std::vector<std::vector<cv::DMatch>> knn_matches;
  matcher_.knnMatch(map_descriptors, descriptors, knn_matches, 2);

  for (const auto & pair : knn_matches) {
    if (pair.size() < 2) {
      continue;
    }
    if (pair[0].distance > 0.8f * pair[1].distance) {
      continue;
    }
    const auto & map_point = map_points[static_cast<size_t>(pair[0].queryIdx)];
    const auto & kp = keypoints[static_cast<size_t>(pair[0].trainIdx)];
    points_3d.push_back(map_point.position);
    points_2d.push_back(kp.pt);
  }
  return points_3d.size() >= 20;
}

cv::Point2d Tracking::projectPoint(const Eigen::Vector3d & point_world, const Eigen::Isometry3d & pose) const
{
  const Eigen::Vector3d point_cam = pose * point_world;
  if (point_cam.z() < 1e-6) {
    return cv::Point2d(std::numeric_limits<double>::quiet_NaN(), std::numeric_limits<double>::quiet_NaN());
  }
  const double u = fx_ * point_cam.x() / point_cam.z() + cx_;
  const double v = fy_ * point_cam.y() / point_cam.z() + cy_;
  return cv::Point2d(u, v);
}

bool Tracking::optimizePoseHuber(
  const std::vector<Eigen::Vector3d> & points_3d, const std::vector<cv::Point2f> & points_2d,
  Eigen::Isometry3d & pose) const
{
  constexpr int kIterations = 8;
  constexpr double kDelta = 3.0;
  constexpr double kLambda = 1e-5;

  for (int iter = 0; iter < kIterations; ++iter) {
    Eigen::Matrix<double, 6, 6> H = Eigen::Matrix<double, 6, 6>::Zero();
    Eigen::Matrix<double, 6, 1> b = Eigen::Matrix<double, 6, 1>::Zero();

    for (size_t i = 0; i < points_3d.size(); ++i) {
      const Eigen::Vector3d & point = points_3d[i];
      const cv::Point2f & observation = points_2d[i];
      const cv::Point2d prediction = projectPoint(point, pose);
      if (!std::isfinite(prediction.x) || !std::isfinite(prediction.y)) {
        continue;
      }

      Eigen::Vector2d residual(observation.x - prediction.x, observation.y - prediction.y);
      const double residual_norm = residual.norm();
      const double weight = residual_norm <= kDelta ? 1.0 : (kDelta / residual_norm);

      const Eigen::Vector3d pc = pose * point;
      const double X = pc.x();
      const double Y = pc.y();
      const double Z = pc.z();
      if (Z < 1e-8) {
        continue;
      }
      const double inv_Z = 1.0 / Z;
      const double inv_Z2 = inv_Z * inv_Z;

      Eigen::Matrix<double, 2, 6> jacobian_proj = Eigen::Matrix<double, 2, 6>::Zero();
      jacobian_proj(0, 0) = fx_ * X * Y * inv_Z2;
      jacobian_proj(0, 1) = -fx_ * (1.0 + X * X * inv_Z2);
      jacobian_proj(0, 2) = fx_ * Y * inv_Z;
      jacobian_proj(0, 3) = fx_ * inv_Z;
      jacobian_proj(0, 4) = 0.0;
      jacobian_proj(0, 5) = -fx_ * X * inv_Z2;

      jacobian_proj(1, 0) = fy_ * (1.0 + Y * Y * inv_Z2);
      jacobian_proj(1, 1) = -fy_ * X * Y * inv_Z2;
      jacobian_proj(1, 2) = -fy_ * X * inv_Z;
      jacobian_proj(1, 3) = 0.0;
      jacobian_proj(1, 4) = fy_ * inv_Z;
      jacobian_proj(1, 5) = -fy_ * Y * inv_Z2;

      const Eigen::Matrix<double, 2, 6> jacobian = -jacobian_proj;

      H += weight * jacobian.transpose() * jacobian;
      b += weight * jacobian.transpose() * residual;
    }

    H += kLambda * Eigen::Matrix<double, 6, 6>::Identity();
    const Eigen::Matrix<double, 6, 1> dx = H.ldlt().solve(b);
    if (!dx.allFinite()) {
      return false;
    }

    pose = se3Exp(dx) * pose;

    if (dx.norm() < 1e-6) {
      break;
    }
  }
  return true;
}

Eigen::Isometry3d Tracking::runMotionOnlyBA(
  const Eigen::Isometry3d & predicted_pose, const std::vector<Eigen::Vector3d> & points_3d,
  const std::vector<cv::Point2f> & points_2d) const
{
  Eigen::Isometry3d optimized_pose = predicted_pose;
  if (!optimizePoseHuber(points_3d, points_2d, optimized_pose)) {
    return predicted_pose;
  }
  return optimized_pose;
}

bool Tracking::shouldCreateKeyframe(const Frame & frame) const
{
  return (frame.pose.translation() - last_keyframe_pose_.translation()).norm() >= keyframe_distance_m_;
}

Frame Tracking::processImageFrame(
  const sensor_msgs::msg::Image & msg, const Eigen::Isometry3d & pose_prior, MapDatabase & map_db,
  bool emit_orb_debug_overlay)
{
  Frame frame;
  frame.id = frame_id_++;
  frame.stamp_sec = rclcpp::Time(msg.header.stamp).seconds();
  std::vector<cv::KeyPoint> keypoints;
  cv::Mat descriptors;
  cv::Mat gray8;
  if (!extractOrbFeatures(msg, keypoints, descriptors, gray8)) {
    last_init_stage_ =
      std::string("ORB_extraction_failed_encoding=") + msg.encoding +
      " | try rgb8/bgr8/mono8 or check topic";
    frame.pose = pose_prior;
    return frame;
  }
  frame.feature_count = static_cast<int>(keypoints.size());

  const gtsam::Pose3 imu_pred = consumePosePrediction();
  Eigen::Isometry3d predicted_pose = pose_prior;
  predicted_pose.matrix() = imu_pred.matrix();

  {
    std::lock_guard<std::mutex> intrinsics_lock(intrinsics_mutex_);
    if (!initialized_) {
      frame.pose = predicted_pose;
      (void)tryInitializeWithEpipolar(frame, keypoints, descriptors, map_db);
    } else {
      std::vector<Eigen::Vector3d> points_3d;
      std::vector<cv::Point2f> points_2d;
      if (!trackByProjection(keypoints, descriptors, map_db, points_3d, points_2d)) {
        frame.pose = pose_prior;
      } else {
        frame.pose = runMotionOnlyBA(predicted_pose, points_3d, points_2d);

        if (shouldCreateKeyframe(frame)) {
          Keyframe keyframe;
          keyframe.id = keyframe_id_++;
          keyframe.stamp_sec = frame.stamp_sec;
          keyframe.pose = frame.pose;
          map_db.addKeyframe(keyframe);
          last_keyframe_pose_ = frame.pose;
        }
      }
    }
  }

  if (emit_orb_debug_overlay) {
    enqueueOrbDebugImage(msg.header, gray8, keypoints);
  }

  return frame;
}
