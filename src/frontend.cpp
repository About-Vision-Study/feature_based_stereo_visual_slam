#include "visual_slam/frontend.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>

#include <cv_bridge/cv_bridge.h>
#include <opencv2/calib3d.hpp>
#include <opencv2/imgproc.hpp>
#include <rclcpp/rclcpp.hpp>

#include "visual_slam/backend.hpp"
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
}  // namespace

Frontend::Frontend(
  int init_min_frames, int min_feature_count, double keyframe_distance_m, double fx, double fy, double cx,
  double cy)
: init_min_frames_(init_min_frames),
  min_feature_count_(min_feature_count),
  keyframe_distance_m_(keyframe_distance_m),
  fx_(fx),
  fy_(fy),
  cx_(cx),
  cy_(cy)
{
  orb_ = cv::ORB::create(std::max(1000, min_feature_count_ * 3));
}

bool Frontend::extractOrbFeatures(
  const sensor_msgs::msg::Image & msg, std::vector<cv::KeyPoint> & keypoints, cv::Mat & descriptors)
{
  cv_bridge::CvImageConstPtr cv_ptr;
  try {
    cv_ptr = cv_bridge::toCvCopy(msg, "mono8");
  } catch (const cv_bridge::Exception &) {
    return false;
  }
  orb_->detectAndCompute(cv_ptr->image, cv::noArray(), keypoints, descriptors);
  return !keypoints.empty() && !descriptors.empty();
}

bool Frontend::tryInitializeWithEpipolar(
  const Frame & frame, const std::vector<cv::KeyPoint> & keypoints, const cv::Mat & descriptors,
  MapDatabase & map_db)
{
  initialization_frames_.push_back(frame);
  initialization_keypoints_.push_back(keypoints);
  initialization_descriptors_.push_back(descriptors.clone());

  if (static_cast<int>(initialization_frames_.size()) < init_min_frames_) {
    return false;
  }

  const size_t ref_idx = 0;
  const size_t cur_idx = initialization_frames_.size() - 1;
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
  if (good_matches.size() < 30) {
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
    return false;
  }

  cv::Mat R;
  cv::Mat t;
  const int inliers = cv::recoverPose(essential, ref_pts, cur_pts, K, R, t, inlier_mask);
  if (inliers < 25) {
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

  std::vector<MapPoint> initial_map_points;
  initial_map_points.reserve(static_cast<size_t>(points_4d.cols));
  size_t point_id = 0;
  for (int i = 0; i < points_4d.cols; ++i) {
    if (!inlier_mask.at<uint8_t>(i)) {
      continue;
    }
    const double w = points_4d.at<double>(3, i);
    if (std::abs(w) < 1e-6) {
      continue;
    }
    const double x = points_4d.at<double>(0, i) / w;
    const double y = points_4d.at<double>(1, i) / w;
    const double z = points_4d.at<double>(2, i) / w;
    if (z < 0.2 || z > 60.0) {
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
  if (initial_map_points.size() < 20) {
    return false;
  }
  map_db.addMapPoints(initial_map_points);

  Keyframe first_keyframe;
  first_keyframe.id = keyframe_id_++;
  first_keyframe.stamp_sec = initialization_frames_.front().stamp_sec;
  first_keyframe.pose = initialization_frames_.front().pose;
  map_db.addKeyframe(first_keyframe);
  last_keyframe_pose_ = first_keyframe.pose;
  initialized_ = true;
  initialization_frames_.clear();
  initialization_keypoints_.clear();
  initialization_descriptors_.clear();
  return true;
}

bool Frontend::trackByProjection(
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

cv::Point2d Frontend::projectPoint(const Eigen::Vector3d & point_world, const Eigen::Isometry3d & pose) const
{
  const Eigen::Vector3d point_cam = pose * point_world;
  if (point_cam.z() < 1e-6) {
    return cv::Point2d(std::numeric_limits<double>::quiet_NaN(), std::numeric_limits<double>::quiet_NaN());
  }
  const double u = fx_ * point_cam.x() / point_cam.z() + cx_;
  const double v = fy_ * point_cam.y() / point_cam.z() + cy_;
  return cv::Point2d(u, v);
}

bool Frontend::optimizePoseHuber(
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

Eigen::Isometry3d Frontend::runMotionOnlyBA(
  const Eigen::Isometry3d & predicted_pose, const std::vector<Eigen::Vector3d> & points_3d,
  const std::vector<cv::Point2f> & points_2d) const
{
  Eigen::Isometry3d optimized_pose = predicted_pose;
  if (!optimizePoseHuber(points_3d, points_2d, optimized_pose)) {
    return predicted_pose;
  }
  return optimized_pose;
}

bool Frontend::shouldCreateKeyframe(const Frame & frame) const
{
  return (frame.pose.translation() - last_keyframe_pose_.translation()).norm() >= keyframe_distance_m_;
}

Frame Frontend::processImageFrame(
  const sensor_msgs::msg::Image & msg, const Eigen::Isometry3d & pose_prior, Backend & backend,
  MapDatabase & map_db)
{
  Frame frame;
  frame.id = frame_id_++;
  frame.stamp_sec = rclcpp::Time(msg.header.stamp).seconds();
  std::vector<cv::KeyPoint> keypoints;
  cv::Mat descriptors;
  if (!extractOrbFeatures(msg, keypoints, descriptors)) {
    frame.pose = pose_prior;
    return frame;
  }
  frame.feature_count = static_cast<int>(keypoints.size());

  const gtsam::Pose3 imu_pred = backend.consumePosePrediction();
  Eigen::Isometry3d predicted_pose = pose_prior;
  predicted_pose.matrix() = imu_pred.matrix();

  if (!initialized_) {
    frame.pose = predicted_pose;
    (void)tryInitializeWithEpipolar(frame, keypoints, descriptors, map_db);
    return frame;
  }

  std::vector<Eigen::Vector3d> points_3d;
  std::vector<cv::Point2f> points_2d;
  if (!trackByProjection(keypoints, descriptors, map_db, points_3d, points_2d)) {
    frame.pose = pose_prior;
    return frame;
  }

  frame.pose = runMotionOnlyBA(predicted_pose, points_3d, points_2d);

  if (shouldCreateKeyframe(frame)) {
    Keyframe keyframe;
    keyframe.id = keyframe_id_++;
    keyframe.stamp_sec = frame.stamp_sec;
    keyframe.pose = frame.pose;
    map_db.addKeyframe(keyframe);
    last_keyframe_pose_ = frame.pose;
  }

  return frame;
}
