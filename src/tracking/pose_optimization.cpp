#include "visual_slam/tracking/pose_optimization.hpp"

#include <cmath>
#include <cstring>
#include <limits>
#include <string>
#include <unordered_map>

#include <opencv2/calib3d.hpp>

#include <rclcpp/rclcpp.hpp>

#include "visual_slam/map/global_map.hpp"

namespace visual_slam::tracking
{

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

cv::Mat cameraMatrixK(double fx, double fy, double cx, double cy)
{
  return (cv::Mat_<double>(3, 3) << fx, 0.0, cx, 0.0, fy, cy, 0.0, 0.0, 1.0);
}

Eigen::Isometry3d rvecTvecToIsometry(const cv::Mat & rvec, const cv::Mat & tvec)
{
  cv::Mat R_cv;
  cv::Rodrigues(rvec, R_cv);
  Eigen::Matrix3d R;
  for (int r = 0; r < 3; ++r) {
    for (int c = 0; c < 3; ++c) {
      R(r, c) = R_cv.at<double>(r, c);
    }
  }
  Eigen::Isometry3d T = Eigen::Isometry3d::Identity();
  T.linear() = R;
  T.translation() << tvec.at<double>(0, 0), tvec.at<double>(1, 0), tvec.at<double>(2, 0);
  return T;
}
}  // namespace

PoseOptimization::PoseOptimization(
  int min_feature_count, double fx, double fy, double cx, double cy, double gravity,
  bool use_imu_preintegration, bool stereo_vo_enable, double stereo_vo_max_vertical_px,
  int stereo_vo_min_correspondences)
: min_feature_count_(min_feature_count),
  fx_(fx),
  fy_(fy),
  cx_(cx),
  cy_(cy),
  use_imu_(use_imu_preintegration),
  stereo_vo_enabled_(stereo_vo_enable),
  stereo_vo_max_vertical_px_(stereo_vo_max_vertical_px),
  stereo_vo_min_correspondences_(stereo_vo_min_correspondences)
{
  (void)min_feature_count_;  // reserved for future ORB tuning hooks
  auto imu_params = gtsam::PreintegrationParams::MakeSharedU(static_cast<double>(gravity));
  imu_params->accelerometerCovariance = gtsam::Matrix33::Identity(3, 3) * std::pow(0.1, 2);
  imu_params->gyroscopeCovariance = gtsam::Matrix33::Identity(3, 3) * std::pow(0.01, 2);
  imu_params->integrationCovariance = gtsam::Matrix33::Identity(3, 3) * std::pow(1e-4, 2);
  preintegrated_imu_ = std::make_shared<gtsam::PreintegratedImuMeasurements>(imu_params, current_bias_);
}

void PoseOptimization::setCameraIntrinsics(double fx, double fy, double cx, double cy)
{
  std::lock_guard<std::mutex> lock(intrinsics_mutex_);
  fx_ = fx;
  fy_ = fy;
  cx_ = cx;
  cy_ = cy;
}

void PoseOptimization::setStereoVisualOdometryParams(
  bool enable, double max_vertical_disparity_px, int min_correspondences)
{
  stereo_vo_enabled_ = enable;
  stereo_vo_max_vertical_px_ = max_vertical_disparity_px;
  stereo_vo_min_correspondences_ = std::max(6, min_correspondences);
}

void PoseOptimization::integrateImu(const sensor_msgs::msg::Imu & msg)
{
  if (!use_imu_) {
    return;
  }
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

gtsam::Pose3 PoseOptimization::consumePosePrediction()
{
  std::lock_guard<std::mutex> lock(imu_mutex_);
  gtsam::NavState initial_state(gtsam::Pose3(), gtsam::Vector3::Zero());
  const gtsam::NavState predicted = preintegrated_imu_->predict(initial_state, current_bias_);
  preintegrated_imu_->resetIntegrationAndSetBias(current_bias_);
  return predicted.pose();
}

bool PoseOptimization::trackByProjection(
  const std::vector<cv::KeyPoint> & keypoints, const cv::Mat & descriptors,
  const visual_slam::map::GlobalMap & map_db, std::vector<Eigen::Vector3d> & points_3d,
  std::vector<cv::Point2f> & points_2d) const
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

cv::Point2d PoseOptimization::projectPoint(const Eigen::Vector3d & point_world, const Eigen::Isometry3d & pose) const
{
  const Eigen::Vector3d point_cam = pose * point_world;
  if (point_cam.z() < 1e-6) {
    return cv::Point2d(std::numeric_limits<double>::quiet_NaN(), std::numeric_limits<double>::quiet_NaN());
  }
  std::lock_guard<std::mutex> lock(intrinsics_mutex_);
  const double u = fx_ * point_cam.x() / point_cam.z() + cx_;
  const double v = fy_ * point_cam.y() / point_cam.z() + cy_;
  return cv::Point2d(u, v);
}

bool PoseOptimization::optimizePoseHuber(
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

      double fx = 0.0;
      double fy = 0.0;
      {
        std::lock_guard<std::mutex> lock(intrinsics_mutex_);
        fx = fx_;
        fy = fy_;
      }

      Eigen::Matrix<double, 2, 6> jacobian_proj = Eigen::Matrix<double, 2, 6>::Zero();
      jacobian_proj(0, 0) = fx * X * Y * inv_Z2;
      jacobian_proj(0, 1) = -fx * (1.0 + X * X * inv_Z2);
      jacobian_proj(0, 2) = fx * Y * inv_Z;
      jacobian_proj(0, 3) = fx * inv_Z;
      jacobian_proj(0, 4) = 0.0;
      jacobian_proj(0, 5) = -fx * X * inv_Z2;

      jacobian_proj(1, 0) = fy * (1.0 + Y * Y * inv_Z2);
      jacobian_proj(1, 1) = -fy * X * Y * inv_Z2;
      jacobian_proj(1, 2) = -fy * X * inv_Z;
      jacobian_proj(1, 3) = 0.0;
      jacobian_proj(1, 4) = fy * inv_Z;
      jacobian_proj(1, 5) = -fy * Y * inv_Z2;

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

std::pair<Eigen::Isometry3d, bool> PoseOptimization::runMotionOnlyBA(
  const Eigen::Isometry3d & predicted_pose, const std::vector<Eigen::Vector3d> & points_3d,
  const std::vector<cv::Point2f> & points_2d) const
{
  Eigen::Isometry3d optimized_pose = predicted_pose;
  const bool ok = optimizePoseHuber(points_3d, points_2d, optimized_pose);
  return {ok ? optimized_pose : predicted_pose, ok};
}

bool PoseOptimization::trySolvePnPRansac(
  const std::vector<Eigen::Vector3d> & points_3d, const std::vector<cv::Point2f> & points_2d,
  Eigen::Isometry3d & pose_world_to_cam) const
{
  if (points_3d.size() < 6) {
    return false;
  }
  std::vector<cv::Point3f> object_points;
  object_points.reserve(points_3d.size());
  for (const auto & p : points_3d) {
    object_points.emplace_back(static_cast<float>(p.x()), static_cast<float>(p.y()), static_cast<float>(p.z()));
  }

  double fx = 0.0;
  double fy = 0.0;
  double cx = 0.0;
  double cy = 0.0;
  {
    std::lock_guard<std::mutex> lock(intrinsics_mutex_);
    fx = fx_;
    fy = fy_;
    cx = cx_;
    cy = cy_;
  }

  const cv::Mat K = cameraMatrixK(fx, fy, cx, cy);
  cv::Mat dist = cv::Mat::zeros(4, 1, CV_64F);
  cv::Mat rvec;
  cv::Mat tvec;
  std::vector<int> inliers;
  const bool ok = cv::solvePnPRansac(
    object_points, points_2d, K, dist, rvec, tvec, false, 100, 2.0, 0.99, inliers, cv::SOLVEPNP_ITERATIVE);
  if (!ok || inliers.size() < 8) {
    return false;
  }
  pose_world_to_cam = rvecTvecToIsometry(rvec, tvec);
  return true;
}

void PoseOptimization::runPoseRefinementOnFrame(
  visual_slam::map::Frame & frame, const Eigen::Isometry3d & pose_prior,
  const std::vector<Eigen::Vector3d> & points_3d, const std::vector<cv::Point2f> & points_2d)
{
  if (points_3d.size() < 6 || points_2d.size() != points_3d.size()) {
    last_track_stage_ = "insufficient_2d3d_correspondences";
    last_correspondence_count_ = static_cast<int>(points_3d.size());
    frame.pose = pose_prior;
    return;
  }
  last_correspondence_count_ = static_cast<int>(points_3d.size());

  Eigen::Isometry3d predicted_pose = pose_prior;
  if (use_imu_) {
    predicted_pose.matrix() = consumePosePrediction().matrix();
  }

  const auto motion1 = runMotionOnlyBA(predicted_pose, points_3d, points_2d);
  if (motion1.second) {
    frame.pose = motion1.first;
    last_track_stage_ = "motion_ba_ok";
    return;
  }

  Eigen::Isometry3d pnp_pose = predicted_pose;
  if (!trySolvePnPRansac(points_3d, points_2d, pnp_pose)) {
    last_track_stage_ = "motion_ba_failed_pnp_failed_using_pose_prior";
    frame.pose = pose_prior;
    return;
  }

  const auto motion2 = runMotionOnlyBA(pnp_pose, points_3d, points_2d);
  frame.pose = motion2.second ? motion2.first : pnp_pose;
  last_track_stage_ = motion2.second ? "motion_ba_after_pnp_fallback" : "pnp_only_motion_ba_failed";
}

bool PoseOptimization::tryStereoVoCorrespondences(
  const cv::Mat & P_left_34, const cv::Mat & P_right_34, const Eigen::Isometry3d & pose_world_to_cam_prev,
  const std::vector<cv::KeyPoint> & kpl_prev, const std::vector<cv::KeyPoint> & kpr_prev,
  const cv::Mat & desc_l_prev, const cv::Mat & desc_r_prev, const std::vector<cv::KeyPoint> & kpl_curr,
  const cv::Mat & desc_l_curr, std::vector<Eigen::Vector3d> & points_3d_world,
  std::vector<cv::Point2f> & points_2d_curr) const
{
  points_3d_world.clear();
  points_2d_curr.clear();

  if (P_left_34.empty() || P_right_34.empty() || desc_l_prev.empty() || desc_r_prev.empty() ||
      desc_l_curr.empty()) {
    return false;
  }

  std::vector<std::vector<cv::DMatch>> knn_lr;
  matcher_.knnMatch(desc_l_prev, desc_r_prev, knn_lr, 2);
  std::vector<cv::Point2f> pts_l_stereo;
  std::vector<cv::Point2f> pts_r_stereo;
  std::vector<int> left_idx_stereo;
  pts_l_stereo.reserve(knn_lr.size());
  pts_r_stereo.reserve(knn_lr.size());
  left_idx_stereo.reserve(knn_lr.size());

  for (size_t i = 0; i < knn_lr.size(); ++i) {
    const auto & pair = knn_lr[i];
    if (pair.size() < 2) {
      continue;
    }
    if (pair[0].distance >= 0.75f * pair[1].distance) {
      continue;
    }
    const int qi = pair[0].queryIdx;
    const int ti = pair[0].trainIdx;
    const auto & pl = kpl_prev[static_cast<size_t>(qi)].pt;
    const auto & pr = kpr_prev[static_cast<size_t>(ti)].pt;
    if (std::abs(pl.y - pr.y) > stereo_vo_max_vertical_px_) {
      continue;
    }
    pts_l_stereo.push_back(pl);
    pts_r_stereo.push_back(pr);
    left_idx_stereo.push_back(qi);
  }

  if (pts_l_stereo.size() < 8) {
    return false;
  }

  cv::Mat points_4d;
  cv::triangulatePoints(P_left_34, P_right_34, pts_l_stereo, pts_r_stereo, points_4d);

  std::unordered_map<int, Eigen::Vector3d> left_idx_to_cam;
  for (int col = 0; col < points_4d.cols; ++col) {
    const double w = points_4d.at<double>(3, col);
    if (std::abs(w) < 1e-9) {
      continue;
    }
    const double x = points_4d.at<double>(0, col) / w;
    const double y = points_4d.at<double>(1, col) / w;
    const double z = points_4d.at<double>(2, col) / w;
    if (z <= 0.0) {
      continue;
    }
    const int li = left_idx_stereo[static_cast<size_t>(col)];
    const Eigen::Vector3d p_cam(x, y, z);
    if (left_idx_to_cam.find(li) == left_idx_to_cam.end()) {
      left_idx_to_cam.emplace(li, p_cam);
    }
  }

  if (left_idx_to_cam.size() < 8) {
    return false;
  }

  std::vector<std::vector<cv::DMatch>> knn_tt;
  matcher_.knnMatch(desc_l_prev, desc_l_curr, knn_tt, 2);
  const Eigen::Isometry3d T_w_from_cam_prev = pose_world_to_cam_prev.inverse();

  for (size_t i = 0; i < knn_tt.size(); ++i) {
    const auto & pair = knn_tt[i];
    if (pair.size() < 2) {
      continue;
    }
    if (pair[0].distance > 0.8f * pair[1].distance) {
      continue;
    }
    const int prev_li = pair[0].queryIdx;
    const int curr_li = pair[0].trainIdx;
    const auto it = left_idx_to_cam.find(prev_li);
    if (it == left_idx_to_cam.end()) {
      continue;
    }
    const Eigen::Vector3d p_world = T_w_from_cam_prev * it->second;
    points_3d_world.push_back(p_world);
    points_2d_curr.push_back(kpl_curr[static_cast<size_t>(curr_li)].pt);
  }

  return points_3d_world.size() >= static_cast<size_t>(stereo_vo_min_correspondences_);
}

void PoseOptimization::storeStereoVoPrevious(
  const std::vector<cv::KeyPoint> & kpl, const std::vector<cv::KeyPoint> & kpr, const cv::Mat & dl,
  const cv::Mat & dr)
{
  vo_kpl_prev_ = kpl;
  vo_kpr_prev_ = kpr;
  vo_dl_prev_ = dl.clone();
  vo_dr_prev_ = dr.clone();
  stereo_vo_prev_ready_ = true;
}

visual_slam::map::Frame PoseOptimization::processLeftFrame(
  const sensor_msgs::msg::Image & left_msg, const std::vector<cv::KeyPoint> & keypoints_left,
  const cv::Mat & descriptors_left, const Eigen::Isometry3d & pose_prior, visual_slam::map::GlobalMap & map_db)
{
  visual_slam::map::Frame frame;
  frame.id = frame_id_++;
  frame.stamp_sec = rclcpp::Time(left_msg.header.stamp).seconds();
  frame.feature_count = static_cast<int>(keypoints_left.size());

  if (descriptors_left.empty()) {
    last_track_stage_ = "empty_left_descriptors";
    last_correspondence_count_ = 0;
    frame.pose = pose_prior;
    return frame;
  }

  std::vector<Eigen::Vector3d> points_3d;
  std::vector<cv::Point2f> points_2d;
  if (!trackByProjection(keypoints_left, descriptors_left, map_db, points_3d, points_2d)) {
    last_track_stage_ = "track_by_projection_failed_need_more_map_matches";
    last_correspondence_count_ = static_cast<int>(points_3d.size());
    frame.pose = pose_prior;
    return frame;
  }

  runPoseRefinementOnFrame(frame, pose_prior, points_3d, points_2d);
  return frame;
}

visual_slam::map::Frame PoseOptimization::processStereoTrackingFrame(
  const sensor_msgs::msg::Image & left_msg, const std::vector<cv::KeyPoint> & keypoints_left,
  const cv::Mat & descriptors_left, const std::vector<cv::KeyPoint> & keypoints_right,
  const cv::Mat & descriptors_right, const cv::Mat & P_left_34, const cv::Mat & P_right_34,
  const Eigen::Isometry3d & pose_prior, visual_slam::map::GlobalMap & map_db)
{
  visual_slam::map::Frame frame;
  frame.id = frame_id_++;
  frame.stamp_sec = rclcpp::Time(left_msg.header.stamp).seconds();
  frame.feature_count = static_cast<int>(keypoints_left.size());

  if (descriptors_left.empty() || descriptors_right.empty()) {
    last_track_stage_ = "empty_stereo_descriptors";
    last_correspondence_count_ = 0;
    frame.pose = pose_prior;
    return frame;
  }

  std::vector<Eigen::Vector3d> points_3d;
  std::vector<cv::Point2f> points_2d;
  bool used_stereo_vo = false;

  if (stereo_vo_enabled_ && stereo_vo_prev_ready_) {
    used_stereo_vo = tryStereoVoCorrespondences(
      P_left_34, P_right_34, pose_prior, vo_kpl_prev_, vo_kpr_prev_, vo_dl_prev_, vo_dr_prev_, keypoints_left,
      descriptors_left, points_3d, points_2d);
    if (used_stereo_vo) {
      last_track_stage_ = "stereo_vo_track_" + std::to_string(points_3d.size());
    }
  }

  if (!used_stereo_vo) {
    points_3d.clear();
    points_2d.clear();
    if (!trackByProjection(keypoints_left, descriptors_left, map_db, points_3d, points_2d)) {
      last_track_stage_ =
        stereo_vo_enabled_ ? "stereo_vo_unavailable_and_map_track_failed" : "track_by_projection_failed_need_more_map_matches";
      last_correspondence_count_ = static_cast<int>(points_3d.size());
      frame.pose = pose_prior;
      storeStereoVoPrevious(keypoints_left, keypoints_right, descriptors_left, descriptors_right);
      return frame;
    }
    if (!stereo_vo_prev_ready_) {
      last_track_stage_ = "map_track_first_frame_no_stereo_vo_history";
    } else {
      last_track_stage_ = "map_track_fallback";
    }
  }

  runPoseRefinementOnFrame(frame, pose_prior, points_3d, points_2d);
  storeStereoVoPrevious(keypoints_left, keypoints_right, descriptors_left, descriptors_right);
  return frame;
}

}  // namespace visual_slam::tracking
