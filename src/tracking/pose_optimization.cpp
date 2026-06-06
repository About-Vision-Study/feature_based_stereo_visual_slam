#include "visual_slam/tracking/pose_optimization.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>

#include <opencv2/calib3d.hpp>
#include <rclcpp/time.hpp>

#include "visual_slam/map/global_map.hpp"
#include "visual_slam/map/submap.hpp"

namespace visual_slam::tracking
{

namespace
{
constexpr double kProjectionGatePx = 80.0;
constexpr double kMaxDescriptorDistance = 80.0;

Eigen::Matrix3d opticalToMapRotation()
{
  Eigen::Matrix3d rotation;
  rotation << 0.0, 0.0, 1.0,
    -1.0, 0.0, 0.0,
    0.0, -1.0, 0.0;
  return rotation;
}

Eigen::Vector3d mapToOptical(const Eigen::Vector3d & point_map_frame)
{
  return opticalToMapRotation().transpose() * point_map_frame;
}

Eigen::Isometry3d opticalPoseToMapPose(const cv::Mat & rvec, const cv::Mat & tvec)
{
  cv::Mat rotation_cv;
  cv::Rodrigues(rvec, rotation_cv);

  Eigen::Matrix3d rotation_optical;
  Eigen::Vector3d translation_optical;
  for (int r = 0; r < 3; ++r) {
    translation_optical(r) = tvec.at<double>(r, 0);
    for (int c = 0; c < 3; ++c) {
      rotation_optical(r, c) = rotation_cv.at<double>(r, c);
    }
  }

  Eigen::Isometry3d pose = Eigen::Isometry3d::Identity();
  const Eigen::Matrix3d optical_to_map = opticalToMapRotation();
  pose.linear() = optical_to_map * rotation_optical;
  pose.translation() = optical_to_map * translation_optical;
  return pose;
}

void mapPoseToOpticalPose(const Eigen::Isometry3d & pose_world_to_cam, cv::Mat & rvec, cv::Mat & tvec)
{
  const Eigen::Matrix3d map_to_optical = opticalToMapRotation().transpose();
  const Eigen::Matrix3d rotation_optical = map_to_optical * pose_world_to_cam.linear();
  const Eigen::Vector3d translation_optical = mapToOptical(pose_world_to_cam.translation());

  cv::Mat rotation_cv(3, 3, CV_64F);
  tvec.create(3, 1, CV_64F);
  for (int r = 0; r < 3; ++r) {
    tvec.at<double>(r, 0) = translation_optical(r);
    for (int c = 0; c < 3; ++c) {
      rotation_cv.at<double>(r, c) = rotation_optical(r, c);
    }
  }
  cv::Rodrigues(rotation_cv, rvec);
}

cv::Mat descriptorMatFromMapPoints(const std::vector<visual_slam::map::MapPoint> & map_points)
{
  cv::Mat descriptors(static_cast<int>(map_points.size()), 32, CV_8U);
  for (int row = 0; row < descriptors.rows; ++row) {
    std::memcpy(
      descriptors.ptr<uint8_t>(row), map_points[static_cast<size_t>(row)].descriptor.data(),
      map_points[static_cast<size_t>(row)].descriptor.size());
  }
  return descriptors;
}

void filterFeaturesByRoi(
  const std::vector<cv::KeyPoint> & keypoints, const cv::Mat & descriptors, const cv::Rect & roi,
  std::vector<cv::KeyPoint> & filtered_keypoints, cv::Mat & filtered_descriptors)
{
  filtered_keypoints.clear();
  filtered_descriptors.release();
  if (keypoints.empty() || descriptors.empty()) {
    return;
  }

  const bool use_roi = roi.width > 0 && roi.height > 0;
  std::vector<int> accepted_rows;
  accepted_rows.reserve(keypoints.size());
  for (size_t i = 0; i < keypoints.size(); ++i) {
    const cv::Point rounded_point(
      static_cast<int>(std::lround(keypoints[i].pt.x)), static_cast<int>(std::lround(keypoints[i].pt.y)));
    if (!use_roi || roi.contains(rounded_point)) {
      filtered_keypoints.push_back(keypoints[i]);
      accepted_rows.push_back(static_cast<int>(i));
    }
  }

  if (accepted_rows.empty()) {
    return;
  }

  filtered_descriptors.create(static_cast<int>(accepted_rows.size()), descriptors.cols, descriptors.type());
  for (int row = 0; row < filtered_descriptors.rows; ++row) {
    descriptors.row(accepted_rows[static_cast<size_t>(row)]).copyTo(filtered_descriptors.row(row));
  }
}
}  // namespace

PoseOptimization::PoseOptimization(
  int min_feature_count, double fx, double fy, double cx, double cy, double gravity,
  bool use_imu_preintegration, bool stereo_vo_enable, double stereo_vo_max_vertical_px,
  int stereo_vo_min_correspondences, int submap_window_size)
: min_feature_count_(min_feature_count),
  fx_(fx),
  fy_(fy),
  cx_(cx),
  cy_(cy),
  use_imu_(use_imu_preintegration),
  stereo_vo_enabled_(stereo_vo_enable),
  stereo_vo_max_vertical_px_(stereo_vo_max_vertical_px),
  stereo_vo_min_correspondences_(stereo_vo_min_correspondences),
  submap_window_size_(std::max(1, submap_window_size))
{
  (void)gravity;
}

void PoseOptimization::setCameraIntrinsics(double fx, double fy, double cx, double cy)
{
  fx_ = fx;
  fy_ = fy;
  cx_ = cx;
  cy_ = cy;
}

void PoseOptimization::setUseImuPreintegration(bool enabled)
{
  use_imu_ = enabled;
}

bool PoseOptimization::useImuPreintegration() const
{
  return use_imu_;
}

void PoseOptimization::setStereoVisualOdometryParams(
  bool enable, double max_vertical_disparity_px, int min_correspondences)
{
  stereo_vo_enabled_ = enable;
  stereo_vo_max_vertical_px_ = max_vertical_disparity_px;
  stereo_vo_min_correspondences_ = min_correspondences;
}

void PoseOptimization::integrateImu(const sensor_msgs::msg::Imu & msg)
{
  (void)msg;
}

visual_slam::map::Frame PoseOptimization::processLeftFrame(
  const sensor_msgs::msg::Image & left_msg, const std::vector<cv::KeyPoint> & keypoints_left,
  const cv::Mat & descriptors_left, const Eigen::Isometry3d & pose_prior, visual_slam::map::GlobalMap & map_db)
{
  visual_slam::map::Frame frame;
  frame.id = frame_id_++;
  frame.stamp_sec = rclcpp::Time(left_msg.header.stamp).seconds();
  frame.feature_count = static_cast<int>(keypoints_left.size());
  frame.pose = pose_prior;

  runPoseRefinementOnFrame(frame, pose_prior, {}, {});

  std::vector<Eigen::Vector3d> points_3d;
  std::vector<cv::Point2f> points_2d;
  if (trackByProjection(keypoints_left, descriptors_left, pose_prior, map_db, points_3d, points_2d)) {
    const auto [optimized_pose, ok] = runMotionOnlyBA(pose_prior, points_3d, points_2d);
    if (ok) {
      frame.pose = optimized_pose;
      last_track_stage_ = "submap_motion_only_ba";
    } else {
      last_track_stage_ = "submap_pnp_failed";
    }
  } else {
    last_track_stage_ = "not_enough_submap_matches";
  }
  last_correspondence_count_ = static_cast<int>(points_3d.size());
  return frame;
}

visual_slam::map::Frame PoseOptimization::processStereoTrackingFrame(
  const sensor_msgs::msg::Image & left_msg, const std::vector<cv::KeyPoint> & keypoints_left,
  const cv::Mat & descriptors_left, const std::vector<cv::KeyPoint> & keypoints_right,
  const cv::Mat & descriptors_right, const cv::Mat & P_left_34, const cv::Mat & P_right_34,
  const Eigen::Isometry3d & pose_prior, visual_slam::map::GlobalMap & map_db)
{
  (void)keypoints_right;
  (void)descriptors_right;

  const cv::Rect overlap_roi = stereoOverlapRoi(
    P_left_34, P_right_34, cv::Size(static_cast<int>(left_msg.width), static_cast<int>(left_msg.height)));
  std::vector<cv::KeyPoint> overlap_keypoints;
  cv::Mat overlap_descriptors;
  filterFeaturesByRoi(keypoints_left, descriptors_left, overlap_roi, overlap_keypoints, overlap_descriptors);

  visual_slam::map::Frame frame = processLeftFrame(left_msg, overlap_keypoints, overlap_descriptors, pose_prior, map_db);
  frame.feature_count = static_cast<int>(overlap_keypoints.size());
  if (last_track_stage_ == "submap_motion_only_ba") {
    last_track_stage_ = "stereo_overlap_submap_motion_only_ba";
  }
  return frame;
}

bool PoseOptimization::runFullBundleAdjustmentStub(visual_slam::map::GlobalMap & map_db) const
{
  visual_slam::map::Submap submap(submap_window_size_);
  submap.runFullBundleAdjustment(map_db);
  return true;
}

std::string PoseOptimization::lastTrackStage() const
{
  return last_track_stage_;
}

int PoseOptimization::lastCorrespondenceCount() const
{
  return last_correspondence_count_;
}

gtsam::Pose3 PoseOptimization::consumePosePrediction()
{
  return gtsam::Pose3();
}

void PoseOptimization::runPoseRefinementOnFrame(
  visual_slam::map::Frame & frame, const Eigen::Isometry3d & pose_prior,
  const std::vector<Eigen::Vector3d> & points_3d, const std::vector<cv::Point2f> & points_2d)
{
  if (points_3d.empty() || points_2d.empty()) {
    frame.pose = pose_prior;
    return;
  }
  const auto [optimized_pose, ok] = runMotionOnlyBA(pose_prior, points_3d, points_2d);
  frame.pose = ok ? optimized_pose : pose_prior;
}

bool PoseOptimization::tryStereoVoCorrespondences(
  const cv::Mat & P_left_34, const cv::Mat & P_right_34, const Eigen::Isometry3d & pose_world_to_cam_prev,
  const std::vector<cv::KeyPoint> & kpl_prev, const std::vector<cv::KeyPoint> & kpr_prev,
  const cv::Mat & desc_l_prev, const cv::Mat & desc_r_prev, const std::vector<cv::KeyPoint> & kpl_curr,
  const cv::Mat & desc_l_curr, std::vector<Eigen::Vector3d> & points_3d_world,
  std::vector<cv::Point2f> & points_2d_curr) const
{
  (void)P_left_34;
  (void)P_right_34;
  (void)pose_world_to_cam_prev;
  (void)kpl_prev;
  (void)kpr_prev;
  (void)desc_l_prev;
  (void)desc_r_prev;
  (void)kpl_curr;
  (void)desc_l_curr;
  points_3d_world.clear();
  points_2d_curr.clear();
  return false;
}

void PoseOptimization::storeStereoVoPrevious(
  const std::vector<cv::KeyPoint> & kpl, const std::vector<cv::KeyPoint> & kpr, const cv::Mat & dl,
  const cv::Mat & dr)
{
  vo_kpl_prev_ = kpl;
  vo_kpr_prev_ = kpr;
  vo_dl_prev_ = dl.clone();
  vo_dr_prev_ = dr.clone();
  stereo_vo_prev_ready_ = !vo_kpl_prev_.empty() && !vo_kpr_prev_.empty() && !vo_dl_prev_.empty() && !vo_dr_prev_.empty();
}

bool PoseOptimization::trackByProjection(
  const std::vector<cv::KeyPoint> & keypoints, const cv::Mat & descriptors,
  const Eigen::Isometry3d & pose_prior, const visual_slam::map::GlobalMap & map_db,
  std::vector<Eigen::Vector3d> & points_3d, std::vector<cv::Point2f> & points_2d) const
{
  points_3d.clear();
  points_2d.clear();
  if (keypoints.empty() || descriptors.empty()) {
    return false;
  }

  visual_slam::map::Submap submap(submap_window_size_);
  const auto map_points = submap.activeMapPoints(map_db);
  if (map_points.empty()) {
    return false;
  }

  const cv::Mat map_descriptors = descriptorMatFromMapPoints(map_points);
  std::vector<cv::DMatch> matches;
  cv::BFMatcher matcher(cv::NORM_HAMMING, true);
  matcher.match(map_descriptors, descriptors, matches);
  std::sort(matches.begin(), matches.end(), [](const cv::DMatch & a, const cv::DMatch & b) {
    return a.distance < b.distance;
  });

  points_3d.reserve(matches.size());
  points_2d.reserve(matches.size());
  for (const auto & match : matches) {
    if (
      match.queryIdx < 0 || match.trainIdx < 0 ||
      match.queryIdx >= static_cast<int>(map_points.size()) || match.trainIdx >= static_cast<int>(keypoints.size()) ||
      match.distance > kMaxDescriptorDistance)
    {
      continue;
    }

    const auto & point = map_points[static_cast<size_t>(match.queryIdx)];
    const cv::Point2d projected = projectPoint(point.position, pose_prior);
    if (std::isfinite(projected.x) && std::isfinite(projected.y)) {
      const cv::Point2f & observed = keypoints[static_cast<size_t>(match.trainIdx)].pt;
      const double dx = projected.x - static_cast<double>(observed.x);
      const double dy = projected.y - static_cast<double>(observed.y);
      if (std::sqrt(dx * dx + dy * dy) > kProjectionGatePx) {
        continue;
      }
    }

    points_3d.push_back(point.position);
    points_2d.push_back(keypoints[static_cast<size_t>(match.trainIdx)].pt);
    if (points_3d.size() >= static_cast<size_t>(std::max(min_feature_count_, stereo_vo_min_correspondences_ * 4))) {
      break;
    }
  }
  return points_3d.size() >= static_cast<size_t>(std::max(6, stereo_vo_min_correspondences_));
}

bool PoseOptimization::trySolvePnPRansac(
  const std::vector<Eigen::Vector3d> & points_3d, const std::vector<cv::Point2f> & points_2d,
  Eigen::Isometry3d & pose_world_to_cam) const
{
  if (points_3d.size() < 6 || points_3d.size() != points_2d.size()) {
    return false;
  }

  std::vector<cv::Point3f> object_points;
  object_points.reserve(points_3d.size());
  for (const auto & point : points_3d) {
    object_points.emplace_back(
      static_cast<float>(point.x()), static_cast<float>(point.y()), static_cast<float>(point.z()));
  }

  cv::Mat camera_matrix = (cv::Mat_<double>(3, 3) << fx_, 0.0, cx_, 0.0, fy_, cy_, 0.0, 0.0, 1.0);
  cv::Mat dist_coeffs = cv::Mat::zeros(4, 1, CV_64F);
  cv::Mat rvec;
  cv::Mat tvec;
  mapPoseToOpticalPose(pose_world_to_cam, rvec, tvec);

  std::vector<int> inliers;
  const bool ok = cv::solvePnPRansac(
    object_points, points_2d, camera_matrix, dist_coeffs, rvec, tvec, true, 100, 4.0, 0.99, inliers,
    cv::SOLVEPNP_ITERATIVE);
  if (!ok || inliers.size() < static_cast<size_t>(std::max(6, stereo_vo_min_correspondences_ / 2))) {
    return false;
  }

  pose_world_to_cam = opticalPoseToMapPose(rvec, tvec);
  return true;
}

std::pair<Eigen::Isometry3d, bool> PoseOptimization::runMotionOnlyBA(
  const Eigen::Isometry3d & predicted_pose, const std::vector<Eigen::Vector3d> & points_3d,
  const std::vector<cv::Point2f> & points_2d) const
{
  if (points_3d.size() < 6 || points_3d.size() != points_2d.size()) {
    return {predicted_pose, false};
  }

  Eigen::Isometry3d pose = predicted_pose;
  if (!trySolvePnPRansac(points_3d, points_2d, pose)) {
    return {predicted_pose, false};
  }
  if (!optimizePoseHuber(points_3d, points_2d, pose)) {
    return {pose, true};
  }
  return {pose, true};
}

bool PoseOptimization::optimizePoseHuber(
  const std::vector<Eigen::Vector3d> & points_3d, const std::vector<cv::Point2f> & points_2d,
  Eigen::Isometry3d & pose) const
{
  if (points_3d.size() < 6 || points_3d.size() != points_2d.size()) {
    return false;
  }

  std::vector<cv::Point3f> object_points;
  std::vector<cv::Point2f> image_points;
  object_points.reserve(points_3d.size());
  image_points.reserve(points_2d.size());

  for (size_t i = 0; i < points_3d.size(); ++i) {
    const cv::Point2d projected = projectPoint(points_3d[i], pose);
    if (!std::isfinite(projected.x) || !std::isfinite(projected.y)) {
      continue;
    }
    const double dx = projected.x - points_2d[i].x;
    const double dy = projected.y - points_2d[i].y;
    if (std::sqrt(dx * dx + dy * dy) > kProjectionGatePx) {
      continue;
    }
    object_points.emplace_back(
      static_cast<float>(points_3d[i].x()), static_cast<float>(points_3d[i].y()),
      static_cast<float>(points_3d[i].z()));
    image_points.push_back(points_2d[i]);
  }

  if (object_points.size() < 6) {
    return false;
  }

  cv::Mat camera_matrix = (cv::Mat_<double>(3, 3) << fx_, 0.0, cx_, 0.0, fy_, cy_, 0.0, 0.0, 1.0);
  cv::Mat dist_coeffs = cv::Mat::zeros(4, 1, CV_64F);
  cv::Mat rvec;
  cv::Mat tvec;
  mapPoseToOpticalPose(pose, rvec, tvec);
  cv::solvePnPRefineLM(object_points, image_points, camera_matrix, dist_coeffs, rvec, tvec);
  pose = opticalPoseToMapPose(rvec, tvec);
  return true;
}

cv::Point2d PoseOptimization::projectPoint(
  const Eigen::Vector3d & point_world, const Eigen::Isometry3d & pose_world_to_cam) const
{
  const Eigen::Vector3d point_cam_body = pose_world_to_cam * point_world;
  const Eigen::Vector3d point_cam_optical = mapToOptical(point_cam_body);
  if (point_cam_optical.z() <= 1e-6 || !point_cam_optical.allFinite()) {
    return cv::Point2d(
      std::numeric_limits<double>::quiet_NaN(), std::numeric_limits<double>::quiet_NaN());
  }

  return cv::Point2d(
    fx_ * point_cam_optical.x() / point_cam_optical.z() + cx_,
    fy_ * point_cam_optical.y() / point_cam_optical.z() + cy_);
}

cv::Rect PoseOptimization::stereoOverlapRoi(
  const cv::Mat & P_left_34, const cv::Mat & P_right_34, const cv::Size & image_size) const
{
  if (
    P_left_34.empty() || P_right_34.empty() || P_left_34.rows != 3 || P_left_34.cols != 4 ||
    P_right_34.rows != 3 || P_right_34.cols != 4 || P_left_34.type() != CV_64F || P_right_34.type() != CV_64F ||
    image_size.empty())
  {
    return cv::Rect(0, 0, std::max(0, image_size.width), std::max(0, image_size.height));
  }

  const double principal_shift = P_left_34.at<double>(0, 2) - P_right_34.at<double>(0, 2);
  const int x0 = std::max(0, static_cast<int>(std::ceil(principal_shift)));
  const int x1 = std::min(image_size.width, image_size.width + static_cast<int>(std::floor(principal_shift)));
  if (x1 <= x0) {
    return cv::Rect(0, 0, image_size.width, image_size.height);
  }
  return cv::Rect(x0, 0, x1 - x0, image_size.height);
}

}  // namespace visual_slam::tracking
