#include "visual_slam/tracking/pose_optimization.hpp"

namespace visual_slam::tracking
{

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
  (void)left_msg;
  (void)keypoints_left;
  (void)descriptors_left;
  (void)map_db;

  visual_slam::map::Frame frame;
  frame.id = frame_id_++;
  frame.pose = pose_prior;
  last_track_stage_ = "not_implemented";
  last_correspondence_count_ = 0;
  return frame;
}

visual_slam::map::Frame PoseOptimization::processStereoTrackingFrame(
  const sensor_msgs::msg::Image & left_msg, const std::vector<cv::KeyPoint> & keypoints_left,
  const cv::Mat & descriptors_left, const std::vector<cv::KeyPoint> & keypoints_right,
  const cv::Mat & descriptors_right, const cv::Mat & P_left_34, const cv::Mat & P_right_34,
  const Eigen::Isometry3d & pose_prior, visual_slam::map::GlobalMap & map_db)
{
  (void)left_msg;
  (void)keypoints_left;
  (void)descriptors_left;
  (void)keypoints_right;
  (void)descriptors_right;
  (void)P_left_34;
  (void)P_right_34;
  (void)map_db;

  visual_slam::map::Frame frame;
  frame.id = frame_id_++;
  frame.pose = pose_prior;
  last_track_stage_ = "not_implemented";
  last_correspondence_count_ = 0;
  return frame;
}

bool PoseOptimization::runFullBundleAdjustmentStub(visual_slam::map::GlobalMap & map_db) const
{
  (void)map_db;
  return false;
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
  (void)points_3d;
  (void)points_2d;
  frame.pose = pose_prior;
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
  (void)kpl;
  (void)kpr;
  (void)dl;
  (void)dr;
}

bool PoseOptimization::trackByProjection(
  const std::vector<cv::KeyPoint> & keypoints, const cv::Mat & descriptors,
  const visual_slam::map::GlobalMap & map_db, std::vector<Eigen::Vector3d> & points_3d,
  std::vector<cv::Point2f> & points_2d) const
{
  (void)keypoints;
  (void)descriptors;
  (void)map_db;
  points_3d.clear();
  points_2d.clear();
  return false;
}

bool PoseOptimization::trySolvePnPRansac(
  const std::vector<Eigen::Vector3d> & points_3d, const std::vector<cv::Point2f> & points_2d,
  Eigen::Isometry3d & pose_world_to_cam) const
{
  (void)points_3d;
  (void)points_2d;
  (void)pose_world_to_cam;
  return false;
}

std::pair<Eigen::Isometry3d, bool> PoseOptimization::runMotionOnlyBA(
  const Eigen::Isometry3d & predicted_pose, const std::vector<Eigen::Vector3d> & points_3d,
  const std::vector<cv::Point2f> & points_2d) const
{
  (void)points_3d;
  (void)points_2d;
  return {predicted_pose, false};
}

bool PoseOptimization::optimizePoseHuber(
  const std::vector<Eigen::Vector3d> & points_3d, const std::vector<cv::Point2f> & points_2d,
  Eigen::Isometry3d & pose) const
{
  (void)points_3d;
  (void)points_2d;
  (void)pose;
  return false;
}

cv::Point2d PoseOptimization::projectPoint(
  const Eigen::Vector3d & point_world, const Eigen::Isometry3d & pose_world_to_cam) const
{
  (void)point_world;
  (void)pose_world_to_cam;
  return cv::Point2d();
}

}
