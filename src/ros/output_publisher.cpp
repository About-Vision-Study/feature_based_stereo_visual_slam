#include "visual_slam/ros/output_publisher.hpp"

#include <cv_bridge/cv_bridge.h>
#include <geometry_msgs/msg/transform_stamped.hpp>
#include <opencv2/imgproc.hpp>
#include <sensor_msgs/image_encodings.hpp>
#include <tf2/LinearMath/Quaternion.h>

#include <tf2/LinearMath/Matrix3x3.h>

#include "visual_slam/core/feature_utils.hpp"

namespace visual_slam::util::ros_node
{

inline constexpr size_t kMaxProjectedPoints = 1200;
inline constexpr double kNearestFeatureGatePx = 8.0;
inline constexpr int kMaxDrawnPairs = 200;
inline constexpr int kProjectionLegendY = 50;

inline tf2::Quaternion cameraOpticalRotationInBase()
{
  tf2::Matrix3x3 rotation(0.0, 0.0, 1.0, -1.0, 0.0, 0.0, 0.0, -1.0, 0.0);
  tf2::Quaternion quaternion;
  rotation.getRotation(quaternion);
  quaternion.normalize();
  return quaternion;
}

inline Eigen::Vector3d mapToOptical(const Eigen::Vector3d & point_map_frame)
{
  return Eigen::Vector3d(
    -point_map_frame.y(), -point_map_frame.z(),
    point_map_frame.x());
}

inline bool projectMapPointToPixel(
  const map::MapPoint & point, const Eigen::Isometry3d & pose_world_to_camera,
  const cv::Mat & projection, const cv::Size & image_size, cv::Point2f & pixel)
{
  if (!util::feature::validProjectionMatrix(projection) || image_size.empty()) {
    return false;
  }

  const Eigen::Vector3d point_camera_body =
    pose_world_to_camera * point.position;
  const Eigen::Vector3d point_camera_optical = mapToOptical(point_camera_body);
  if (!point_camera_optical.allFinite() || point_camera_optical.z() <= 1e-6) {
    return false;
  }

  const double fx = projection.at<double>(0, 0);
  const double fy = projection.at<double>(1, 1);
  const double cx = projection.at<double>(0, 2);
  const double cy = projection.at<double>(1, 2);
  const double u =
    fx * point_camera_optical.x() / point_camera_optical.z() + cx;
  const double v =
    fy * point_camera_optical.y() / point_camera_optical.z() + cy;
  if (!std::isfinite(u) || !std::isfinite(v) || u < 0.0 || v < 0.0 ||
    u >= image_size.width || v >= image_size.height)
  {
    return false;
  }

  pixel = cv::Point2f(static_cast<float>(u), static_cast<float>(v));
  return true;
}

}  // namespace visual_slam::util::ros_node

namespace ros_node_util = visual_slam::util::ros_node;

namespace visual_slam
{

OutputPublisher::OutputPublisher(
  rclcpp::Node & node, const std::string & odometry_topic,
  const std::string & projection_debug_image_topic, map::MapStore & map_db,
  const std::string & path_topic)
: logger_(node.get_logger().get_child("output_publisher")), map_db_(map_db)
{
  odometry_pub_ =
    node.create_publisher<nav_msgs::msg::Odometry>(odometry_topic, 10);
  if (!path_topic.empty()) {
    path_pub_ = node.create_publisher<nav_msgs::msg::Path>(
      path_topic, rclcpp::QoS(1).reliable());
    RCLCPP_INFO(logger_, "Estimated path enabled on \"%s\"", path_topic.c_str());
  }
  if (!projection_debug_image_topic.empty()) {
    projection_debug_image_pub_ = node.create_publisher<sensor_msgs::msg::Image>(
      projection_debug_image_topic, rclcpp::QoS(1).reliable());
    RCLCPP_INFO(
      logger_, "Map projection debug image enabled on \"%s\"",
      projection_debug_image_topic.c_str());
  }

  tf_broadcaster_ = std::make_unique<tf2_ros::TransformBroadcaster>(node);
  static_tf_broadcaster_ =
    std::make_unique<tf2_ros::StaticTransformBroadcaster>(node);
}

void OutputPublisher::publishStaticTfIfNeeded(const std_msgs::msg::Header & header)
{
  if (static_tf_published_) {
    return;
  }
  const tf2::Quaternion q_base_cam =
    ros_node_util::cameraOpticalRotationInBase();
  geometry_msgs::msg::TransformStamped base_to_cam;
  base_to_cam.header.stamp = header.stamp;
  base_to_cam.header.frame_id = "base_link";
  base_to_cam.child_frame_id = "cam0_link";
  base_to_cam.transform.translation.x = 0.0;
  base_to_cam.transform.translation.y = 0.0;
  base_to_cam.transform.translation.z = 0.0;
  base_to_cam.transform.rotation.x = q_base_cam.x();
  base_to_cam.transform.rotation.y = q_base_cam.y();
  base_to_cam.transform.rotation.z = q_base_cam.z();
  base_to_cam.transform.rotation.w = q_base_cam.w();
  static_tf_broadcaster_->sendTransform(base_to_cam);
  static_tf_published_ = true;
}

void OutputPublisher::publishPose(
  const std_msgs::msg::Header & header,
  const Eigen::Isometry3d & pose_world_to_cam)
{
  const Eigen::Isometry3d pose_base_to_world = pose_world_to_cam.inverse();
  Eigen::Quaterniond q(pose_base_to_world.linear());
  q.normalize();

  geometry_msgs::msg::TransformStamped map_to_base;
  map_to_base.header.stamp = header.stamp;
  map_to_base.header.frame_id = "map";
  map_to_base.child_frame_id = "base_link";
  map_to_base.transform.translation.x = pose_base_to_world.translation().x();
  map_to_base.transform.translation.y = pose_base_to_world.translation().y();
  map_to_base.transform.translation.z = pose_base_to_world.translation().z();
  map_to_base.transform.rotation.x = q.x();
  map_to_base.transform.rotation.y = q.y();
  map_to_base.transform.rotation.z = q.z();
  map_to_base.transform.rotation.w = q.w();
  tf_broadcaster_->sendTransform(map_to_base);

  nav_msgs::msg::Odometry odom_msg;
  odom_msg.header.stamp = header.stamp;
  odom_msg.header.frame_id = "map";
  odom_msg.child_frame_id = "base_link";
  odom_msg.pose.pose.position.x = pose_base_to_world.translation().x();
  odom_msg.pose.pose.position.y = pose_base_to_world.translation().y();
  odom_msg.pose.pose.position.z = pose_base_to_world.translation().z();
  odom_msg.pose.pose.orientation.x = q.x();
  odom_msg.pose.pose.orientation.y = q.y();
  odom_msg.pose.pose.orientation.z = q.z();
  odom_msg.pose.pose.orientation.w = q.w();
  odometry_pub_->publish(odom_msg);

  last_position_ = std::make_pair(
    rclcpp::Time(header.stamp).seconds(), pose_base_to_world.translation());

  if (path_pub_) {
    geometry_msgs::msg::PoseStamped pose_stamped;
    pose_stamped.header = odom_msg.header;
    pose_stamped.pose = odom_msg.pose.pose;
    path_msg_.header = odom_msg.header;
    path_msg_.poses.push_back(pose_stamped);
    path_pub_->publish(path_msg_);
  }
}

std::optional<std::pair<double, Eigen::Vector3d>> OutputPublisher::lastPosition() const
{
  return last_position_;
}

void OutputPublisher::publishProjectionDebugImage(
  const std_msgs::msg::Header & header, const cv::Mat & left_gray_8u,
  const std::vector<cv::KeyPoint> & left_keypoints,
  const Eigen::Isometry3d & pose_world_to_cam, const cv::Mat & projection)
{
  if (!projection_debug_image_pub_ || left_gray_8u.empty()) {
    return;
  }

  cv::Mat overlay;
  if (left_gray_8u.channels() == 1) {
    cv::cvtColor(left_gray_8u, overlay, cv::COLOR_GRAY2BGR);
  } else {
    overlay = left_gray_8u.clone();
  }

  for (const cv::KeyPoint & keypoint : left_keypoints) {
    cv::circle(
      overlay, keypoint.pt, 2, cv::Scalar(0, 220, 255), 1,
      cv::LINE_AA);
  }

  // The active submap, not the whole map: tracking only ever associates
  // against this window, so projecting everything made the overlay show
  // crosses tracking could never have used (and buried the relevant ones
  // under old points, since the global vector is oldest-first).
  const std::vector<visual_slam::map::MapPoint> map_points =
    map_db_.activeMapPoints();
  std::vector<cv::Point2f> projected_points;
  projected_points.reserve(map_points.size());
  const cv::Size image_size(overlay.cols, overlay.rows);
  for (const auto & point : map_points) {
    cv::Point2f pixel;
    if (!ros_node_util::projectMapPointToPixel(
        point, pose_world_to_cam, projection, image_size, pixel))
    {
      continue;
    }

    projected_points.push_back(pixel);
    cv::drawMarker(
      overlay, pixel, cv::Scalar(255, 0, 255), cv::MARKER_CROSS, 8,
      1, cv::LINE_AA);
    if (projected_points.size() >= ros_node_util::kMaxProjectedPoints) {
      break;
    }
  }

  int nearby_pairs = 0;
  for (const cv::Point2f & projected : projected_points) {
    double best_distance_sq = ros_node_util::kNearestFeatureGatePx *
      ros_node_util::kNearestFeatureGatePx;
    cv::Point2f best_feature;
    bool found = false;
    for (const cv::KeyPoint & keypoint : left_keypoints) {
      const double dx = static_cast<double>(projected.x - keypoint.pt.x);
      const double dy = static_cast<double>(projected.y - keypoint.pt.y);
      const double distance_sq = dx * dx + dy * dy;
      if (distance_sq < best_distance_sq) {
        best_distance_sq = distance_sq;
        best_feature = keypoint.pt;
        found = true;
      }
    }

    if (!found) {
      continue;
    }

    cv::line(
      overlay, projected, best_feature, cv::Scalar(0, 255, 0), 1,
      cv::LINE_AA);
    cv::circle(
      overlay, best_feature, 4, cv::Scalar(0, 120, 255), 1,
      cv::LINE_AA);
    ++nearby_pairs;
    if (nearby_pairs >= ros_node_util::kMaxDrawnPairs) {
      break;
    }
  }

  // submap_points vs projected separates "the window is empty/stale" from
  // "the window is populated but sits outside the current view".
  const std::string label =
    "2D features=" + std::to_string(left_keypoints.size()) +
    " submap_points=" + std::to_string(map_points.size()) +
    " projected=" + std::to_string(projected_points.size()) +
    " nearby=" + std::to_string(nearby_pairs);
  cv::putText(
    overlay, label, cv::Point(12, 24), cv::FONT_HERSHEY_SIMPLEX, 0.65,
    cv::Scalar(0, 0, 0), 3, cv::LINE_AA);
  cv::putText(
    overlay, label, cv::Point(12, 24), cv::FONT_HERSHEY_SIMPLEX, 0.65,
    cv::Scalar(255, 255, 255), 1, cv::LINE_AA);

  cv::circle(
    overlay, cv::Point(18, ros_node_util::kProjectionLegendY), 3,
    cv::Scalar(0, 220, 255), 1, cv::LINE_AA);
  cv::putText(
    overlay, "detected 2D feature",
    cv::Point(32, ros_node_util::kProjectionLegendY + 5),
    cv::FONT_HERSHEY_SIMPLEX, 0.5, cv::Scalar(255, 255, 255), 1,
    cv::LINE_AA);
  cv::drawMarker(
    overlay, cv::Point(18, ros_node_util::kProjectionLegendY + 22),
    cv::Scalar(255, 0, 255), cv::MARKER_CROSS, 8, 1, cv::LINE_AA);
  cv::putText(
    overlay, "projected submap point",
    cv::Point(32, ros_node_util::kProjectionLegendY + 27),
    cv::FONT_HERSHEY_SIMPLEX, 0.5, cv::Scalar(255, 255, 255), 1,
    cv::LINE_AA);

  cv_bridge::CvImage image_msg;
  image_msg.header = header;
  image_msg.encoding = sensor_msgs::image_encodings::BGR8;
  image_msg.image = overlay;
  projection_debug_image_pub_->publish(*image_msg.toImageMsg());
}

}  // namespace visual_slam
