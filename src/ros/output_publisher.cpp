#include "visual_slam/ros/output_publisher.hpp"

#include <geometry_msgs/msg/transform_stamped.hpp>

#include "visual_slam/core/geometry.hpp"
#include "visual_slam/ros/conversions.hpp"

namespace visual_slam
{

namespace
{

geometry_msgs::msg::TransformStamped makeTransform(const std_msgs::msg::Header & header, const char * parent, const char * child,
                                                   const Eigen::Isometry3d & pose)
{
  const auto pose_msg = toPoseMsg(pose);
  geometry_msgs::msg::TransformStamped transform;
  transform.header.stamp = header.stamp;
  transform.header.frame_id = parent;
  transform.child_frame_id = child;
  transform.transform.translation.x = pose_msg.position.x;
  transform.transform.translation.y = pose_msg.position.y;
  transform.transform.translation.z = pose_msg.position.z;
  transform.transform.rotation = pose_msg.orientation;
  return transform;
}

}  // namespace

OutputPublisher::OutputPublisher(rclcpp::Node & node)
: odometry_pub_(node.create_publisher<nav_msgs::msg::Odometry>("/visual_slam/tracking/odom", 10)),
  path_pub_(node.create_publisher<nav_msgs::msg::Path>("/visual_slam/tracking/path", rclcpp::QoS(1).reliable())),
  tf_broadcaster_(node),
  static_tf_broadcaster_(node)
{}

void OutputPublisher::publishPose(const std_msgs::msg::Header & header, const Eigen::Isometry3d & world_to_cam)
{
  if(!static_tf_published_)
  {
    static_tf_broadcaster_.sendTransform(makeTransform(header, "base_link", "cam0_link", opticalInBody()));
    static_tf_published_ = true;
  }
  const Eigen::Isometry3d pose = world_to_cam.inverse();
  tf_broadcaster_.sendTransform(makeTransform(header, "map", "base_link", pose));

  nav_msgs::msg::Odometry odometry;
  odometry.header.stamp = header.stamp;
  odometry.header.frame_id = "map";
  odometry.child_frame_id = "base_link";
  odometry.pose.pose = toPoseMsg(pose);
  odometry_pub_->publish(odometry);

  geometry_msgs::msg::PoseStamped pose_stamped;
  pose_stamped.header = odometry.header;
  pose_stamped.pose = odometry.pose.pose;
  path_msg_.header = odometry.header;
  path_msg_.poses.push_back(pose_stamped);
  if(path_pub_->get_subscription_count() > 0)
  {
    path_pub_->publish(path_msg_);
  }

  std::lock_guard<std::mutex> lock(mutex_);
  last_position_ = std::make_pair(rclcpp::Time(header.stamp).seconds(), pose.translation());
}

std::optional<std::pair<double, Eigen::Vector3d>> OutputPublisher::lastPosition() const
{
  std::lock_guard<std::mutex> lock(mutex_);
  return last_position_;
}

}  // namespace visual_slam
