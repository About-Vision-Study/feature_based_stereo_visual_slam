#pragma once

#include <string>

#include <rclcpp/rclcpp.hpp>
#include <rmw/types.h>

#include "visual_slam/ros/params/declare_util.hpp"

namespace visual_slam::params
{

/** Node-level I/O settings: topics, QoS, sync queue, debug switch. */
struct NodeParams
{
  bool debug_mode{true};
  std::string history_policy;
  std::string reliability_policy;

  std::string input_left_cam_topic;
  std::string input_right_cam_topic;
  /** NavSatFix topic used as evaluation ground truth; empty string disables. */
  std::string input_gps_fix_topic;
  /** Absolute-orientation IMU: aligns the ground-truth heading and supplies
   *  the rotation prior for tracking; empty string disables both. */
  std::string input_imu_topic;
  int stereo_sync_queue_size{30};

  std::string output_odometry_topic;
  /** Online estimated trajectory as nav_msgs/Path; empty string disables. */
  std::string output_path_topic;
  /** GPS ground-truth trajectory as nav_msgs/Path; empty string disables. */
  std::string output_ground_truth_path_topic;
  /** Optimized keyframe trajectory as nav_msgs/Path; empty string disables. */
  std::string output_keyframe_path_topic;
  double ground_truth_min_heading_distance_m{1.5};
  std::string output_map_points_topic;
  std::string output_global_map_points_topic;
  std::string output_keyframe_poses_topic;
  /** Pose-graph nodes+edges as an RViz MarkerArray; empty string disables publishing */
  std::string output_graph_markers_topic;
  /** Covisibility graph as its own RViz MarkerArray, weighted by shared map
   * points; empty string disables publishing */
  std::string output_covisibility_markers_topic;
  /** Accumulated per-keyframe dense SGBM global map cloud; empty string disables publishing */
  std::string output_dense_map_points_topic;
  /** BGR image with ORB keypoints drawn; empty string disables publishing */
  std::string output_orb_debug_image_topic;
  /** Left image overlay with detected 2D features and projected 3D map points; empty string disables publishing */
  std::string output_projection_debug_image_topic;
};

inline NodeParams loadNodeParams(rclcpp::Node & node)
{
  NodeParams p;
  p.debug_mode = declareAndGet<bool>(node, "debug_mode", true);
  p.history_policy =
    declareAndGet<std::string>(node, "qos.history_policy", "history_keep_last");
  p.reliability_policy = declareAndGet<std::string>(
    node, "qos.reliability_policy", "reliability_best_effort");

  p.input_left_cam_topic = declareAndGet<std::string>(
    node, "input.left_cam_topic", "/kitti/camera/color/left/image_rect_color");
  p.input_right_cam_topic = declareAndGet<std::string>(
    node, "input.right_cam_topic", "/kitti/camera/color/right/image_rect_color");
  p.input_gps_fix_topic = declareAndGet<std::string>(
    node, "input.gps_fix_topic", "/kitti/oxts/gps/fix");
  p.input_imu_topic = declareAndGet<std::string>(
    node, "input.imu_topic", "/kitti/oxts/imu");
  p.stereo_sync_queue_size =
    declareAndGet<int>(node, "tracking.stereo.sync_queue_size", 30);

  p.output_odometry_topic = declareAndGet<std::string>(
    node, "output.odometry_topic", "/visual_slam/odometry");
  p.output_path_topic = declareAndGet<std::string>(
    node, "output.path_topic", "/visual_slam/tracking/path");
  p.output_ground_truth_path_topic = declareAndGet<std::string>(
    node, "output.ground_truth_path_topic", "/visual_slam/ground_truth/path");
  p.output_keyframe_path_topic = declareAndGet<std::string>(
    node, "output.keyframe_path_topic", "/visual_slam/global_graph/keyframe_path");
  p.ground_truth_min_heading_distance_m = declareAndGet<double>(
    node, "ground_truth.min_heading_distance_m", 1.5);
  p.output_map_points_topic = declareAndGet<std::string>(
    node, "output.map_points_topic", "/visual_slam/debug/map_points");
  p.output_global_map_points_topic = declareAndGet<std::string>(
    node, "output.global_map_points_topic", "/visual_slam/debug/global_map_points");
  p.output_keyframe_poses_topic = declareAndGet<std::string>(
    node, "output.keyframe_poses_topic", "/visual_slam/debug/keyframe_poses");
  p.output_graph_markers_topic = declareAndGet<std::string>(
    node, "output.graph_markers_topic", "/visual_slam/global_graph/markers");
  p.output_covisibility_markers_topic = declareAndGet<std::string>(
    node, "output.covisibility_markers_topic",
    "/visual_slam/global_graph/covisibility");
  p.output_dense_map_points_topic = declareAndGet<std::string>(
    node, "output.dense_map_points_topic", "/visual_slam/global_map/dense_points");
  p.output_orb_debug_image_topic = declareAndGet<std::string>(
    node, "output.orb_debug_image_topic", "/visual_slam/debug/orb_overlay");
  p.output_projection_debug_image_topic = declareAndGet<std::string>(
    node, "output.projection_debug_image_topic",
    "/visual_slam/debug/projection_overlay");
  return p;
}

inline rclcpp::QoS qosFromPolicy(
  const std::string & history_policy, const std::string & reliability_policy)
{
  rmw_qos_profile_t qos_profile = rmw_qos_profile_default;
  qos_profile.history = history_policy == "history_keep_all" ?
    RMW_QOS_POLICY_HISTORY_KEEP_ALL : RMW_QOS_POLICY_HISTORY_KEEP_LAST;
  qos_profile.reliability =
    reliability_policy == "reliability_reliable" ?
    RMW_QOS_POLICY_RELIABILITY_RELIABLE : RMW_QOS_POLICY_RELIABILITY_BEST_EFFORT;
  qos_profile.depth = 10;

  return rclcpp::QoS(
    rclcpp::QoSInitialization(qos_profile.history, qos_profile.depth),
    qos_profile);
}

}  // namespace visual_slam::params
