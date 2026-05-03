#pragma once

#include <rclcpp/rclcpp.hpp>
#include <rmw/types.h>

#include <string>

class ParamServer
{
public:
  bool debug_mode_{true};
  std::string history_policy_;
  std::string reliability_policy_;

  std::string input_cam_topic_;
  std::string input_camera_info_topic_;
  std::string input_imu_topic_;
  std::string output_odometry_topic_;
  std::string output_pose_topic_;
  std::string output_map_points_topic_;
  std::string output_pose_graph_marker_topic_;
  /** BGR image with ORB keypoints drawn; empty string disables publishing */
  std::string output_orb_debug_image_topic_;
  /** Root directory under which shutdown_NNNN subfolders are written. Empty → ./visual_slam_map_dumps */
  std::string map_save_directory_;

  double gravity_{9.81};
  double keyframe_distance_m_{1.0};
  int submap_window_size_{10};
  int tracking_init_min_frames_{5};
  int tracking_min_feature_count_{120};
  double camera_fx_{525.0};
  double camera_fy_{525.0};
  double camera_cx_{320.0};
  double camera_cy_{240.0};
  int loop_min_inliers_{30};
  double loop_candidate_distance_m_{2.0};
  int loop_lm_max_iterations_{30};

  explicit ParamServer(rclcpp::Node * node)
  {
    node->declare_parameter<bool>("debug_mode", true);
    node->get_parameter("debug_mode", debug_mode_);

    node->declare_parameter<std::string>("qos.history_policy", "history_keep_last");
    node->get_parameter("qos.history_policy", history_policy_);
    node->declare_parameter<std::string>("qos.reliability_policy", "reliability_best_effort");
    node->get_parameter("qos.reliability_policy", reliability_policy_);

    node->declare_parameter<std::string>("input.cam_topic", "/camera/image_raw");
    node->get_parameter("input.cam_topic", input_cam_topic_);
    node->declare_parameter<std::string>("input.camera_info_topic", "/camera/camera_info");
    node->get_parameter("input.camera_info_topic", input_camera_info_topic_);
    node->declare_parameter<std::string>("input.imu_topic", "/imu");
    node->get_parameter("input.imu_topic", input_imu_topic_);

    node->declare_parameter<std::string>("output.odometry_topic", "/visual_slam/odometry");
    node->get_parameter("output.odometry_topic", output_odometry_topic_);
    node->declare_parameter<std::string>("output.pose_topic", "/visual_slam/pose_with_covariance");
    node->get_parameter("output.pose_topic", output_pose_topic_);
    node->declare_parameter<std::string>("output.map_points_topic", "/visual_slam/debug/map_points");
    node->get_parameter("output.map_points_topic", output_map_points_topic_);
    node->declare_parameter<std::string>("output.pose_graph_marker_topic", "/visual_slam/debug/pose_graph");
    node->get_parameter("output.pose_graph_marker_topic", output_pose_graph_marker_topic_);

    node->declare_parameter<std::string>("output.orb_debug_image_topic", "/visual_slam/debug/orb_overlay");
    node->get_parameter("output.orb_debug_image_topic", output_orb_debug_image_topic_);

    node->declare_parameter<std::string>("output.map_save_directory", "");
    node->get_parameter("output.map_save_directory", map_save_directory_);

    node->declare_parameter<double>("imu.gravity", 9.81);
    node->get_parameter("imu.gravity", gravity_);

    node->declare_parameter<double>("keyframe.distance_m", 1.0);
    node->get_parameter("keyframe.distance_m", keyframe_distance_m_);

    node->declare_parameter<int>("submapping.window_size", 10);
    node->get_parameter("submapping.window_size", submap_window_size_);

    node->declare_parameter<int>("tracking.init.min_frames", 5);
    node->get_parameter("tracking.init.min_frames", tracking_init_min_frames_);
    node->declare_parameter<int>("tracking.min_feature_count", 120);
    node->get_parameter("tracking.min_feature_count", tracking_min_feature_count_);
    node->declare_parameter<double>("tracking.camera.fx", 525.0);
    node->get_parameter("tracking.camera.fx", camera_fx_);
    node->declare_parameter<double>("tracking.camera.fy", 525.0);
    node->get_parameter("tracking.camera.fy", camera_fy_);
    node->declare_parameter<double>("tracking.camera.cx", 320.0);
    node->get_parameter("tracking.camera.cx", camera_cx_);
    node->declare_parameter<double>("tracking.camera.cy", 240.0);
    node->get_parameter("tracking.camera.cy", camera_cy_);

    node->declare_parameter<int>("loop.min_inliers", 30);
    node->get_parameter("loop.min_inliers", loop_min_inliers_);
    node->declare_parameter<double>("loop.candidate_distance_m", 2.0);
    node->get_parameter("loop.candidate_distance_m", loop_candidate_distance_m_);
    node->declare_parameter<int>("loop.lm.max_iterations", 30);
    node->get_parameter("loop.lm.max_iterations", loop_lm_max_iterations_);
  }

  rclcpp::QoS paramQosPolicy(
    const std::string & history_policy, const std::string & reliability_policy) const
  {
    rmw_qos_profile_t qos_profile = rmw_qos_profile_default;

    qos_profile.history = history_policy == "history_keep_all" ? RMW_QOS_POLICY_HISTORY_KEEP_ALL
                                                                : RMW_QOS_POLICY_HISTORY_KEEP_LAST;
    qos_profile.reliability =
      reliability_policy == "reliability_reliable" ? RMW_QOS_POLICY_RELIABILITY_RELIABLE
                                                    : RMW_QOS_POLICY_RELIABILITY_BEST_EFFORT;
    qos_profile.depth = 10;

    return rclcpp::QoS(rclcpp::QoSInitialization(qos_profile.history, qos_profile.depth), qos_profile);
  }
};