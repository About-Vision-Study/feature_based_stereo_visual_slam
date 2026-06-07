#pragma once

#include <rclcpp/rclcpp.hpp>
#include <rmw/types.h>

#include <string>
#include <vector>

class ParamServer
{
public:
  bool debug_mode_{true};
  std::string history_policy_;
  std::string reliability_policy_;

  std::string input_left_cam_topic_;
  std::string input_right_cam_topic_;
  std::string input_imu_topic_;

  std::string output_odometry_topic_;
  std::string output_pose_topic_;
  std::string output_map_points_topic_;
  std::string output_pose_graph_marker_topic_;
  /** BGR image with ORB keypoints drawn; empty string disables publishing */
  std::string output_orb_debug_image_topic_;
  /** Left image overlay with detected 2D features and projected 3D map points; empty string disables publishing */
  std::string output_projection_debug_image_topic_;
  /** Root directory under which shutdown_NNNN subfolders are written. Empty → ./visual_slam_map_dumps */
  std::string map_save_directory_;

  double gravity_{9.81};
  double keyframe_distance_m_{1.0};
  int submap_window_size_{10};
  int tracking_min_feature_count_{120};
  double camera_fx_{525.0};
  double camera_fy_{525.0};
  double camera_cx_{320.0};
  double camera_cy_{240.0};
  bool tracking_rectification_enable_{false};
  std::vector<double> tracking_rectification_left_size_;
  std::vector<double> tracking_rectification_left_rect_size_;
  std::vector<double> tracking_rectification_left_k_;
  std::vector<double> tracking_rectification_left_d_;
  std::vector<double> tracking_rectification_left_r_;
  std::vector<double> tracking_rectification_left_p_;
  std::vector<double> tracking_rectification_right_size_;
  std::vector<double> tracking_rectification_right_rect_size_;
  std::vector<double> tracking_rectification_right_k_;
  std::vector<double> tracking_rectification_right_d_;
  std::vector<double> tracking_rectification_right_r_;
  std::vector<double> tracking_rectification_right_p_;

  /** When false (default), pose prediction uses the previous frame pose (visual-only). */
  bool tracking_use_imu_preintegration_{false};

  /**
   * When true, tracking uses two-frame stereo VO: triangulate 3D in the previous left camera from
   * previous L/R ORB, reproject into current left features via temporal matching (fallback: map).
   */
  bool tracking_stereo_vo_enable_{true};
  double tracking_stereo_vo_max_vertical_disparity_px_{3.0};
  int tracking_stereo_vo_min_correspondences_{20};

  int stereo_sync_queue_size_{30};
  int stereo_min_matches_{40};
  int stereo_min_initial_map_points_{15};
  double stereo_max_vertical_disparity_px_{3.0};
  /** Triangulated 3D in left camera frame; use with rectified images + matching projection parameters. */
  double stereo_init_min_depth_m_{0.3};
  double stereo_init_max_depth_m_{150.0};
  /** After depth clip: keep z in [median/ratio, median*ratio] (0 = disable). Cuts bad stereo matches. */
  double stereo_init_median_span_ratio_{6.0};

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

    node->declare_parameter<std::string>("input.left_cam_topic", "/kitti/camera/color/left/image_rect_color");
    node->get_parameter("input.left_cam_topic", input_left_cam_topic_);
    node->declare_parameter<std::string>("input.right_cam_topic", "/kitti/camera/color/right/image_rect_color");
    node->get_parameter("input.right_cam_topic", input_right_cam_topic_);
    node->declare_parameter<std::string>("input.imu_topic", "/kitti/oxts/imu");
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
    node->declare_parameter<std::string>(
      "output.projection_debug_image_topic", "/visual_slam/debug/projection_overlay");
    node->get_parameter("output.projection_debug_image_topic", output_projection_debug_image_topic_);

    node->declare_parameter<std::string>("output.map_save_directory", "");
    node->get_parameter("output.map_save_directory", map_save_directory_);

    node->declare_parameter<double>("imu.gravity", 9.81);
    node->get_parameter("imu.gravity", gravity_);

    node->declare_parameter<double>("keyframe.distance_m", 1.0);
    node->get_parameter("keyframe.distance_m", keyframe_distance_m_);

    node->declare_parameter<int>("submapping.window_size", 10);
    node->get_parameter("submapping.window_size", submap_window_size_);

    node->declare_parameter<int>("tracking.stereo.sync_queue_size", 30);
    node->get_parameter("tracking.stereo.sync_queue_size", stereo_sync_queue_size_);
    node->declare_parameter<int>("tracking.stereo.min_matches", 40);
    node->get_parameter("tracking.stereo.min_matches", stereo_min_matches_);
    node->declare_parameter<int>("tracking.stereo.min_initial_map_points", 15);
    node->get_parameter("tracking.stereo.min_initial_map_points", stereo_min_initial_map_points_);
    node->declare_parameter<double>("tracking.stereo.max_vertical_disparity_px", 3.0);
    node->get_parameter("tracking.stereo.max_vertical_disparity_px", stereo_max_vertical_disparity_px_);

    node->declare_parameter<double>("tracking.stereo.init.min_depth_m", 0.3);
    node->get_parameter("tracking.stereo.init.min_depth_m", stereo_init_min_depth_m_);
    node->declare_parameter<double>("tracking.stereo.init.max_depth_m", 150.0);
    node->get_parameter("tracking.stereo.init.max_depth_m", stereo_init_max_depth_m_);
    node->declare_parameter<double>("tracking.stereo.init.median_span_ratio", 6.0);
    node->get_parameter("tracking.stereo.init.median_span_ratio", stereo_init_median_span_ratio_);
    if (stereo_init_min_depth_m_ < 1e-6) {
      stereo_init_min_depth_m_ = 0.3;
    }
    if (stereo_init_max_depth_m_ <= stereo_init_min_depth_m_) {
      stereo_init_max_depth_m_ = stereo_init_min_depth_m_ + 1.0;
    }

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

    node->declare_parameter<bool>("tracking.rectification.enable", false);
    node->get_parameter("tracking.rectification.enable", tracking_rectification_enable_);
    node->declare_parameter<std::vector<double>>("tracking.rectification.left.size", std::vector<double>{});
    node->get_parameter("tracking.rectification.left.size", tracking_rectification_left_size_);
    node->declare_parameter<std::vector<double>>("tracking.rectification.left.rect_size", std::vector<double>{});
    node->get_parameter("tracking.rectification.left.rect_size", tracking_rectification_left_rect_size_);
    node->declare_parameter<std::vector<double>>("tracking.rectification.left.k", std::vector<double>{});
    node->get_parameter("tracking.rectification.left.k", tracking_rectification_left_k_);
    node->declare_parameter<std::vector<double>>("tracking.rectification.left.d", std::vector<double>{});
    node->get_parameter("tracking.rectification.left.d", tracking_rectification_left_d_);
    node->declare_parameter<std::vector<double>>("tracking.rectification.left.r", std::vector<double>{});
    node->get_parameter("tracking.rectification.left.r", tracking_rectification_left_r_);
    node->declare_parameter<std::vector<double>>("tracking.rectification.left.p", std::vector<double>{});
    node->get_parameter("tracking.rectification.left.p", tracking_rectification_left_p_);
    node->declare_parameter<std::vector<double>>("tracking.rectification.right.size", std::vector<double>{});
    node->get_parameter("tracking.rectification.right.size", tracking_rectification_right_size_);
    node->declare_parameter<std::vector<double>>("tracking.rectification.right.rect_size", std::vector<double>{});
    node->get_parameter("tracking.rectification.right.rect_size", tracking_rectification_right_rect_size_);
    node->declare_parameter<std::vector<double>>("tracking.rectification.right.k", std::vector<double>{});
    node->get_parameter("tracking.rectification.right.k", tracking_rectification_right_k_);
    node->declare_parameter<std::vector<double>>("tracking.rectification.right.d", std::vector<double>{});
    node->get_parameter("tracking.rectification.right.d", tracking_rectification_right_d_);
    node->declare_parameter<std::vector<double>>("tracking.rectification.right.r", std::vector<double>{});
    node->get_parameter("tracking.rectification.right.r", tracking_rectification_right_r_);
    node->declare_parameter<std::vector<double>>("tracking.rectification.right.p", std::vector<double>{});
    node->get_parameter("tracking.rectification.right.p", tracking_rectification_right_p_);

    node->declare_parameter<bool>("tracking.use_imu_preintegration", false);
    node->get_parameter("tracking.use_imu_preintegration", tracking_use_imu_preintegration_);

    node->declare_parameter<bool>("tracking.stereo_vo.enable", true);
    node->get_parameter("tracking.stereo_vo.enable", tracking_stereo_vo_enable_);
    node->declare_parameter<double>("tracking.stereo_vo.max_vertical_disparity_px", 3.0);
    node->get_parameter("tracking.stereo_vo.max_vertical_disparity_px", tracking_stereo_vo_max_vertical_disparity_px_);
    node->declare_parameter<int>("tracking.stereo_vo.min_correspondences", 20);
    node->get_parameter("tracking.stereo_vo.min_correspondences", tracking_stereo_vo_min_correspondences_);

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
