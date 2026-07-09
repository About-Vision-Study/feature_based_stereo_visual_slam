#pragma once

#include <rclcpp/rclcpp.hpp>
#include <rmw/types.h>

#include <string>
#include <vector>

#include "visual_slam/camera/stereo_rectifier.hpp"
#include "visual_slam/map/global_graph.hpp"
#include "visual_slam/map/keyframe.hpp"
#include "visual_slam/map/local_mapping.hpp"
#include "visual_slam/map/submap.hpp"
#include "visual_slam/tracking/feature.hpp"
#include "visual_slam/tracking/pose_optimization.hpp"
#include "visual_slam/tracking/tracking_frontend.hpp"

class ParamServer
{
public:
  bool debug_mode_{true};
  std::string history_policy_;
  std::string reliability_policy_;

  std::string input_left_cam_topic_;
  std::string input_right_cam_topic_;

  std::string output_odometry_topic_;
  std::string output_map_points_topic_;
  std::string output_global_map_points_topic_;
  std::string output_keyframe_poses_topic_;
  /** Pose-graph nodes+edges as an RViz MarkerArray; empty string disables publishing */
  std::string output_graph_markers_topic_;
  /** Accumulated per-keyframe dense SGBM global map cloud; empty string disables publishing */
  std::string output_dense_map_points_topic_;
  bool dense_map_enabled_{true};
  int dense_map_max_points_per_keyframe_{20000};
  double dense_map_min_depth_m_{0.5};
  double dense_map_max_depth_m_{25.0};
  int dense_map_publish_every_n_keyframes_{3};
  double dense_map_voxel_size_m_{0.15};
  /** BGR image with ORB keypoints drawn; empty string disables publishing */
  std::string output_orb_debug_image_topic_;
  /** Left image overlay with detected 2D features and projected 3D map points; empty string disables publishing */
  std::string output_projection_debug_image_topic_;

  int keyframe_min_tracked_correspondences_{20};
  int keyframe_min_visible_map_points_{20};
  int keyframe_min_new_map_points_{30};
  double keyframe_view_change_deg_{12.0};
  double keyframe_min_feature_overlap_ratio_{0.35};
  int submap_window_size_{10};
  int submap_max_pending_keyframes_{1};
  bool submap_ba_enabled_{true};
  int submap_ba_min_observations_{2};
  int submap_ba_min_landmarks_{6};
  int submap_ba_min_active_poses_{2};
  int submap_ba_max_descriptor_distance_{64};
  double submap_ba_descriptor_ratio_{0.8};
  double submap_ba_reprojection_gate_px_{30.0};
  double submap_ba_reprojection_sigma_px_{2.0};
  double submap_ba_huber_k_{4.0};
  int submap_ba_max_iterations_{30};
  double submap_ba_lambda_initial_{1e-3};
  double submap_ba_anchor_sigma_{1e-6};
  bool submap_ba_optimize_landmarks_{true};
  double submap_ba_max_optimized_landmark_depth_m_{50.0};
  double submap_ba_landmark_prior_sigma_m_{0.5};
  double submap_ba_outlier_chi2_threshold_{5.991};
  double submap_window_hysteresis_margin_{1.0};
  double submap_merge_distance_m_{0.20};
  int submap_merge_max_descriptor_distance_{32};
  bool global_graph_enabled_{true};
  double global_graph_odometry_translation_sigma_m_{0.05};
  double global_graph_odometry_rotation_sigma_deg_{1.0};
  double global_graph_projection_sigma_px_{2.0};
  double global_graph_huber_k_{4.0};
  double global_graph_prior_sigma_{1e-6};
  int global_graph_update_every_n_keyframes_{1};
  int tracking_min_feature_count_{120};
  int tracking_orb_n_features_{0};
  double tracking_orb_scale_factor_{1.2};
  int tracking_orb_n_levels_{8};
  int tracking_orb_edge_threshold_{31};
  int tracking_orb_first_level_{0};
  int tracking_orb_wta_k_{2};
  int tracking_orb_score_type_{0};
  int tracking_orb_patch_size_{31};
  int tracking_orb_fast_threshold_{20};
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

  int tracking_stereo_vo_min_correspondences_{20};
  bool coarse_tracking_enabled_{true};
  bool motion_prediction_enabled_{true};
  double motion_prediction_dt_s_{1.0 / 30.0};
  double motion_prediction_max_translation_m_{2.0};
  double motion_prediction_max_rotation_deg_{20.0};
  double coarse_tracking_spatial_gate_m_{1.0};
  int coarse_tracking_max_descriptor_distance_{80};
  double coarse_tracking_descriptor_ratio_{0.85};
  int coarse_tracking_minimum_correspondences_{20};
  int coarse_tracking_minimum_inliers_{15};
  double coarse_tracking_minimum_inlier_ratio_{0.4};
  double coarse_tracking_inlier_residual_m_{0.5};
  double coarse_tracking_maximum_mean_residual_m_{1.0};
  double coarse_tracking_maximum_translation_increment_m_{5.0};
  double coarse_tracking_maximum_rotation_increment_deg_{45.0};
  double coarse_tracking_noise_sigma_m_{0.1};
  double coarse_tracking_huber_k_{1.0};
  int coarse_tracking_max_iterations_{30};

  int stereo_sync_queue_size_{30};
  int stereo_min_matches_{40};
  int stereo_min_initial_map_points_{15};
  double stereo_max_vertical_disparity_px_{3.0};
  int stereo_max_descriptor_distance_{80};
  bool stereo_cross_check_{true};
  /** Triangulated 3D in left camera frame; use with rectified images + matching projection parameters. */
  double stereo_init_min_depth_m_{0.3};
  double stereo_init_max_depth_m_{150.0};
  /** After depth clip: keep z in [median/ratio, median*ratio] (0 = disable). Cuts bad stereo matches. */
  double stereo_init_median_span_ratio_{6.0};
  /** Assumed stereo disparity matching noise, used by the depth-uncertainty gate. */
  double stereo_disparity_sigma_px_{1.0};
  /** Reject stereo points whose relative depth stddev sigma_z/z exceeds this (0 = disable). */
  double stereo_max_depth_uncertainty_ratio_{0.0};

  explicit ParamServer(rclcpp::Node * node)
  {
    node->declare_parameter<bool>("debug_mode", true);
    node->get_parameter("debug_mode", debug_mode_);

    node->declare_parameter<std::string>("qos.history_policy", "history_keep_last");
    node->get_parameter("qos.history_policy", history_policy_);
    node->declare_parameter<std::string>("qos.reliability_policy", "reliability_best_effort");
    node->get_parameter("qos.reliability_policy", reliability_policy_);

    node->declare_parameter<std::string>(
      "input.left_cam_topic",
      "/kitti/camera/color/left/image_rect_color");
    node->get_parameter("input.left_cam_topic", input_left_cam_topic_);
    node->declare_parameter<std::string>(
      "input.right_cam_topic",
      "/kitti/camera/color/right/image_rect_color");
    node->get_parameter("input.right_cam_topic", input_right_cam_topic_);

    node->declare_parameter<std::string>("output.odometry_topic", "/visual_slam/odometry");
    node->get_parameter("output.odometry_topic", output_odometry_topic_);
    node->declare_parameter<std::string>(
      "output.map_points_topic",
      "/visual_slam/debug/map_points");
    node->get_parameter("output.map_points_topic", output_map_points_topic_);
    node->declare_parameter<std::string>(
      "output.global_map_points_topic", "/visual_slam/debug/global_map_points");
    node->get_parameter(
      "output.global_map_points_topic", output_global_map_points_topic_);
    node->declare_parameter<std::string>(
      "output.keyframe_poses_topic", "/visual_slam/debug/keyframe_poses");
    node->get_parameter("output.keyframe_poses_topic", output_keyframe_poses_topic_);
    node->declare_parameter<std::string>(
      "output.graph_markers_topic", "/visual_slam/global_graph/markers");
    node->get_parameter("output.graph_markers_topic", output_graph_markers_topic_);
    node->declare_parameter<std::string>(
      "output.dense_map_points_topic", "/visual_slam/global_map/dense_points");
    node->get_parameter("output.dense_map_points_topic", output_dense_map_points_topic_);

    node->declare_parameter<bool>("dense_map.enabled", true);
    node->get_parameter("dense_map.enabled", dense_map_enabled_);
    node->declare_parameter<int>("dense_map.max_points_per_keyframe", 20000);
    node->get_parameter(
      "dense_map.max_points_per_keyframe", dense_map_max_points_per_keyframe_);
    node->declare_parameter<double>("dense_map.min_depth_m", 0.5);
    node->get_parameter("dense_map.min_depth_m", dense_map_min_depth_m_);
    node->declare_parameter<double>("dense_map.max_depth_m", 25.0);
    node->get_parameter("dense_map.max_depth_m", dense_map_max_depth_m_);
    node->declare_parameter<int>("dense_map.publish_every_n_keyframes", 3);
    node->get_parameter(
      "dense_map.publish_every_n_keyframes",
      dense_map_publish_every_n_keyframes_);
    node->declare_parameter<double>("dense_map.voxel_size_m", 0.15);
    node->get_parameter("dense_map.voxel_size_m", dense_map_voxel_size_m_);

    node->declare_parameter<std::string>(
      "output.orb_debug_image_topic",
      "/visual_slam/debug/orb_overlay");
    node->get_parameter("output.orb_debug_image_topic", output_orb_debug_image_topic_);
    node->declare_parameter<std::string>(
      "output.projection_debug_image_topic", "/visual_slam/debug/projection_overlay");
    node->get_parameter(
      "output.projection_debug_image_topic",
      output_projection_debug_image_topic_);

    node->declare_parameter<int>("keyframe.min_tracked_correspondences", 20);
    node->get_parameter(
      "keyframe.min_tracked_correspondences",
      keyframe_min_tracked_correspondences_);
    node->declare_parameter<int>("keyframe.min_visible_map_points", 20);
    node->get_parameter(
      "keyframe.min_visible_map_points",
      keyframe_min_visible_map_points_);
    node->declare_parameter<int>("keyframe.min_new_map_points", 30);
    node->get_parameter("keyframe.min_new_map_points", keyframe_min_new_map_points_);
    node->declare_parameter<double>("keyframe.view_change_deg", 12.0);
    node->get_parameter("keyframe.view_change_deg", keyframe_view_change_deg_);
    node->declare_parameter<double>("keyframe.min_feature_overlap_ratio", 0.35);
    node->get_parameter(
      "keyframe.min_feature_overlap_ratio",
      keyframe_min_feature_overlap_ratio_);

    node->declare_parameter<int>("submapping.window_size", 10);
    node->get_parameter("submapping.window_size", submap_window_size_);
    node->declare_parameter<int>("submapping.max_pending_keyframes", 1);
    node->get_parameter("submapping.max_pending_keyframes", submap_max_pending_keyframes_);
    node->declare_parameter<bool>("submapping.ba.enabled", true);
    node->get_parameter("submapping.ba.enabled", submap_ba_enabled_);
    node->declare_parameter<int>("submapping.ba.min_observations", 2);
    node->get_parameter("submapping.ba.min_observations", submap_ba_min_observations_);
    node->declare_parameter<int>("submapping.ba.min_landmarks", 6);
    node->get_parameter("submapping.ba.min_landmarks", submap_ba_min_landmarks_);
    node->declare_parameter<int>("submapping.ba.min_active_poses", 2);
    node->get_parameter("submapping.ba.min_active_poses", submap_ba_min_active_poses_);
    node->declare_parameter<int>("submapping.ba.max_descriptor_distance", 64);
    node->get_parameter(
      "submapping.ba.max_descriptor_distance",
      submap_ba_max_descriptor_distance_);
    node->declare_parameter<double>("submapping.ba.descriptor_ratio", 0.8);
    node->get_parameter("submapping.ba.descriptor_ratio", submap_ba_descriptor_ratio_);
    node->declare_parameter<double>("submapping.ba.reprojection_gate_px", 30.0);
    node->get_parameter(
      "submapping.ba.reprojection_gate_px",
      submap_ba_reprojection_gate_px_);
    node->declare_parameter<double>("submapping.ba.reprojection_sigma_px", 2.0);
    node->get_parameter(
      "submapping.ba.reprojection_sigma_px",
      submap_ba_reprojection_sigma_px_);
    node->declare_parameter<double>("submapping.ba.huber_k", 4.0);
    node->get_parameter("submapping.ba.huber_k", submap_ba_huber_k_);
    node->declare_parameter<int>("submapping.ba.max_iterations", 30);
    node->get_parameter("submapping.ba.max_iterations", submap_ba_max_iterations_);
    node->declare_parameter<double>("submapping.ba.lambda_initial", 1e-3);
    node->get_parameter("submapping.ba.lambda_initial", submap_ba_lambda_initial_);
    node->declare_parameter<double>("submapping.ba.anchor_sigma", 1e-6);
    node->get_parameter("submapping.ba.anchor_sigma", submap_ba_anchor_sigma_);
    node->declare_parameter<bool>("submapping.ba.optimize_landmarks", true);
    node->get_parameter(
      "submapping.ba.optimize_landmarks", submap_ba_optimize_landmarks_);
    node->declare_parameter<double>(
      "submapping.ba.max_optimized_landmark_depth_m", 50.0);
    node->get_parameter(
      "submapping.ba.max_optimized_landmark_depth_m",
      submap_ba_max_optimized_landmark_depth_m_);
    node->declare_parameter<double>("submapping.ba.landmark_prior_sigma_m", 0.5);
    node->get_parameter(
      "submapping.ba.landmark_prior_sigma_m",
      submap_ba_landmark_prior_sigma_m_);
    node->declare_parameter<double>("submapping.ba.outlier_chi2_threshold", 5.991);
    node->get_parameter(
      "submapping.ba.outlier_chi2_threshold",
      submap_ba_outlier_chi2_threshold_);
    node->declare_parameter<double>("submapping.window_hysteresis_margin", 1.0);
    node->get_parameter(
      "submapping.window_hysteresis_margin",
      submap_window_hysteresis_margin_);
    node->declare_parameter<double>("submapping.merge.distance_m", 0.20);
    node->get_parameter("submapping.merge.distance_m", submap_merge_distance_m_);
    node->declare_parameter<int>("submapping.merge.max_descriptor_distance", 32);
    node->get_parameter(
      "submapping.merge.max_descriptor_distance",
      submap_merge_max_descriptor_distance_);

    node->declare_parameter<bool>("global_graph.enabled", true);
    node->get_parameter("global_graph.enabled", global_graph_enabled_);
    node->declare_parameter<double>("global_graph.odometry_translation_sigma_m", 0.05);
    node->get_parameter(
      "global_graph.odometry_translation_sigma_m",
      global_graph_odometry_translation_sigma_m_);
    node->declare_parameter<double>("global_graph.odometry_rotation_sigma_deg", 1.0);
    node->get_parameter(
      "global_graph.odometry_rotation_sigma_deg",
      global_graph_odometry_rotation_sigma_deg_);
    node->declare_parameter<double>("global_graph.projection_sigma_px", 2.0);
    node->get_parameter(
      "global_graph.projection_sigma_px", global_graph_projection_sigma_px_);
    node->declare_parameter<double>("global_graph.huber_k", 4.0);
    node->get_parameter("global_graph.huber_k", global_graph_huber_k_);
    node->declare_parameter<double>("global_graph.prior_sigma", 1e-6);
    node->get_parameter("global_graph.prior_sigma", global_graph_prior_sigma_);
    node->declare_parameter<int>("global_graph.update_every_n_keyframes", 1);
    node->get_parameter(
      "global_graph.update_every_n_keyframes",
      global_graph_update_every_n_keyframes_);

    node->declare_parameter<int>("tracking.stereo.sync_queue_size", 30);
    node->get_parameter("tracking.stereo.sync_queue_size", stereo_sync_queue_size_);
    node->declare_parameter<int>("tracking.stereo.min_matches", 40);
    node->get_parameter("tracking.stereo.min_matches", stereo_min_matches_);
    node->declare_parameter<int>("tracking.stereo.min_initial_map_points", 15);
    node->get_parameter("tracking.stereo.min_initial_map_points", stereo_min_initial_map_points_);
    node->declare_parameter<double>("tracking.stereo.max_vertical_disparity_px", 3.0);
    node->get_parameter(
      "tracking.stereo.max_vertical_disparity_px",
      stereo_max_vertical_disparity_px_);
    node->declare_parameter<int>("tracking.stereo.max_descriptor_distance", 80);
    node->get_parameter("tracking.stereo.max_descriptor_distance", stereo_max_descriptor_distance_);
    node->declare_parameter<bool>("tracking.stereo.cross_check", true);
    node->get_parameter("tracking.stereo.cross_check", stereo_cross_check_);

    node->declare_parameter<double>("tracking.stereo.init.min_depth_m", 0.3);
    node->get_parameter("tracking.stereo.init.min_depth_m", stereo_init_min_depth_m_);
    node->declare_parameter<double>("tracking.stereo.init.max_depth_m", 150.0);
    node->get_parameter("tracking.stereo.init.max_depth_m", stereo_init_max_depth_m_);
    node->declare_parameter<double>("tracking.stereo.init.median_span_ratio", 6.0);
    node->get_parameter("tracking.stereo.init.median_span_ratio", stereo_init_median_span_ratio_);
    node->declare_parameter<double>("tracking.stereo.disparity_sigma_px", 1.0);
    node->get_parameter("tracking.stereo.disparity_sigma_px", stereo_disparity_sigma_px_);
    node->declare_parameter<double>("tracking.stereo.max_depth_uncertainty_ratio", 0.0);
    node->get_parameter(
      "tracking.stereo.max_depth_uncertainty_ratio",
      stereo_max_depth_uncertainty_ratio_);
    if (stereo_init_min_depth_m_ < 1e-6) {
      stereo_init_min_depth_m_ = 0.3;
    }
    if (stereo_init_max_depth_m_ <= stereo_init_min_depth_m_) {
      stereo_init_max_depth_m_ = stereo_init_min_depth_m_ + 1.0;
    }

    node->declare_parameter<int>("tracking.min_feature_count", 120);
    node->get_parameter("tracking.min_feature_count", tracking_min_feature_count_);
    node->declare_parameter<int>("tracking.orb.n_features", 0);
    node->get_parameter("tracking.orb.n_features", tracking_orb_n_features_);
    node->declare_parameter<double>("tracking.orb.scale_factor", 1.2);
    node->get_parameter("tracking.orb.scale_factor", tracking_orb_scale_factor_);
    node->declare_parameter<int>("tracking.orb.n_levels", 8);
    node->get_parameter("tracking.orb.n_levels", tracking_orb_n_levels_);
    node->declare_parameter<int>("tracking.orb.edge_threshold", 31);
    node->get_parameter("tracking.orb.edge_threshold", tracking_orb_edge_threshold_);
    node->declare_parameter<int>("tracking.orb.first_level", 0);
    node->get_parameter("tracking.orb.first_level", tracking_orb_first_level_);
    node->declare_parameter<int>("tracking.orb.wta_k", 2);
    node->get_parameter("tracking.orb.wta_k", tracking_orb_wta_k_);
    node->declare_parameter<int>("tracking.orb.score_type", 0);
    node->get_parameter("tracking.orb.score_type", tracking_orb_score_type_);
    node->declare_parameter<int>("tracking.orb.patch_size", 31);
    node->get_parameter("tracking.orb.patch_size", tracking_orb_patch_size_);
    node->declare_parameter<int>("tracking.orb.fast_threshold", 20);
    node->get_parameter("tracking.orb.fast_threshold", tracking_orb_fast_threshold_);

    node->declare_parameter<bool>("tracking.rectification.enable", false);
    node->get_parameter("tracking.rectification.enable", tracking_rectification_enable_);
    node->declare_parameter<std::vector<double>>(
      "tracking.rectification.left.size",
      std::vector<double>{});
    node->get_parameter("tracking.rectification.left.size", tracking_rectification_left_size_);
    node->declare_parameter<std::vector<double>>(
      "tracking.rectification.left.rect_size",
      std::vector<double>{});
    node->get_parameter(
      "tracking.rectification.left.rect_size",
      tracking_rectification_left_rect_size_);
    node->declare_parameter<std::vector<double>>(
      "tracking.rectification.left.k",
      std::vector<double>{});
    node->get_parameter("tracking.rectification.left.k", tracking_rectification_left_k_);
    node->declare_parameter<std::vector<double>>(
      "tracking.rectification.left.d",
      std::vector<double>{});
    node->get_parameter("tracking.rectification.left.d", tracking_rectification_left_d_);
    node->declare_parameter<std::vector<double>>(
      "tracking.rectification.left.r",
      std::vector<double>{});
    node->get_parameter("tracking.rectification.left.r", tracking_rectification_left_r_);
    node->declare_parameter<std::vector<double>>(
      "tracking.rectification.left.p",
      std::vector<double>{});
    node->get_parameter("tracking.rectification.left.p", tracking_rectification_left_p_);
    node->declare_parameter<std::vector<double>>(
      "tracking.rectification.right.size",
      std::vector<double>{});
    node->get_parameter("tracking.rectification.right.size", tracking_rectification_right_size_);
    node->declare_parameter<std::vector<double>>(
      "tracking.rectification.right.rect_size",
      std::vector<double>{});
    node->get_parameter(
      "tracking.rectification.right.rect_size",
      tracking_rectification_right_rect_size_);
    node->declare_parameter<std::vector<double>>(
      "tracking.rectification.right.k",
      std::vector<double>{});
    node->get_parameter("tracking.rectification.right.k", tracking_rectification_right_k_);
    node->declare_parameter<std::vector<double>>(
      "tracking.rectification.right.d",
      std::vector<double>{});
    node->get_parameter("tracking.rectification.right.d", tracking_rectification_right_d_);
    node->declare_parameter<std::vector<double>>(
      "tracking.rectification.right.r",
      std::vector<double>{});
    node->get_parameter("tracking.rectification.right.r", tracking_rectification_right_r_);
    node->declare_parameter<std::vector<double>>(
      "tracking.rectification.right.p",
      std::vector<double>{});
    node->get_parameter("tracking.rectification.right.p", tracking_rectification_right_p_);

    node->declare_parameter<int>("tracking.stereo_vo.min_correspondences", 20);
    node->get_parameter(
      "tracking.stereo_vo.min_correspondences",
      tracking_stereo_vo_min_correspondences_);

    node->declare_parameter<bool>("tracking.motion_prediction.enabled", true);
    node->get_parameter("tracking.motion_prediction.enabled", motion_prediction_enabled_);
    node->declare_parameter<double>("tracking.motion_prediction.dt_s", 1.0 / 30.0);
    node->get_parameter("tracking.motion_prediction.dt_s", motion_prediction_dt_s_);
    node->declare_parameter<double>("tracking.motion_prediction.max_translation_m", 2.0);
    node->get_parameter(
      "tracking.motion_prediction.max_translation_m",
      motion_prediction_max_translation_m_);
    node->declare_parameter<double>("tracking.motion_prediction.max_rotation_deg", 20.0);
    node->get_parameter(
      "tracking.motion_prediction.max_rotation_deg",
      motion_prediction_max_rotation_deg_);
    if (motion_prediction_dt_s_ < 1e-6) {
      motion_prediction_dt_s_ = 1.0 / 30.0;
    }
    if (motion_prediction_max_translation_m_ < 1e-6) {
      motion_prediction_max_translation_m_ = 2.0;
    }
    if (motion_prediction_max_rotation_deg_ < 1e-6) {
      motion_prediction_max_rotation_deg_ = 20.0;
    }

    node->declare_parameter<bool>("tracking.coarse_tracking.enabled", true);
    node->get_parameter("tracking.coarse_tracking.enabled", coarse_tracking_enabled_);
    node->declare_parameter<double>("tracking.coarse_tracking.spatial_gate_m", 1.0);
    node->get_parameter(
      "tracking.coarse_tracking.spatial_gate_m",
      coarse_tracking_spatial_gate_m_);
    node->declare_parameter<int>("tracking.coarse_tracking.max_descriptor_distance", 80);
    node->get_parameter(
      "tracking.coarse_tracking.max_descriptor_distance",
      coarse_tracking_max_descriptor_distance_);
    node->declare_parameter<double>("tracking.coarse_tracking.descriptor_ratio", 0.85);
    node->get_parameter(
      "tracking.coarse_tracking.descriptor_ratio",
      coarse_tracking_descriptor_ratio_);
    node->declare_parameter<int>("tracking.coarse_tracking.minimum_correspondences", 20);
    node->get_parameter(
      "tracking.coarse_tracking.minimum_correspondences",
      coarse_tracking_minimum_correspondences_);
    node->declare_parameter<int>("tracking.coarse_tracking.minimum_inliers", 15);
    node->get_parameter(
      "tracking.coarse_tracking.minimum_inliers",
      coarse_tracking_minimum_inliers_);
    node->declare_parameter<double>("tracking.coarse_tracking.minimum_inlier_ratio", 0.4);
    node->get_parameter(
      "tracking.coarse_tracking.minimum_inlier_ratio",
      coarse_tracking_minimum_inlier_ratio_);
    node->declare_parameter<double>("tracking.coarse_tracking.inlier_residual_m", 0.5);
    node->get_parameter(
      "tracking.coarse_tracking.inlier_residual_m",
      coarse_tracking_inlier_residual_m_);
    node->declare_parameter<double>("tracking.coarse_tracking.maximum_mean_residual_m", 1.0);
    node->get_parameter(
      "tracking.coarse_tracking.maximum_mean_residual_m",
      coarse_tracking_maximum_mean_residual_m_);
    node->declare_parameter<double>(
      "tracking.coarse_tracking.maximum_translation_increment_m", 5.0);
    node->get_parameter(
      "tracking.coarse_tracking.maximum_translation_increment_m",
      coarse_tracking_maximum_translation_increment_m_);
    node->declare_parameter<double>(
      "tracking.coarse_tracking.maximum_rotation_increment_deg", 45.0);
    node->get_parameter(
      "tracking.coarse_tracking.maximum_rotation_increment_deg",
      coarse_tracking_maximum_rotation_increment_deg_);
    node->declare_parameter<double>("tracking.coarse_tracking.noise_sigma_m", 0.1);
    node->get_parameter(
      "tracking.coarse_tracking.noise_sigma_m",
      coarse_tracking_noise_sigma_m_);
    node->declare_parameter<double>("tracking.coarse_tracking.huber_k", 1.0);
    node->get_parameter("tracking.coarse_tracking.huber_k", coarse_tracking_huber_k_);
    node->declare_parameter<int>("tracking.coarse_tracking.max_iterations", 30);
    node->get_parameter(
      "tracking.coarse_tracking.max_iterations",
      coarse_tracking_max_iterations_);
  }

  // --- Per-component parameter bundles --------------------------------------
  // Each subsystem's config struct is assembled here, next to the raw
  // parameters it comes from, so component constructors stay one-liners.

  visual_slam::camera::StereoRectifier::Params rectifierParams() const
  {
    visual_slam::camera::StereoRectifier::Params params;
    params.enable = tracking_rectification_enable_;
    params.left.raw_size = tracking_rectification_left_size_;
    params.left.rect_size = tracking_rectification_left_rect_size_;
    params.left.k = tracking_rectification_left_k_;
    params.left.d = tracking_rectification_left_d_;
    params.left.r = tracking_rectification_left_r_;
    params.left.p = tracking_rectification_left_p_;
    params.right.raw_size = tracking_rectification_right_size_;
    params.right.rect_size = tracking_rectification_right_rect_size_;
    params.right.k = tracking_rectification_right_k_;
    params.right.d = tracking_rectification_right_d_;
    params.right.r = tracking_rectification_right_r_;
    params.right.p = tracking_rectification_right_p_;
    return params;
  }

  visual_slam::tracking::Feature::OrbParams orbParams() const
  {
    visual_slam::tracking::Feature::OrbParams params;
    params.n_features = tracking_orb_n_features_;
    params.scale_factor = tracking_orb_scale_factor_;
    params.n_levels = tracking_orb_n_levels_;
    params.edge_threshold = tracking_orb_edge_threshold_;
    params.first_level = tracking_orb_first_level_;
    params.wta_k = tracking_orb_wta_k_;
    params.score_type = tracking_orb_score_type_;
    params.patch_size = tracking_orb_patch_size_;
    params.fast_threshold = tracking_orb_fast_threshold_;
    return params;
  }

  visual_slam::map::Submap::Params submapParams() const
  {
    visual_slam::map::Submap::Params params;
    params.window_size = submap_window_size_;
    params.min_observations = submap_ba_min_observations_;
    params.min_landmarks = submap_ba_min_landmarks_;
    params.min_active_poses = submap_ba_min_active_poses_;
    params.max_descriptor_distance = submap_ba_max_descriptor_distance_;
    params.descriptor_ratio = submap_ba_descriptor_ratio_;
    params.reprojection_gate_px = submap_ba_reprojection_gate_px_;
    params.reprojection_sigma_px = submap_ba_reprojection_sigma_px_;
    params.huber_k = submap_ba_huber_k_;
    params.max_iterations = submap_ba_max_iterations_;
    params.lambda_initial = submap_ba_lambda_initial_;
    params.anchor_sigma = submap_ba_anchor_sigma_;
    params.orb_scale_factor = tracking_orb_scale_factor_;
    params.orb_n_levels = tracking_orb_n_levels_;
    params.window_hysteresis_margin = submap_window_hysteresis_margin_;
    params.optimize_landmarks = submap_ba_optimize_landmarks_;
    params.max_optimized_landmark_depth_m =
      submap_ba_max_optimized_landmark_depth_m_;
    params.landmark_prior_sigma_m = submap_ba_landmark_prior_sigma_m_;
    params.outlier_chi2_threshold = submap_ba_outlier_chi2_threshold_;
    return params;
  }

  visual_slam::map::GlobalGraph::Params globalGraphParams() const
  {
    visual_slam::map::GlobalGraph::Params params;
    params.enabled = global_graph_enabled_;
    params.odometry_translation_sigma_m =
      global_graph_odometry_translation_sigma_m_;
    params.odometry_rotation_sigma_deg =
      global_graph_odometry_rotation_sigma_deg_;
    params.projection_sigma_px = global_graph_projection_sigma_px_;
    params.huber_k = global_graph_huber_k_;
    params.prior_sigma = global_graph_prior_sigma_;
    params.update_every_n_keyframes = global_graph_update_every_n_keyframes_;
    return params;
  }

  visual_slam::map::LocalMapping::Params localMappingParams() const
  {
    visual_slam::map::LocalMapping::Params params;
    params.submap = submapParams();
    params.global_graph = globalGraphParams();
    params.ba_enabled = submap_ba_enabled_;
    params.max_pending_keyframes = submap_max_pending_keyframes_;
    params.stereo_max_vertical_disparity_px = stereo_max_vertical_disparity_px_;
    params.stereo_max_descriptor_distance = stereo_max_descriptor_distance_;
    params.stereo_cross_check = stereo_cross_check_;
    params.stereo_min_depth_m = stereo_init_min_depth_m_;
    params.stereo_max_depth_m = stereo_init_max_depth_m_;
    params.stereo_median_span_ratio = stereo_init_median_span_ratio_;
    params.stereo_disparity_sigma_px = stereo_disparity_sigma_px_;
    params.stereo_max_depth_uncertainty_ratio =
      stereo_max_depth_uncertainty_ratio_;
    params.merge_distance_m = submap_merge_distance_m_;
    params.merge_max_descriptor_distance = submap_merge_max_descriptor_distance_;
    params.dense_map_enabled = dense_map_enabled_;
    params.dense_map_max_points_per_keyframe =
      dense_map_max_points_per_keyframe_;
    params.dense_map_min_depth_m = dense_map_min_depth_m_;
    params.dense_map_max_depth_m = dense_map_max_depth_m_;
    params.dense_map_publish_every_n_keyframes =
      dense_map_publish_every_n_keyframes_;
    params.dense_map_voxel_size_m = dense_map_voxel_size_m_;
    return params;
  }

  visual_slam::tracking::PoseOptimization::CoarseTrackingParams
  coarseTrackingParams() const
  {
    visual_slam::tracking::PoseOptimization::CoarseTrackingParams params;
    params.enabled = coarse_tracking_enabled_;
    params.spatial_gate_m = coarse_tracking_spatial_gate_m_;
    params.max_descriptor_distance = coarse_tracking_max_descriptor_distance_;
    params.descriptor_ratio = coarse_tracking_descriptor_ratio_;
    params.minimum_correspondences = coarse_tracking_minimum_correspondences_;
    params.minimum_inliers = coarse_tracking_minimum_inliers_;
    params.minimum_inlier_ratio = coarse_tracking_minimum_inlier_ratio_;
    params.inlier_residual_m = coarse_tracking_inlier_residual_m_;
    params.maximum_mean_residual_m = coarse_tracking_maximum_mean_residual_m_;
    params.maximum_translation_increment_m =
      coarse_tracking_maximum_translation_increment_m_;
    params.maximum_rotation_increment_deg =
      coarse_tracking_maximum_rotation_increment_deg_;
    params.noise_sigma_m = coarse_tracking_noise_sigma_m_;
    params.huber_k = coarse_tracking_huber_k_;
    params.max_iterations = coarse_tracking_max_iterations_;
    return params;
  }

  visual_slam::map::Keyframe::SuccessorParams keyframeSuccessorParams() const
  {
    visual_slam::map::Keyframe::SuccessorParams params;
    params.min_tracked_correspondences = keyframe_min_tracked_correspondences_;
    params.min_visible_map_points = keyframe_min_visible_map_points_;
    params.min_new_map_points = keyframe_min_new_map_points_;
    params.view_change_deg = keyframe_view_change_deg_;
    params.min_feature_overlap_ratio = keyframe_min_feature_overlap_ratio_;
    return params;
  }

  visual_slam::tracking::TrackingFrontend::Params trackingFrontendParams() const
  {
    visual_slam::tracking::TrackingFrontend::Params params;
    params.stereo_max_vertical_disparity_px = stereo_max_vertical_disparity_px_;
    params.stereo_max_descriptor_distance = stereo_max_descriptor_distance_;
    params.stereo_cross_check = stereo_cross_check_;
    params.stereo_min_depth_m = stereo_init_min_depth_m_;
    params.stereo_max_depth_m = stereo_init_max_depth_m_;
    params.motion_prediction_enabled = motion_prediction_enabled_;
    params.motion_prediction_dt_s = motion_prediction_dt_s_;
    params.motion_prediction_max_translation_m =
      motion_prediction_max_translation_m_;
    params.motion_prediction_max_rotation_deg =
      motion_prediction_max_rotation_deg_;
    params.keyframe = keyframeSuccessorParams();
    params.submap = submapParams();
    return params;
  }

  rclcpp::QoS paramQosPolicy(
    const std::string & history_policy, const std::string & reliability_policy) const
  {
    rmw_qos_profile_t qos_profile = rmw_qos_profile_default;

    qos_profile.history = history_policy == "history_keep_all" ? RMW_QOS_POLICY_HISTORY_KEEP_ALL :
      RMW_QOS_POLICY_HISTORY_KEEP_LAST;
    qos_profile.reliability =
      reliability_policy == "reliability_reliable" ? RMW_QOS_POLICY_RELIABILITY_RELIABLE :
      RMW_QOS_POLICY_RELIABILITY_BEST_EFFORT;
    qos_profile.depth = 10;

    return rclcpp::QoS(
      rclcpp::QoSInitialization(
        qos_profile.history,
        qos_profile.depth), qos_profile);
  }
};
