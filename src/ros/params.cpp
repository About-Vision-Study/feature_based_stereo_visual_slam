#include "visual_slam/ros/params.hpp"

#include <algorithm>
#include <utility>
#include <vector>

namespace visual_slam
{

namespace
{

/** Declares parameters under one prefix, using the variable's current value as the default. */
class Loader
{
public:
  Loader(rclcpp::Node & node, std::string prefix)
  : node_(node),
    prefix_(std::move(prefix))
  {}

  template <typename T>
  void operator()(const std::string & name, T & value) const
  {
    value = node_.declare_parameter<T>(prefix_ + name, value);
  }

private:
  rclcpp::Node & node_;
  std::string prefix_;
};

void loadCalibration(rclcpp::Node & node, const std::string & prefix, StereoRectifier::CameraCalibration & calibration)
{
  const Loader load(node, prefix);
  load("size", calibration.raw_size);
  load("rect_size", calibration.rect_size);
  load("k", calibration.k);
  load("d", calibration.d);
  load("r", calibration.r);
  load("p", calibration.p);
}

void loadRectification(rclcpp::Node & node, const std::string & prefix, StereoRectifier::Params & rectifier)
{
  Loader(node, prefix)("enable", rectifier.enable);
  loadCalibration(node, prefix + "left.", rectifier.left);
  loadCalibration(node, prefix + "right.", rectifier.right);
}

/** The first stereo pair, then the ones named in input.extra_pairs, each with its own parameter group. */
void loadPairs(rclcpp::Node & node, NodeParams & p)
{
  StereoPairParams first;
  first.left_cam_topic = "/kitti/camera/color/left/image_raw";
  first.right_cam_topic = "/kitti/camera/color/right/image_raw";
  const Loader input(node, "input.");
  input("left_cam_topic", first.left_cam_topic);
  input("right_cam_topic", first.right_cam_topic);
  const Loader imu(node, "imu.");
  imu("camera_rotation", first.imu_from_camera_rotation);
  imu("camera_translation", first.imu_from_camera_translation);
  loadRectification(node, "tracking.rectification.", first.rectifier);
  p.pairs.push_back(first);

  std::vector<std::string> names;
  input("extra_pairs", names);
  for(const auto & name : names)
  {
    const std::string prefix = "extra_pairs." + name + ".";
    const Loader load(node, prefix);
    StereoPairParams pair;
    load("left_cam_topic", pair.left_cam_topic);
    load("right_cam_topic", pair.right_cam_topic);
    load("camera_rotation", pair.imu_from_camera_rotation);
    load("camera_translation", pair.imu_from_camera_translation);
    loadRectification(node, prefix + "rectification.", pair.rectifier);
    p.pairs.push_back(pair);
  }
}

void loadTracking(rclcpp::Node & node, NodeParams & p)
{
  const Loader load(node, "tracking.");
  load("orb.n_features", p.orb.n_features);
  load("orb.scale_factor", p.orb.scale_factor);
  load("orb.n_levels", p.orb.n_levels);
  load("orb.fast_threshold", p.orb.fast_threshold);
  p.frontend.orb_scale_factor = p.orb.scale_factor;

  load("stereo.max_vertical_disparity_px", p.stereo.max_vertical_disparity_px);
  load("stereo.max_descriptor_distance", p.stereo.max_descriptor_distance);
  load("stereo.cross_check", p.stereo.cross_check);
  load("stereo.descriptor_ratio", p.stereo.descriptor_ratio);
  load("stereo.min_depth_m", p.frontend.min_depth_m);
  load("stereo.max_depth_m", p.frontend.max_depth_m);
}

void loadVio(rclcpp::Node & node, NodeParams & p)
{
  const Loader imu(node, "imu.");
  imu("gyro_noise", p.vio.noise.gyro_noise);
  imu("accel_noise", p.vio.noise.accel_noise);
  imu("gyro_bias_rw", p.vio.noise.gyro_bias_rw);
  imu("accel_bias_rw", p.vio.noise.accel_bias_rw);
  imu("gravity", p.vio.gravity_m_s2);

  const Loader load(node, "vio.");
  load("search_radius_px", p.frontend.matching.gate_px);
  load("max_descriptor_distance", p.frontend.matching.max_descriptor_distance);
  load("descriptor_ratio", p.frontend.matching.descriptor_ratio);
  load("window_size", p.vio.window_size);
  load("max_landmarks", p.frontend.max_landmarks);
  load("landmark_cell_px", p.frontend.landmark_cell_px);
  load("pixel_sigma", p.frontend.pixel_sigma);
  load("huber_k", p.optimizer.huber_k);
  load("max_iterations", p.optimizer.max_iterations);
  load("outlier_chi2", p.vio.outlier_chi2);
  load("min_inliers", p.vio.min_inliers);
  load("min_inlier_ratio", p.vio.min_inlier_ratio);
  load("init.velocity_sigma", p.vio.init_velocity_sigma);
  load("init.gyro_bias_sigma", p.vio.init_gyro_bias_sigma);
  load("init.accel_bias_sigma", p.vio.init_accel_bias_sigma);
  load("init.gravity_sigma", p.vio.init_gravity_sigma);
}

void loadKeyframe(rclcpp::Node & node, NodeParams & p)
{
  const Loader load(node, "keyframe.");
  load("min_tracked_points", p.frontend.keyframe.min_tracked_points);
  load("min_tracked_ratio", p.frontend.keyframe.min_tracked_ratio);
  load("min_parallax_px", p.frontend.keyframe.min_parallax_px);
  load("max_interval_s", p.frontend.keyframe.max_interval_s);
  load("start_interval_s", p.frontend.keyframe.start_interval_s);
}

void loadPoseGraph(rclcpp::Node & node, NodeParams & p)
{
  const Loader load(node, "global_graph.");
  load("enabled", p.pose_graph.enabled);
  load("vio_translation_sigma_m", p.pose_graph.vio_translation_sigma_m);
  load("vio_rotation_sigma_deg", p.pose_graph.vio_rotation_sigma_deg);
  load("vio_imu_only_sigma_scale", p.pose_graph.vio_imu_only_sigma_scale);
  load("loop_translation_sigma_m", p.pose_graph.loop_translation_sigma_m);
  load("loop_rotation_sigma_deg", p.pose_graph.loop_rotation_sigma_deg);
  load("loop_huber_k", p.pose_graph.loop_huber_k);
}

void loadLoopClosure(rclcpp::Node & node, NodeParams & p)
{
  const Loader load(node, "loop_closure.");
  load("enabled", p.loop.enabled);
  load("min_keyframe_gap", p.loop.min_keyframe_gap);
  load("search_radius_m", p.loop.search_radius_m);
  load("max_candidates", p.loop.max_candidates);
  load("max_descriptor_distance", p.loop.max_descriptor_distance);
  load("descriptor_ratio", p.loop.descriptor_ratio);
  load("min_matches", p.loop.min_matches);
  load("pnp_reprojection_error_px", p.loop.pnp_reprojection_error_px);
  load("pnp_min_inliers", p.loop.pnp_min_inliers);
  load("pnp_min_inlier_ratio", p.loop.pnp_min_inlier_ratio);
  load("max_correction_m", p.loop.max_correction_m);
  load("max_correction_deg", p.loop.max_correction_deg);
  load("cooldown_keyframes", p.loop.cooldown_keyframes);
  load("appearance.enabled", p.loop.appearance_enabled);
  load("appearance.min_inliers", p.loop.appearance_min_inliers);
  load("appearance.max_distance_from_candidate_m", p.loop.appearance_max_distance_from_candidate_m);
}

}  // namespace

NodeParams loadParams(rclcpp::Node & node)
{
  NodeParams p;
  const Loader load(node, "");
  load("debug_mode", p.debug_mode);
  load("input.gps_fix_topic", p.gps_fix_topic);
  load("input.imu_topic", p.imu_topic);
  load("dense_map.enabled", p.dense_map.enabled);
  loadPairs(node, p);
  loadTracking(node, p);
  loadVio(node, p);
  loadKeyframe(node, p);
  loadPoseGraph(node, p);
  loadLoopClosure(node, p);
  return p;
}

}  // namespace visual_slam
