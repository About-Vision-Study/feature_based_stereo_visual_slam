#pragma once

#include <string>
#include <vector>

#include <rclcpp/rclcpp.hpp>

#include "visual_slam/backend/dense_map.hpp"
#include "visual_slam/backend/local_mapping.hpp"
#include "visual_slam/backend/pnp_loop_detector.hpp"
#include "visual_slam/frontend/bf_stereo_triangulator.hpp"
#include "visual_slam/frontend/orb_extractor.hpp"
#include "visual_slam/frontend/stereo_rectifier.hpp"
#include "visual_slam/frontend/tracking_frontend.hpp"
#include "visual_slam/frontend/vio_estimator.hpp"
#include "visual_slam/optimization/ceres_pose_graph.hpp"
#include "visual_slam/optimization/ceres_vio_optimizer.hpp"

namespace visual_slam
{

/** Topics, calibration and mounting of one stereo pair. */
struct StereoPairParams
{
  std::string left_cam_topic;
  std::string right_cam_topic;
  StereoRectifier::Params rectifier;
  /** Rotation (row-major) and position of the left rectified camera (x right, y down, z forward) in the IMU frame. */
  std::vector<double> imu_from_camera_rotation{0.0, 0.0, 1.0, -1.0, 0.0, 0.0, 0.0, -1.0, 0.0};
  std::vector<double> imu_from_camera_translation{0.0, 0.0, 0.0};
};

/** Every ROS parameter of the node, grouped by the module that owns it. Defaults live in each module's Params struct. */
struct NodeParams
{
  bool debug_mode{true};
  /** The first pair defines the body frame; more come from input.extra_pairs. */
  std::vector<StereoPairParams> pairs;
  /** Evaluation-only ground truth; empty disables. */
  std::string gps_fix_topic{"/kitti/oxts/gps/fix"};
  /** Required: angular velocity and specific force. Its orientation, if any, only aligns the ground truth. */
  std::string imu_topic{"/kitti/oxts/imu"};

  OrbExtractor::Params orb;
  BfStereoTriangulator::Params stereo;
  VioEstimator::Params vio;
  CeresVioOptimizer::Params optimizer;
  TrackingFrontend::Params frontend;
  CeresPoseGraph::Params pose_graph;
  PnpLoopDetector::Params loop;
  DenseMap::Params dense_map;
};

NodeParams loadParams(rclcpp::Node & node);

}  // namespace visual_slam
