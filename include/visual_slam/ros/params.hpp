#pragma once

#include <string>

#include <rclcpp/rclcpp.hpp>

#include "visual_slam/backend/dense_map.hpp"
#include "visual_slam/backend/local_bundle_adjustment.hpp"
#include "visual_slam/backend/local_mapping.hpp"
#include "visual_slam/backend/pnp_loop_detector.hpp"
#include "visual_slam/backend/submap.hpp"
#include "visual_slam/frontend/bf_stereo_triangulator.hpp"
#include "visual_slam/frontend/orb_extractor.hpp"
#include "visual_slam/frontend/pose_tracker.hpp"
#include "visual_slam/frontend/stereo_rectifier.hpp"
#include "visual_slam/frontend/tracking_frontend.hpp"
#include "visual_slam/optimization/ceres_pose_graph.hpp"

namespace visual_slam
{

/** Every ROS parameter of the node, grouped by the module that owns it. Defaults live in each module's Params struct. */
struct NodeParams
{
  bool debug_mode{true};
  std::string left_cam_topic{"/kitti/camera/color/left/image_raw"};
  std::string right_cam_topic{"/kitti/camera/color/right/image_raw"};
  /** Evaluation-only ground truth; empty disables. */
  std::string gps_fix_topic{"/kitti/oxts/gps/fix"};
  /** Absolute-orientation IMU: ground-truth heading and optional tracking prior; empty disables. */
  std::string imu_topic{"/kitti/oxts/imu"};

  StereoRectifier::Params rectifier;
  OrbExtractor::Params orb;
  BfStereoTriangulator::Params stereo;
  PoseTracker::Params tracker;
  TrackingFrontend::Params frontend;
  Submap::Params submap;
  LocalBundleAdjustment::Params local_ba;
  CeresPoseGraph::Params pose_graph;
  PnpLoopDetector::Params loop;
  LocalMapping::Params mapping;
  DenseMap::Params dense_map;
};

NodeParams loadParams(rclcpp::Node & node);

}  // namespace visual_slam
