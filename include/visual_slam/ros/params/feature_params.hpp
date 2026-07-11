#pragma once

#include <rclcpp/rclcpp.hpp>

#include "visual_slam/modules/features/orb_extractor.hpp"
#include "visual_slam/ros/params/declare_util.hpp"

namespace visual_slam::params
{

struct FeatureParams
{
  int min_feature_count{120};
  tracking::OrbExtractor::Params orb;
};

inline FeatureParams loadFeatureParams(rclcpp::Node & node)
{
  FeatureParams p;
  p.min_feature_count = declareAndGet<int>(node, "tracking.min_feature_count", 120);
  p.orb.n_features = declareAndGet<int>(node, "tracking.orb.n_features", 0);
  p.orb.scale_factor = declareAndGet<double>(node, "tracking.orb.scale_factor", 1.2);
  p.orb.n_levels = declareAndGet<int>(node, "tracking.orb.n_levels", 8);
  p.orb.edge_threshold = declareAndGet<int>(node, "tracking.orb.edge_threshold", 31);
  p.orb.first_level = declareAndGet<int>(node, "tracking.orb.first_level", 0);
  p.orb.wta_k = declareAndGet<int>(node, "tracking.orb.wta_k", 2);
  p.orb.score_type = declareAndGet<int>(node, "tracking.orb.score_type", 0);
  p.orb.patch_size = declareAndGet<int>(node, "tracking.orb.patch_size", 31);
  p.orb.fast_threshold = declareAndGet<int>(node, "tracking.orb.fast_threshold", 20);
  return p;
}

}  // namespace visual_slam::params
