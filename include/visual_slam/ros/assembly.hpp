#pragma once

#include <memory>

#include <rclcpp/rclcpp.hpp>

#include "visual_slam/core/interfaces/feature_extractor.hpp"
#include "visual_slam/core/interfaces/local_refiner.hpp"
#include "visual_slam/core/interfaces/map_store.hpp"
#include "visual_slam/core/interfaces/stereo_triangulator.hpp"
#include "visual_slam/modules/features/dense_stereo_mapper.hpp"

namespace visual_slam
{

/** The concrete module set behind the pipeline's swap points. */
struct SlamComponents
{
  std::unique_ptr<tracking::IFeatureExtractor> feature_extractor;
  std::unique_ptr<tracking::IStereoTriangulator> stereo_triangulator;
  std::unique_ptr<tracking::DenseStereoMapper> dense_stereo_mapper;
  std::unique_ptr<map::IMapStore> map_store;
  std::unique_ptr<map::ILocalRefinerFactory> local_refiner_factory;
};

/**
 * The only place that names concrete implementations (ORB, BF stereo
 * matching, in-memory store, Submap BA). Swapping a module = changing its
 * one line here plus adding the implementation and its params loader.
 */
SlamComponents assembleSlamComponents(rclcpp::Node & node);

}  // namespace visual_slam
