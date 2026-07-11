#include "visual_slam/ros/assembly.hpp"

#include "visual_slam/modules/features/bf_stereo_triangulator.hpp"
#include "visual_slam/modules/features/orb_extractor.hpp"
#include "visual_slam/modules/map/inmemory_map_store.hpp"
#include "visual_slam/modules/refine/submap.hpp"
#include "visual_slam/ros/params/feature_params.hpp"
#include "visual_slam/ros/params/submap_params.hpp"

namespace visual_slam
{

SlamComponents assembleSlamComponents(rclcpp::Node & node)
{
  const params::FeatureParams feature_params = params::loadFeatureParams(node);

  SlamComponents components;
  components.feature_extractor = std::make_unique<tracking::OrbExtractor>(
    feature_params.min_feature_count, feature_params.orb);
  components.stereo_triangulator =
    std::make_unique<tracking::BfStereoTriangulator>();
  components.dense_stereo_mapper =
    std::make_unique<tracking::DenseStereoMapper>();
  components.map_store = std::make_unique<map::InMemoryMapStore>();
  components.local_refiner_factory =
    std::make_unique<map::SubmapRefinerFactory>(params::loadSubmapParams(node));
  return components;
}

}  // namespace visual_slam
