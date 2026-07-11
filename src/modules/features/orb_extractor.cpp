#include "visual_slam/modules/features/orb_extractor.hpp"

#include <algorithm>

#include "visual_slam/modules/features/feature_utils.hpp"

namespace visual_slam::tracking
{

OrbExtractor::OrbExtractor(int min_feature_count, const Params & orb_params)
{
  const int n_features = orb_params.n_features > 0 ?
    orb_params.n_features :
    std::max(1000, min_feature_count * 3);
  const double scale_factor =
    orb_params.scale_factor > 1.0 ? orb_params.scale_factor : 1.2;
  const int n_levels = std::max(1, orb_params.n_levels);
  const int edge_threshold = std::max(0, orb_params.edge_threshold);
  const int first_level = std::max(0, orb_params.first_level);
  const int wta_k =
    orb_params.wta_k == 3 || orb_params.wta_k == 4 ? orb_params.wta_k : 2;
  const int score_type = orb_params.score_type == cv::ORB::FAST_SCORE ?
    cv::ORB::FAST_SCORE :
    cv::ORB::HARRIS_SCORE;
  const int patch_size = std::max(2, orb_params.patch_size);
  const int fast_threshold = std::max(0, orb_params.fast_threshold);

  orb_ = cv::ORB::create(
    n_features, static_cast<float>(scale_factor), n_levels,
    edge_threshold, first_level, wta_k,
    static_cast<cv::ORB::ScoreType>(score_type),
    patch_size, fast_threshold);
}

bool OrbExtractor::extract(
  const sensor_msgs::msg::Image & msg,
  std::vector<cv::KeyPoint> & keypoints,
  cv::Mat & descriptors, cv::Mat & grayscale_8u_out)
{
  keypoints.clear();
  descriptors.release();
  grayscale_8u_out.release();

  cv::Mat gray;
  if (!util::feature::imageToGray8(msg, gray)) {
    return false;
  }

  grayscale_8u_out = gray;
  orb_->detectAndCompute(
    grayscale_8u_out, cv::noArray(), keypoints,
    descriptors);
  return !keypoints.empty() && !descriptors.empty();
}

} // namespace visual_slam::tracking
