#include "visual_slam/backend/dense_map.hpp"

#include <algorithm>
#include <cmath>
#include <unordered_set>

#include <opencv2/calib3d.hpp>
#include <rclcpp/logging.hpp>

namespace visual_slam
{

namespace
{

/** Keeps one point per voxel. */
class VoxelFilter
{
public:
  explicit VoxelFilter(double voxel_size_m)
  : inverse_size_(static_cast<float>(1.0 / std::max(0.01, voxel_size_m)))
  {}

  bool insert(const Eigen::Vector3f & position)
  {
    constexpr int kAxisBits = 21;
    constexpr int64_t kAxisMask = (1LL << kAxisBits) - 1;
    int64_t key = 0;
    for(int axis = 0; axis < 3; ++axis)
    {
      key = (key << kAxisBits) | (static_cast<int64_t>(std::floor(position[axis] * inverse_size_)) & kAxisMask);
    }
    return occupied_.insert(key).second;
  }

private:
  float inverse_size_;
  std::unordered_set<int64_t> occupied_;
};

cv::Mat computeDisparity(const cv::Mat & left, const cv::Mat & right)
{
  constexpr int kBlockSize = 5;
  constexpr int kArea = kBlockSize * kBlockSize;
  const int num_disparities = std::clamp((left.cols - 1) / 16 * 16, 16, 256);
  cv::Mat disparity;
  cv::StereoSGBM::create(0, num_disparities, kBlockSize, 8 * kArea, 32 * kArea, 1, 31, 10, 100, 2, cv::StereoSGBM::MODE_SGBM_3WAY)
      ->compute(left, right, disparity);
  return disparity;
}

}  // namespace

DenseMap::DenseMap(const Params & params)
: params_(params)
{}

bool DenseMap::enabled() const
{
  return params_.enabled;
}

void DenseMap::addKeyframe(size_t keyframe_id, const StereoFrame & frame, const CameraRig & rig)
{
  if(!params_.enabled)
  {
    return;
  }
  std::vector<ColorPoint> points;
  for(size_t i = 0; i < frame.views.size(); ++i)
  {
    addView(frame.views[i], rig[i], points);
  }
  clouds_.emplace_back(keyframe_id, std::move(points));
}

void DenseMap::addView(const StereoView & view, const RigCamera & camera, std::vector<ColorPoint> & points) const
{
  if(!camera.stereo.valid() || view.left_gray.size() != view.right_gray.size())
  {
    return;
  }
  cv::Mat disparity;
  try
  {
    disparity = computeDisparity(view.left_gray, view.right_gray);
  }
  catch(const cv::Exception & error)
  {
    RCLCPP_WARN(rclcpp::get_logger("visual_slam.dense_map"), "Dense stereo matching failed: %s", error.what());
    return;
  }

  const Eigen::Isometry3d body_from_camera = camera.from_body.inverse();
  const size_t limit = points.size() + params_.max_points_per_keyframe;
  VoxelFilter voxels(params_.voxel_size_m);
  for(int v = 0; v < disparity.rows; ++v)
  {
    for(int u = 0; u < disparity.cols && points.size() < limit; ++u)
    {
      const double disparity_px = disparity.at<int16_t>(v, u) / 16.0;
      const auto position = disparity_px > 0.0 ? camera.stereo.triangulate(u, v, u - disparity_px) : std::nullopt;
      if(position && position->x() >= params_.min_depth_m && position->x() <= params_.max_depth_m && voxels.insert(position->cast<float>()))
      {
        const cv::Vec3b & color = view.left_bgr.at<cv::Vec3b>(v, u);
        points.push_back({(body_from_camera * *position).cast<float>(), color[2], color[1], color[0]});
      }
    }
  }
}

std::vector<ColorPoint> DenseMap::worldPoints(const MapStore & map) const
{
  VoxelFilter voxels(params_.voxel_size_m);
  std::vector<ColorPoint> world_points;
  for(auto cloud = clouds_.rbegin(); cloud != clouds_.rend(); ++cloud)
  {
    const auto pose = map.keyframePose(cloud->first);
    if(!pose)
    {
      continue;
    }
    const Eigen::Isometry3f cam_to_world = pose->cast<float>();
    for(ColorPoint point : cloud->second)
    {
      point.position = cam_to_world * point.position;
      if(voxels.insert(point.position))
      {
        world_points.push_back(point);
      }
    }
  }
  return world_points;
}

}  // namespace visual_slam
