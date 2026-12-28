#include "visual_slam/core/pnp.hpp"

#include <opencv2/calib3d.hpp>
#include <opencv2/core/eigen.hpp>

namespace visual_slam
{

std::optional<PnpResult> solvePnp(const std::vector<Eigen::Vector3d> & points, const std::vector<cv::Point2f> & pixels, const PinholeCamera & camera,
                                  const PnpOptions & options)
{
  const size_t min_inliers = std::max<size_t>(4, options.min_inliers);
  if(points.size() < min_inliers || points.size() != pixels.size())
  {
    return std::nullopt;
  }

  std::vector<cv::Point3f> object_points;
  object_points.reserve(points.size());
  for(const auto & point : points)
  {
    object_points.emplace_back(static_cast<float>(point.x()), static_cast<float>(point.y()), static_cast<float>(point.z()));
  }

  PnpResult result;
  cv::Mat rvec;
  cv::Mat tvec;
  try
  {
    const bool ok = cv::solvePnPRansac(object_points, pixels, camera.matrix(), cv::noArray(), rvec, tvec, false, options.iterations,
                                       static_cast<float>(options.reprojection_px), 0.99, result.inliers, cv::SOLVEPNP_EPNP);
    if(!ok || result.inliers.size() < min_inliers || result.inliers.size() < options.min_inlier_ratio * static_cast<double>(points.size()))
    {
      return std::nullopt;
    }
    if(options.refine)
    {
      std::vector<cv::Point3f> inlier_points;
      std::vector<cv::Point2f> inlier_pixels;
      for(const int index : result.inliers)
      {
        inlier_points.push_back(object_points[static_cast<size_t>(index)]);
        inlier_pixels.push_back(pixels[static_cast<size_t>(index)]);
      }
      cv::solvePnPRefineLM(inlier_points, inlier_pixels, camera.matrix(), cv::noArray(), rvec, tvec);
    }
  }
  catch(const cv::Exception &)
  {
    return std::nullopt;
  }

  cv::Mat rotation_cv;
  cv::Rodrigues(rvec, rotation_cv);
  Eigen::Matrix3d rotation;
  Eigen::Vector3d translation;
  cv::cv2eigen(rotation_cv, rotation);
  cv::cv2eigen(tvec, translation);
  Eigen::Isometry3d world_to_optical = Eigen::Isometry3d::Identity();
  world_to_optical.linear() = rotation;
  world_to_optical.translation() = translation;
  result.world_to_cam = opticalInBody() * world_to_optical;
  if(!isFinite(result.world_to_cam))
  {
    return std::nullopt;
  }
  return result;
}

}  // namespace visual_slam
