#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <optional>
#include <string>
#include <unordered_set>
#include <vector>

#include <Eigen/Dense>
#include <cv_bridge/cv_bridge.h>
#include <gtsam/base/numericalDerivative.h>
#include <gtsam/geometry/Pose3.h>
#include <gtsam/nonlinear/NonlinearFactor.h>
#include <opencv2/core.hpp>
#include <opencv2/features2d.hpp>
#include <opencv2/imgproc.hpp>
#include <rclcpp/logging.hpp>
#include <sensor_msgs/image_encodings.hpp>
#include <sensor_msgs/msg/image.hpp>
#include <tf2/LinearMath/Matrix3x3.h>
#include <tf2/LinearMath/Quaternion.h>

#include "visual_slam/map/keyframe.hpp"
#include "visual_slam/map/types.hpp"

namespace visual_slam::util::feature
{

struct StereoMapPointBinStats
{
  size_t matched{0};
  size_t rejected_descriptor{0};
  size_t rejected_vertical{0};
  size_t rejected_non_positive_disparity{0};
  size_t rejected_invalid_depth{0};
  size_t accepted{0};
};

inline rclcpp::Logger logger()
{
  return rclcpp::get_logger("visual_slam.feature");
}

inline bool imageToGray8(const sensor_msgs::msg::Image & msg, cv::Mat & gray)
{
  cv_bridge::CvImageConstPtr cv_ptr;
  try
  {
    cv_ptr = cv_bridge::toCvCopy(msg);
  }
  catch (const cv_bridge::Exception &)
  {
    return false;
  }

  const cv::Mat & image = cv_ptr->image;
  const std::string encoding = cv_ptr->encoding.empty() ? msg.encoding : cv_ptr->encoding;

  if (image.empty())
  {
    gray.release();
    return false;
  }

  if (sensor_msgs::image_encodings::isMono(encoding))
  {
    if (image.depth() == CV_8U && image.channels() == 1)
    {
      gray = image;
    }
    else if (image.depth() == CV_16U && image.channels() == 1)
    {
      image.convertTo(gray, CV_8UC1, 1.0 / 256.0);
    }
    else
    {
      image.convertTo(gray, CV_8UC1);
    }
    return !gray.empty() && gray.type() == CV_8UC1;
  }

  if (encoding == sensor_msgs::image_encodings::BGR8 || encoding == sensor_msgs::image_encodings::BGR16)
  {
    cv::cvtColor(image, gray, cv::COLOR_BGR2GRAY);
  }
  else if (encoding == sensor_msgs::image_encodings::RGB8 || encoding == sensor_msgs::image_encodings::RGB16)
  {
    cv::cvtColor(image, gray, cv::COLOR_RGB2GRAY);
  }
  else if (encoding == sensor_msgs::image_encodings::BGRA8)
  {
    cv::cvtColor(image, gray, cv::COLOR_BGRA2GRAY);
  }
  else if (encoding == sensor_msgs::image_encodings::RGBA8)
  {
    cv::cvtColor(image, gray, cv::COLOR_RGBA2GRAY);
  }
  else if (image.channels() == 1)
  {
    image.convertTo(gray, CV_8UC1);
  }
  else if (image.channels() == 3)
  {
    cv::cvtColor(image, gray, cv::COLOR_BGR2GRAY);
  }
  else if (image.channels() == 4)
  {
    cv::cvtColor(image, gray, cv::COLOR_BGRA2GRAY);
  }
  else
  {
    gray.release();
    return false;
  }

  if (!gray.empty() && gray.depth() != CV_8U)
  {
    gray.convertTo(gray, CV_8UC1);
  }
  return !gray.empty() && gray.type() == CV_8UC1;
}

inline bool imageToBgr8(const sensor_msgs::msg::Image & msg, cv::Mat & color_bgr)
{
  try
  {
    const cv_bridge::CvImageConstPtr cv_ptr =
      cv_bridge::toCvCopy(msg, sensor_msgs::image_encodings::BGR8);
    if (cv_ptr->image.empty())
    {
      color_bgr.release();
      return false;
    }
    color_bgr = cv_ptr->image;
    return color_bgr.type() == CV_8UC3;
  }
  catch (const cv_bridge::Exception &)
  {
    try
    {
      const cv_bridge::CvImageConstPtr cv_ptr = cv_bridge::toCvCopy(msg);
      if (!cv_ptr->image.empty() && cv_ptr->image.type() == CV_8UC3)
      {
        color_bgr = cv_ptr->image;
        return true;
      }
    }
    catch (const cv_bridge::Exception &)
    {
    }
  }

  color_bgr.release();
  return false;
}

inline bool validProjectionMatrix(const cv::Mat & projection)
{
  return
    !projection.empty() && projection.rows == 3 && projection.cols == 4 &&
    projection.type() == CV_64F;
}

inline Eigen::Vector3d cameraOpticalToMap(const Eigen::Vector3d & point_camera)
{
  return Eigen::Vector3d(point_camera.z(), -point_camera.x(), -point_camera.y());
}

inline std::array<uint8_t, 32> descriptorFromRow(const cv::Mat & descriptors, int row)
{
  std::array<uint8_t, 32> descriptor{};
  if (
    descriptors.empty() || descriptors.type() != CV_8U || row < 0 ||
    row >= descriptors.rows || descriptors.cols < static_cast<int>(descriptor.size()))
  {
    return descriptor;
  }

  const cv::Mat row_mat = descriptors.row(row);
  if (row_mat.isContinuous())
  {
    std::memcpy(descriptor.data(), row_mat.ptr<uint8_t>(0), descriptor.size());
  }
  else
  {
    for (size_t i = 0; i < descriptor.size(); ++i)
    {
      descriptor[i] = descriptors.at<uint8_t>(row, static_cast<int>(i));
    }
  }
  return descriptor;
}

}  // namespace visual_slam::util::feature

namespace visual_slam::util::initialization
{

inline std::vector<map::MapPoint> filterDepthOutliers(
  const std::vector<map::MapPoint> & points, double min_depth_m, double max_depth_m,
  double median_span_ratio)
{
  std::vector<map::MapPoint> depth_filtered;
  depth_filtered.reserve(points.size());
  for (const auto & point : points)
  {
    const double depth = point.position.x();
    if (point.position.allFinite() && depth >= min_depth_m && depth <= max_depth_m)
    {
      depth_filtered.push_back(point);
    }
  }

  if (depth_filtered.empty() || median_span_ratio <= 1.0)
  {
    return depth_filtered;
  }

  std::vector<double> depths;
  depths.reserve(depth_filtered.size());
  for (const auto & point : depth_filtered)
  {
    depths.push_back(point.position.x());
  }
  const auto median_it = depths.begin() + static_cast<long>(depths.size() / 2);
  std::nth_element(depths.begin(), median_it, depths.end());
  const double median_depth = *median_it;
  if (!std::isfinite(median_depth) || median_depth <= 0.0)
  {
    return depth_filtered;
  }

  const double min_median_depth = median_depth / median_span_ratio;
  const double max_median_depth = median_depth * median_span_ratio;
  std::vector<map::MapPoint> median_filtered;
  median_filtered.reserve(depth_filtered.size());
  for (const auto & point : depth_filtered)
  {
    const double depth = point.position.x();
    if (depth >= min_median_depth && depth <= max_median_depth)
    {
      median_filtered.push_back(point);
    }
  }
  return median_filtered;
}

}  // namespace visual_slam::util::initialization

namespace visual_slam::util::pose_optimization
{

inline constexpr double kProjectionGatePx = 50.0;
inline constexpr double kMaxDescriptorDistance = 70.0;
inline constexpr double kDescriptorRatio = 0.85;
inline constexpr int kProjectionDescriptorKnn = 5;
inline constexpr double kGtsamReprojectionSigmaPx = 2.0;
inline constexpr double kGtsamHuberK = 4.0;

struct ProjectionCandidate
{
  size_t map_point_index{0};
  int feature_index{-1};
  int descriptor_distance{0};
  int second_descriptor_distance{std::numeric_limits<int>::max()};
  double reprojection_distance_px{0.0};
};

inline rclcpp::Logger logger()
{
  return rclcpp::get_logger("visual_slam.pose_optimization");
}

inline Eigen::Matrix3d opticalToMapRotation()
{
  Eigen::Matrix3d rotation;
  rotation << 0.0, 0.0, 1.0,
    -1.0, 0.0, 0.0,
    0.0, -1.0, 0.0;
  return rotation;
}

inline Eigen::Vector3d mapToOptical(const Eigen::Vector3d & point_map_frame)
{
  return opticalToMapRotation().transpose() * point_map_frame;
}

inline gtsam::Pose3 eigenIsometryToPose3(const Eigen::Isometry3d & transform)
{
  return gtsam::Pose3(
    gtsam::Rot3(transform.linear()),
    gtsam::Point3(transform.translation()));
}

inline Eigen::Isometry3d pose3ToEigenIsometry(const gtsam::Pose3 & pose)
{
  Eigen::Isometry3d transform = Eigen::Isometry3d::Identity();
  transform.linear() = pose.rotation().matrix();
  transform.translation() = pose.translation();
  return transform;
}

inline gtsam::Pose3 opticalCameraPoseInWorld(const Eigen::Isometry3d & pose_world_to_cam_body)
{
  Eigen::Isometry3d pose_optical_to_body = Eigen::Isometry3d::Identity();
  pose_optical_to_body.linear() = opticalToMapRotation();

  const Eigen::Isometry3d pose_cam_body_to_world = pose_world_to_cam_body.inverse();
  const Eigen::Isometry3d pose_optical_to_world = pose_cam_body_to_world * pose_optical_to_body;
  return eigenIsometryToPose3(pose_optical_to_world);
}

inline Eigen::Isometry3d worldToCameraBodyPoseFromOpticalPoseInWorld(
  const gtsam::Pose3 & pose_optical_to_world)
{
  Eigen::Isometry3d pose_optical_to_body = Eigen::Isometry3d::Identity();
  pose_optical_to_body.linear() = opticalToMapRotation();

  const Eigen::Isometry3d pose_cam_body_to_world =
    pose3ToEigenIsometry(pose_optical_to_world) * pose_optical_to_body.inverse();
  return pose_cam_body_to_world.inverse();
}

inline cv::Mat mapPointDescriptorsMat(const std::vector<map::MapPoint> & map_points)
{
  cv::Mat descriptors(static_cast<int>(map_points.size()), 32, CV_8U);
  for (size_t row = 0; row < map_points.size(); ++row)
  {
    for (size_t col = 0; col < map_points[row].descriptor.size(); ++col)
    {
      descriptors.at<uint8_t>(static_cast<int>(row), static_cast<int>(col)) =
        map_points[row].descriptor[col];
    }
  }
  return descriptors;
}

class FixedLandmarkProjectionFactor : public gtsam::NoiseModelFactor1<gtsam::Pose3>
{
public:
  FixedLandmarkProjectionFactor(
    gtsam::Key pose_key, const Eigen::Vector3d & point_world, const cv::Point2f & measured,
    double fx, double fy, double cx, double cy, const gtsam::SharedNoiseModel & noise_model)
  : gtsam::NoiseModelFactor1<gtsam::Pose3>(noise_model, pose_key),
    point_world_(point_world.x(), point_world.y(), point_world.z()),
    measured_(static_cast<double>(measured.x), static_cast<double>(measured.y)),
    fx_(fx),
    fy_(fy),
    cx_(cx),
    cy_(cy)
  {
  }

  gtsam::Vector evaluateError(
    const gtsam::Pose3 & pose_optical_to_world,
    gtsam::OptionalMatrixType H) const override
  {
    const auto error_function = [this](const gtsam::Pose3 & pose) {
        return projectError(pose);
      };

    if (H)
    {
      *H = gtsam::numericalDerivative11<gtsam::Vector2, gtsam::Pose3>(
        error_function, pose_optical_to_world);
    }
    return error_function(pose_optical_to_world);
  }

private:
  gtsam::Vector2 projectError(const gtsam::Pose3 & pose_optical_to_world) const
  {
    const gtsam::Point3 point_cam = pose_optical_to_world.transformTo(point_world_);
    const double z = point_cam.z();
    if (
      z <= 1e-6 || !std::isfinite(point_cam.x()) ||
      !std::isfinite(point_cam.y()) || !std::isfinite(z))
    {
      return gtsam::Vector2(1.0e3, 1.0e3);
    }

    const gtsam::Vector2 projected(
      fx_ * point_cam.x() / z + cx_,
      fy_ * point_cam.y() / z + cy_);
    return projected - measured_;
  }

  gtsam::Point3 point_world_;
  gtsam::Vector2 measured_;
  double fx_;
  double fy_;
  double cx_;
  double cy_;
};

}  // namespace visual_slam::util::pose_optimization

namespace visual_slam::util::keyframe
{

inline std::unordered_set<uint32_t> buildOrbWordSet(const cv::Mat & descriptors)
{
  std::unordered_set<uint32_t> words;
  if (descriptors.empty() || descriptors.cols < 4 || descriptors.type() != CV_8U)
  {
    return words;
  }
  words.reserve(static_cast<size_t>(descriptors.rows));
  for (int row = 0; row < descriptors.rows; ++row)
  {
    uint32_t word = 0;
    std::memcpy(&word, descriptors.ptr<uint8_t>(row), sizeof(word));
    words.insert(word);
  }
  return words;
}

}  // namespace visual_slam::util::keyframe

namespace visual_slam::util::submap
{

struct Observation
{
  size_t keyframe_index{0};
  size_t map_point_index{0};
  cv::Point2f pixel;
};

inline rclcpp::Logger logger()
{
  return rclcpp::get_logger("visual_slam.submap");
}

inline cv::Point2d projectPoint(
  const map::MapPoint & point, const map::Keyframe & keyframe,
  double fx, double fy, double cx, double cy)
{
  const Eigen::Vector3d point_body = keyframe.pose.inverse() * point.position;
  const Eigen::Vector3d point_optical =
    pose_optimization::mapToOptical(point_body);
  if (!point_optical.allFinite() || point_optical.z() <= 1e-6)
  {
    return cv::Point2d(
      std::numeric_limits<double>::quiet_NaN(),
      std::numeric_limits<double>::quiet_NaN());
  }
  return cv::Point2d(
    fx * point_optical.x() / point_optical.z() + cx,
    fy * point_optical.y() / point_optical.z() + cy);
}

inline std::vector<Observation> buildObservations(
  const std::vector<map::Keyframe> & keyframes,
  const std::vector<map::MapPoint> & map_points,
  double fx, double fy, double cx, double cy,
  int max_descriptor_distance, double descriptor_ratio,
  double reprojection_gate_px)
{
  std::vector<Observation> observations;
  if (map_points.empty())
  {
    return observations;
  }

  const cv::Mat map_descriptors =
    pose_optimization::mapPointDescriptorsMat(map_points);
  cv::BFMatcher matcher(cv::NORM_HAMMING);
  const double reprojection_gate_sq = reprojection_gate_px * reprojection_gate_px;

  for (size_t keyframe_index = 0; keyframe_index < keyframes.size(); ++keyframe_index)
  {
    const map::Keyframe & keyframe = keyframes[keyframe_index];
    if (
      keyframe.keypoints.empty() || keyframe.descriptors.empty() ||
      keyframe.descriptors.type() != CV_8U ||
      keyframe.descriptors.rows != static_cast<int>(keyframe.keypoints.size()))
    {
      continue;
    }

    std::vector<std::vector<cv::DMatch>> matches;
    matcher.knnMatch(map_descriptors, keyframe.descriptors, matches, 2);
    std::vector<uint8_t> used_features(keyframe.keypoints.size(), 0);

    for (const auto & candidates : matches)
    {
      if (candidates.empty())
      {
        continue;
      }
      const cv::DMatch & best = candidates.front();
      if (
        best.queryIdx < 0 || best.trainIdx < 0 ||
        best.queryIdx >= static_cast<int>(map_points.size()) ||
        best.trainIdx >= static_cast<int>(keyframe.keypoints.size()) ||
        best.distance > static_cast<float>(max_descriptor_distance))
      {
        continue;
      }
      if (
        candidates.size() > 1 &&
        best.distance > static_cast<float>(descriptor_ratio) * candidates[1].distance)
      {
        continue;
      }

      const size_t feature_index = static_cast<size_t>(best.trainIdx);
      if (used_features[feature_index])
      {
        continue;
      }

      const size_t map_point_index = static_cast<size_t>(best.queryIdx);
      const cv::Point2d projected =
        projectPoint(map_points[map_point_index], keyframe, fx, fy, cx, cy);
      if (!std::isfinite(projected.x) || !std::isfinite(projected.y))
      {
        continue;
      }

      const cv::Point2f & measured = keyframe.keypoints[feature_index].pt;
      const double dx = projected.x - static_cast<double>(measured.x);
      const double dy = projected.y - static_cast<double>(measured.y);
      if (dx * dx + dy * dy > reprojection_gate_sq)
      {
        continue;
      }

      observations.push_back(Observation{keyframe_index, map_point_index, measured});
      used_features[feature_index] = 1;
    }
  }
  return observations;
}

}  // namespace visual_slam::util::submap

namespace visual_slam::util::ros_node
{

inline constexpr size_t kMaxProjectedPoints = 1200;
inline constexpr double kNearestFeatureGatePx = 8.0;
inline constexpr int kMaxDrawnPairs = 200;
inline constexpr int kProjectionLegendY = 50;

struct SubmapMapPointMerge
{
  std::vector<map::MapPoint> new_points;
  std::vector<map::MapPoint> updated_points;
  size_t duplicate_count{0};
};

inline tf2::Quaternion cameraOpticalRotationInBase()
{
  tf2::Matrix3x3 rotation(
    0.0, 0.0, 1.0,
    -1.0, 0.0, 0.0,
    0.0, -1.0, 0.0);
  tf2::Quaternion quaternion;
  rotation.getRotation(quaternion);
  quaternion.normalize();
  return quaternion;
}

inline void transformLocalMapPointsToWorld(
  std::vector<map::MapPoint> & points, const Eigen::Isometry3d & pose_world_to_camera)
{
  const Eigen::Isometry3d pose_camera_to_world = pose_world_to_camera.inverse();
  for (auto & point : points)
  {
    point.position = pose_camera_to_world * point.position;
  }
}

inline Eigen::Vector3d mapToOptical(const Eigen::Vector3d & point_map_frame)
{
  return Eigen::Vector3d(-point_map_frame.y(), -point_map_frame.z(), point_map_frame.x());
}

inline bool validProjectionMatrix(const cv::Mat & projection)
{
  return
    !projection.empty() && projection.rows == 3 && projection.cols == 4 &&
    projection.type() == CV_64F;
}

inline bool projectMapPointToPixel(
  const map::MapPoint & point, const Eigen::Isometry3d & pose_world_to_camera,
  const cv::Mat & projection, const cv::Size & image_size, cv::Point2f & pixel)
{
  if (!validProjectionMatrix(projection) || image_size.empty())
  {
    return false;
  }

  const Eigen::Vector3d point_camera_body = pose_world_to_camera * point.position;
  const Eigen::Vector3d point_camera_optical = mapToOptical(point_camera_body);
  if (!point_camera_optical.allFinite() || point_camera_optical.z() <= 1e-6)
  {
    return false;
  }

  const double fx = projection.at<double>(0, 0);
  const double fy = projection.at<double>(1, 1);
  const double cx = projection.at<double>(0, 2);
  const double cy = projection.at<double>(1, 2);
  const double u = fx * point_camera_optical.x() / point_camera_optical.z() + cx;
  const double v = fy * point_camera_optical.y() / point_camera_optical.z() + cy;
  if (
    !std::isfinite(u) || !std::isfinite(v) || u < 0.0 || v < 0.0 ||
    u >= image_size.width || v >= image_size.height)
  {
    return false;
  }

  pixel = cv::Point2f(static_cast<float>(u), static_cast<float>(v));
  return true;
}

inline int descriptorHammingDistance(
  const std::array<uint8_t, 32> & lhs, const std::array<uint8_t, 32> & rhs)
{
  int distance = 0;
  for (size_t i = 0; i < lhs.size(); ++i)
  {
    distance += __builtin_popcount(static_cast<unsigned>(lhs[i] ^ rhs[i]));
  }
  return distance;
}

inline bool isSameMapPoint(
  const map::MapPoint & lhs, const map::MapPoint & rhs,
  double max_distance_m, int max_descriptor_distance)
{
  if (
    (lhs.position - rhs.position).squaredNorm() >
    max_distance_m * max_distance_m)
  {
    return false;
  }
  return
    descriptorHammingDistance(lhs.descriptor, rhs.descriptor) <=
    max_descriptor_distance;
}

inline bool containsSameMapPoint(
  const std::vector<map::MapPoint> & points, const map::MapPoint & candidate,
  double max_distance_m, int max_descriptor_distance)
{
  return std::any_of(points.begin(), points.end(), [&](const auto & point) {
      return isSameMapPoint(
        point, candidate, max_distance_m, max_descriptor_distance);
    });
}

inline std::optional<size_t> findSameMapPointId(
  const std::vector<map::MapPoint> & points, const map::MapPoint & candidate,
  double max_distance_m, int max_descriptor_distance)
{
  for (const auto & point : points)
  {
    if (isSameMapPoint(
        point, candidate, max_distance_m, max_descriptor_distance))
    {
      return point.id;
    }
  }
  return std::nullopt;
}

inline SubmapMapPointMerge prepareSubmapMapPointMerge(
  const std::vector<map::MapPoint> & candidates,
  const std::vector<map::MapPoint> & active_submap_points,
  size_t first_point_id, double max_distance_m, int max_descriptor_distance)
{
  SubmapMapPointMerge merge;
  merge.new_points.reserve(candidates.size());
  merge.updated_points.reserve(candidates.size());
  std::unordered_set<size_t> updated_ids;
  size_t point_id = first_point_id;

  for (auto point : candidates)
  {
    if (containsSameMapPoint(
        merge.new_points, point, max_distance_m, max_descriptor_distance))
    {
      ++merge.duplicate_count;
      continue;
    }

    const auto existing_id = findSameMapPointId(
      active_submap_points, point, max_distance_m, max_descriptor_distance);
    if (existing_id.has_value())
    {
      ++merge.duplicate_count;
      if (updated_ids.insert(*existing_id).second)
      {
        point.id = *existing_id;
        merge.updated_points.push_back(point);
      }
      continue;
    }

    point.id = point_id++;
    merge.new_points.push_back(point);
  }

  return merge;
}

inline bool matFromVector(
  const std::vector<double> & values, int rows, int columns, cv::Mat & output)
{
  if (values.size() != static_cast<size_t>(rows * columns))
  {
    output.release();
    return false;
  }

  output.create(rows, columns, CV_64F);
  for (int i = 0; i < rows * columns; ++i)
  {
    output.at<double>(i / columns, i % columns) = values[static_cast<size_t>(i)];
  }
  return true;
}

inline bool distCoeffsFromVector(const std::vector<double> & values, cv::Mat & output)
{
  if (values.empty())
  {
    output.release();
    return false;
  }

  output.create(1, static_cast<int>(values.size()), CV_64F);
  for (size_t i = 0; i < values.size(); ++i)
  {
    output.at<double>(0, static_cast<int>(i)) = values[i];
  }
  return true;
}

inline cv::Mat newCameraMatrixFromProjection(const cv::Mat & projection)
{
  return projection(cv::Rect(0, 0, 3, 3)).clone();
}

inline cv::Size sizeFromVector(const std::vector<double> & values)
{
  if (values.size() < 2)
  {
    return {};
  }
  return cv::Size(
    static_cast<int>(std::lround(values[0])),
    static_cast<int>(std::lround(values[1])));
}

}  // namespace visual_slam::util::ros_node
