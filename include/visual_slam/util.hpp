#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <string>
#include <unordered_map>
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
  try {
    cv_ptr = cv_bridge::toCvCopy(msg);
  } catch (const cv_bridge::Exception &) {
    return false;
  }

  const cv::Mat & image = cv_ptr->image;
  const std::string encoding =
    cv_ptr->encoding.empty() ? msg.encoding : cv_ptr->encoding;

  if (image.empty()) {
    gray.release();
    return false;
  }

  if (sensor_msgs::image_encodings::isMono(encoding)) {
    if (image.depth() == CV_8U && image.channels() == 1) {
      gray = image;
    } else if (image.depth() == CV_16U && image.channels() == 1) {
      image.convertTo(gray, CV_8UC1, 1.0 / 256.0);
    } else {
      image.convertTo(gray, CV_8UC1);
    }
    return !gray.empty() && gray.type() == CV_8UC1;
  }

  if (encoding == sensor_msgs::image_encodings::BGR8 ||
    encoding == sensor_msgs::image_encodings::BGR16)
  {
    cv::cvtColor(image, gray, cv::COLOR_BGR2GRAY);
  } else if (encoding == sensor_msgs::image_encodings::RGB8 ||
    encoding == sensor_msgs::image_encodings::RGB16)
  {
    cv::cvtColor(image, gray, cv::COLOR_RGB2GRAY);
  } else if (encoding == sensor_msgs::image_encodings::BGRA8) {
    cv::cvtColor(image, gray, cv::COLOR_BGRA2GRAY);
  } else if (encoding == sensor_msgs::image_encodings::RGBA8) {
    cv::cvtColor(image, gray, cv::COLOR_RGBA2GRAY);
  } else if (image.channels() == 1) {
    image.convertTo(gray, CV_8UC1);
  } else if (image.channels() == 3) {
    cv::cvtColor(image, gray, cv::COLOR_BGR2GRAY);
  } else if (image.channels() == 4) {
    cv::cvtColor(image, gray, cv::COLOR_BGRA2GRAY);
  } else {
    gray.release();
    return false;
  }

  if (!gray.empty() && gray.depth() != CV_8U) {
    gray.convertTo(gray, CV_8UC1);
  }
  return !gray.empty() && gray.type() == CV_8UC1;
}

inline bool imageToBgr8(
  const sensor_msgs::msg::Image & msg,
  cv::Mat & color_bgr)
{
  try {
    const cv_bridge::CvImageConstPtr cv_ptr =
      cv_bridge::toCvCopy(msg, sensor_msgs::image_encodings::BGR8);
    if (cv_ptr->image.empty()) {
      color_bgr.release();
      return false;
    }
    color_bgr = cv_ptr->image;
    return color_bgr.type() == CV_8UC3;
  } catch (const cv_bridge::Exception &) {
    try {
      const cv_bridge::CvImageConstPtr cv_ptr = cv_bridge::toCvCopy(msg);
      if (!cv_ptr->image.empty() && cv_ptr->image.type() == CV_8UC3) {
        color_bgr = cv_ptr->image;
        return true;
      }
    } catch (const cv_bridge::Exception &) {
    }
  }

  color_bgr.release();
  return false;
}

inline bool validProjectionMatrix(const cv::Mat & projection)
{
  return !projection.empty() && projection.rows == 3 && projection.cols == 4 &&
         projection.type() == CV_64F;
}

inline Eigen::Vector3d cameraOpticalToMap(const Eigen::Vector3d & point_camera)
{
  return Eigen::Vector3d(
    point_camera.z(), -point_camera.x(),
    -point_camera.y());
}

inline std::array<uint8_t, 32> descriptorFromRow(
  const cv::Mat & descriptors,
  int row)
{
  std::array<uint8_t, 32> descriptor{};
  if (descriptors.empty() || descriptors.type() != CV_8U || row < 0 ||
    row >= descriptors.rows ||
    descriptors.cols < static_cast<int>(descriptor.size()))
  {
    return descriptor;
  }

  const cv::Mat row_mat = descriptors.row(row);
  if (row_mat.isContinuous()) {
    std::memcpy(descriptor.data(), row_mat.ptr<uint8_t>(0), descriptor.size());
  } else {
    for (size_t i = 0; i < descriptor.size(); ++i) {
      descriptor[i] = descriptors.at<uint8_t>(row, static_cast<int>(i));
    }
  }
  return descriptor;
}

} // namespace visual_slam::util::feature

namespace visual_slam::util::initialization
{

inline std::vector<map::MapPoint>
filterDepthOutliers(
  const std::vector<map::MapPoint> & points,
  double min_depth_m, double max_depth_m,
  double median_span_ratio)
{
  std::vector<map::MapPoint> depth_filtered;
  depth_filtered.reserve(points.size());
  for (const auto & point : points) {
    const double depth = point.position.x();
    if (point.position.allFinite() && depth >= min_depth_m &&
      depth <= max_depth_m)
    {
      depth_filtered.push_back(point);
    }
  }

  if (depth_filtered.empty() || median_span_ratio <= 1.0) {
    return depth_filtered;
  }

  std::vector<double> depths;
  depths.reserve(depth_filtered.size());
  for (const auto & point : depth_filtered) {
    depths.push_back(point.position.x());
  }
  const auto median_it = depths.begin() + static_cast<long>(depths.size() / 2);
  std::nth_element(depths.begin(), median_it, depths.end());
  const double median_depth = *median_it;
  if (!std::isfinite(median_depth) || median_depth <= 0.0) {
    return depth_filtered;
  }

  const double min_median_depth = median_depth / median_span_ratio;
  const double max_median_depth = median_depth * median_span_ratio;
  std::vector<map::MapPoint> median_filtered;
  median_filtered.reserve(depth_filtered.size());
  for (const auto & point : depth_filtered) {
    const double depth = point.position.x();
    if (depth >= min_median_depth && depth <= max_median_depth) {
      median_filtered.push_back(point);
    }
  }
  return median_filtered;
}

} // namespace visual_slam::util::initialization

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
  rotation << 0.0, 0.0, 1.0, -1.0, 0.0, 0.0, 0.0, -1.0, 0.0;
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

inline gtsam::Pose3
opticalCameraPoseInWorld(const Eigen::Isometry3d & pose_world_to_cam_body)
{
  Eigen::Isometry3d pose_optical_to_body = Eigen::Isometry3d::Identity();
  pose_optical_to_body.linear() = opticalToMapRotation();

  const Eigen::Isometry3d pose_cam_body_to_world =
    pose_world_to_cam_body.inverse();
  const Eigen::Isometry3d pose_optical_to_world =
    pose_cam_body_to_world * pose_optical_to_body;
  return eigenIsometryToPose3(pose_optical_to_world);
}

inline Eigen::Isometry3d worldToCameraBodyPoseFromOpticalPoseInWorld(
  const gtsam::Pose3 & pose_optical_to_world)
{
  Eigen::Isometry3d pose_optical_to_body = Eigen::Isometry3d::Identity();
  pose_optical_to_body.linear() = opticalToMapRotation();

  const Eigen::Isometry3d pose_cam_body_to_world =
    pose3ToEigenIsometry(pose_optical_to_world) *
    pose_optical_to_body.inverse();
  return pose_cam_body_to_world.inverse();
}

inline cv::Mat
mapPointDescriptorsMat(const std::vector<map::MapPoint> & map_points)
{
  cv::Mat descriptors(static_cast<int>(map_points.size()), 32, CV_8U);
  for (size_t row = 0; row < map_points.size(); ++row) {
    for (size_t col = 0; col < map_points[row].descriptor.size(); ++col) {
      descriptors.at<uint8_t>(static_cast<int>(row), static_cast<int>(col)) =
        map_points[row].descriptor[col];
    }
  }
  return descriptors;
}

class FixedLandmarkProjectionFactor
  : public gtsam::NoiseModelFactor1<gtsam::Pose3>
{
public:
  FixedLandmarkProjectionFactor(
    gtsam::Key pose_key,
    const Eigen::Vector3d & point_world,
    const cv::Point2f & measured, double fx,
    double fy, double cx, double cy,
    const gtsam::SharedNoiseModel & noise_model)
  : gtsam::NoiseModelFactor1<gtsam::Pose3>(noise_model, pose_key),
    point_world_(point_world.x(), point_world.y(), point_world.z()),
    measured_(static_cast<double>(measured.x),
      static_cast<double>(measured.y)),
    fx_(fx), fy_(fy), cx_(cx), cy_(cy) {}

  gtsam::Vector evaluateError(
    const gtsam::Pose3 & pose_optical_to_world,
    gtsam::OptionalMatrixType H) const override
  {
    const auto error_function = [this](const gtsam::Pose3 & pose) {
        return projectError(pose);
      };

    if (H) {
      *H = gtsam::numericalDerivative11<gtsam::Vector2, gtsam::Pose3>(
        error_function, pose_optical_to_world);
    }
    return error_function(pose_optical_to_world);
  }

private:
  gtsam::Vector2 projectError(const gtsam::Pose3 & pose_optical_to_world) const
  {
    const gtsam::Point3 point_cam =
      pose_optical_to_world.transformTo(point_world_);
    const double z = point_cam.z();
    if (z <= 1e-6 || !std::isfinite(point_cam.x()) ||
      !std::isfinite(point_cam.y()) || !std::isfinite(z))
    {
      return gtsam::Vector2(1.0e3, 1.0e3);
    }

    const gtsam::Vector2 projected(fx_ * point_cam.x() / z + cx_,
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

} // namespace visual_slam::util::pose_optimization

namespace visual_slam::util::keyframe
{

inline std::unordered_set<uint32_t>
buildOrbWordSet(const cv::Mat & descriptors)
{
  std::unordered_set<uint32_t> words;
  if (descriptors.empty() || descriptors.cols < 4 ||
    descriptors.type() != CV_8U)
  {
    return words;
  }
  words.reserve(static_cast<size_t>(descriptors.rows));
  for (int row = 0; row < descriptors.rows; ++row) {
    uint32_t word = 0;
    std::memcpy(&word, descriptors.ptr<uint8_t>(row), sizeof(word));
    words.insert(word);
  }
  return words;
}

} // namespace visual_slam::util::keyframe

namespace visual_slam::util::submap
{

struct BundleAdjustmentObservation
{
  size_t keyframe_index{0};
  size_t map_point_index{0};
  cv::Point2f pixel;
};

inline rclcpp::Logger logger()
{
  return rclcpp::get_logger("visual_slam.submap");
}

inline std::vector<BundleAdjustmentObservation>
buildObservations(
  const std::vector<map::Keyframe> & keyframes,
  const std::vector<map::MapPoint> & map_points)
{
  std::vector<BundleAdjustmentObservation> observations;
  if (map_points.empty()) {
    return observations;
  }

  std::unordered_map<size_t, size_t> keyframe_indices;
  keyframe_indices.reserve(keyframes.size());
  for (size_t keyframe_index = 0; keyframe_index < keyframes.size();
    ++keyframe_index)
  {
    keyframe_indices.emplace(keyframes[keyframe_index].id, keyframe_index);
  }

  for (size_t map_point_index = 0; map_point_index < map_points.size();
    ++map_point_index)
  {
    for (const auto & observation : map_points[map_point_index].observations) {
      const auto keyframe_it = keyframe_indices.find(observation.keyframe_id);
      if (keyframe_it == keyframe_indices.end()) {
        continue;
      }
      observations.push_back(
        BundleAdjustmentObservation{
          keyframe_it->second, map_point_index, observation.pixel});
    }
  }
  return observations;
}

} // namespace visual_slam::util::submap

namespace visual_slam::util::ros_node
{

inline constexpr size_t kMaxProjectedPoints = 1200;
inline constexpr double kNearestFeatureGatePx = 8.0;
inline constexpr int kMaxDrawnPairs = 200;
inline constexpr int kProjectionLegendY = 50;

struct ExistingMapPointMatches
{
  std::vector<map::MapPoint> updated_points;
  std::vector<uint8_t> unmatched_features;
  size_t matched_count{0};
};

inline tf2::Quaternion cameraOpticalRotationInBase()
{
  tf2::Matrix3x3 rotation(0.0, 0.0, 1.0, -1.0, 0.0, 0.0, 0.0, -1.0, 0.0);
  tf2::Quaternion quaternion;
  rotation.getRotation(quaternion);
  quaternion.normalize();
  return quaternion;
}

inline void
transformLocalMapPointsToWorld(
  std::vector<map::MapPoint> & points,
  const Eigen::Isometry3d & pose_world_to_camera)
{
  const Eigen::Isometry3d pose_camera_to_world = pose_world_to_camera.inverse();
  for (auto & point : points) {
    point.position = pose_camera_to_world * point.position;
  }
}

inline Eigen::Vector3d mapToOptical(const Eigen::Vector3d & point_map_frame)
{
  return Eigen::Vector3d(
    -point_map_frame.y(), -point_map_frame.z(),
    point_map_frame.x());
}

inline bool validProjectionMatrix(const cv::Mat & projection)
{
  return !projection.empty() && projection.rows == 3 && projection.cols == 4 &&
         projection.type() == CV_64F;
}

inline bool projectMapPointToPixel(
  const map::MapPoint & point, const Eigen::Isometry3d & pose_world_to_camera,
  const cv::Mat & projection, const cv::Size & image_size, cv::Point2f & pixel)
{
  if (!validProjectionMatrix(projection) || image_size.empty()) {
    return false;
  }

  const Eigen::Vector3d point_camera_body =
    pose_world_to_camera * point.position;
  const Eigen::Vector3d point_camera_optical = mapToOptical(point_camera_body);
  if (!point_camera_optical.allFinite() || point_camera_optical.z() <= 1e-6) {
    return false;
  }

  const double fx = projection.at<double>(0, 0);
  const double fy = projection.at<double>(1, 1);
  const double cx = projection.at<double>(0, 2);
  const double cy = projection.at<double>(1, 2);
  const double u =
    fx * point_camera_optical.x() / point_camera_optical.z() + cx;
  const double v =
    fy * point_camera_optical.y() / point_camera_optical.z() + cy;
  if (!std::isfinite(u) || !std::isfinite(v) || u < 0.0 || v < 0.0 ||
    u >= image_size.width || v >= image_size.height)
  {
    return false;
  }

  pixel = cv::Point2f(static_cast<float>(u), static_cast<float>(v));
  return true;
}

inline ExistingMapPointMatches matchExistingMapPoints(
  const std::vector<map::MapPoint> & map_points,
  const std::vector<cv::KeyPoint> & keypoints, const cv::Mat & descriptors,
  const Eigen::Isometry3d & pose_world_to_camera, const cv::Mat & projection,
  const cv::Size & image_size, size_t keyframe_id, int max_descriptor_distance,
  double descriptor_ratio, double reprojection_gate_px)
{
  ExistingMapPointMatches result;
  result.unmatched_features.assign(keypoints.size(), 1);
  if (map_points.empty() || keypoints.empty() || descriptors.empty() ||
    descriptors.type() != CV_8U)
  {
    return result;
  }

  struct Candidate
  {
    size_t map_point_index{0};
    size_t feature_index{0};
    float descriptor_distance{0.0F};
    double reprojection_distance_sq{0.0};
  };

  const cv::Mat map_descriptors =
    pose_optimization::mapPointDescriptorsMat(map_points);
  cv::BFMatcher matcher(cv::NORM_HAMMING);
  std::vector<std::vector<cv::DMatch>> matches;
  matcher.knnMatch(map_descriptors, descriptors, matches, 2);

  const double gate_sq = reprojection_gate_px * reprojection_gate_px;
  std::vector<Candidate> candidates;
  candidates.reserve(matches.size());
  for (size_t map_point_index = 0; map_point_index < matches.size();
    ++map_point_index)
  {
    if (matches[map_point_index].empty()) {
      continue;
    }
    const cv::DMatch & best = matches[map_point_index][0];
    if (best.trainIdx < 0 ||
      best.trainIdx >= static_cast<int>(keypoints.size()) ||
      best.distance > static_cast<float>(max_descriptor_distance))
    {
      continue;
    }
    if (matches[map_point_index].size() > 1 &&
      best.distance > static_cast<float>(descriptor_ratio) *
      matches[map_point_index][1].distance)
    {
      continue;
    }

    cv::Point2f projected;
    if (!projectMapPointToPixel(
        map_points[map_point_index],
        pose_world_to_camera, projection, image_size,
        projected))
    {
      continue;
    }
    const cv::Point2f & measured =
      keypoints[static_cast<size_t>(best.trainIdx)].pt;
    const double dx = static_cast<double>(projected.x - measured.x);
    const double dy = static_cast<double>(projected.y - measured.y);
    const double reprojection_distance_sq = dx * dx + dy * dy;
    if (reprojection_distance_sq > gate_sq) {
      continue;
    }
    candidates.push_back(
      Candidate{map_point_index,
        static_cast<size_t>(best.trainIdx),
        best.distance, reprojection_distance_sq});
  }

  std::sort(
    candidates.begin(), candidates.end(),
    [](const Candidate & lhs, const Candidate & rhs) {
      if (lhs.descriptor_distance != rhs.descriptor_distance) {
        return lhs.descriptor_distance < rhs.descriptor_distance;
      }
      return lhs.reprojection_distance_sq <
      rhs.reprojection_distance_sq;
    });

  std::vector<uint8_t> used_map_points(map_points.size(), 0);
  for (const Candidate & candidate : candidates) {
    if (used_map_points[candidate.map_point_index] ||
      !result.unmatched_features[candidate.feature_index])
    {
      continue;
    }
    map::MapPoint point = map_points[candidate.map_point_index];
    const cv::Point2f & pixel = keypoints[candidate.feature_index].pt;
    point.observations.push_back(
      map::Observation{keyframe_id, candidate.feature_index, pixel});
    point.observation_count = static_cast<int>(point.observations.size());
    result.updated_points.push_back(std::move(point));
    used_map_points[candidate.map_point_index] = 1;
    result.unmatched_features[candidate.feature_index] = 0;
    ++result.matched_count;
  }
  return result;
}

inline int descriptorHammingDistance(
  const std::array<uint8_t, 32> & lhs,
  const std::array<uint8_t, 32> & rhs)
{
  int distance = 0;
  for (size_t i = 0; i < lhs.size(); ++i) {
    distance += __builtin_popcount(static_cast<unsigned>(lhs[i] ^ rhs[i]));
  }
  return distance;
}

inline bool isSameMapPoint(
  const map::MapPoint & lhs, const map::MapPoint & rhs,
  double max_distance_m, int max_descriptor_distance)
{
  if ((lhs.position - rhs.position).squaredNorm() >
    max_distance_m * max_distance_m)
  {
    return false;
  }
  return descriptorHammingDistance(lhs.descriptor, rhs.descriptor) <=
         max_descriptor_distance;
}

inline bool
hasObservationInKeyframes(
  const map::MapPoint & point,
  const std::unordered_set<size_t> & keyframe_ids)
{
  return std::any_of(
    point.observations.begin(), point.observations.end(),
    [&](const map::Observation & observation) {
      return keyframe_ids.find(observation.keyframe_id) !=
      keyframe_ids.end();
    });
}

inline void mergeObservations(
  map::MapPoint & target,
  const map::MapPoint & source)
{
  for (const auto & observation : source.observations) {
    const bool already_present =
      std::any_of(
      target.observations.begin(), target.observations.end(),
      [&](const map::Observation & existing) {
        return existing.keyframe_id == observation.keyframe_id;
      });
    if (!already_present) {
      target.observations.push_back(observation);
    }
  }
  target.observation_count = static_cast<int>(target.observations.size());
}

inline std::vector<map::MapPoint>
cullAndFuseMapPoints(
  const std::vector<map::MapPoint> & all_points,
  const std::unordered_set<size_t> & active_keyframe_ids,
  size_t current_keyframe_id, int min_observations,
  size_t grace_keyframes, double max_distance_m,
  int max_descriptor_distance, size_t & culled_count,
  size_t & fused_count)
{
  culled_count = 0;
  fused_count = 0;
  std::vector<map::MapPoint> maintained;
  maintained.reserve(all_points.size());

  for (auto point : all_points) {
    point.observation_count = static_cast<int>(point.observations.size());
    const bool old_enough =
      current_keyframe_id >= point.source_keyframe_id + grace_keyframes;
    if (!point.position.allFinite() || point.observations.empty() ||
      (old_enough && point.observation_count < min_observations))
    {
      ++culled_count;
      continue;
    }

    bool fused = false;
    if (hasObservationInKeyframes(point, active_keyframe_ids)) {
      for (auto & existing : maintained) {
        if (!hasObservationInKeyframes(existing, active_keyframe_ids) ||
          !isSameMapPoint(
            existing, point, max_distance_m,
            max_descriptor_distance))
        {
          continue;
        }
        const double existing_weight =
          static_cast<double>(std::max(1, existing.observation_count));
        const double point_weight =
          static_cast<double>(std::max(1, point.observation_count));
        existing.position = (existing_weight * existing.position +
          point_weight * point.position) /
          (existing_weight + point_weight);
        mergeObservations(existing, point);
        fused = true;
        ++fused_count;
        break;
      }
    }
    if (!fused) {
      maintained.push_back(std::move(point));
    }
  }
  return maintained;
}

inline bool matFromVector(
  const std::vector<double> & values, int rows,
  int columns, cv::Mat & output)
{
  if (values.size() != static_cast<size_t>(rows * columns)) {
    output.release();
    return false;
  }

  output.create(rows, columns, CV_64F);
  for (int i = 0; i < rows * columns; ++i) {
    output.at<double>(i / columns, i % columns) =
      values[static_cast<size_t>(i)];
  }
  return true;
}

inline bool distCoeffsFromVector(
  const std::vector<double> & values,
  cv::Mat & output)
{
  if (values.empty()) {
    output.release();
    return false;
  }

  output.create(1, static_cast<int>(values.size()), CV_64F);
  for (size_t i = 0; i < values.size(); ++i) {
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
  if (values.size() < 2) {
    return {};
  }
  return cv::Size(
    static_cast<int>(std::lround(values[0])),
    static_cast<int>(std::lround(values[1])));
}

} // namespace visual_slam::util::ros_node
