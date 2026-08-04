#include "visual_slam/ros/debug/stereo_debug_visualizer.hpp"

#include <algorithm>
#include <cmath>
#include <unordered_map>

#include <cv_bridge/cv_bridge.h>
#include <opencv2/imgproc.hpp>
#include <sensor_msgs/image_encodings.hpp>
#include <sensor_msgs/point_cloud2_iterator.hpp>
#include <std_msgs/msg/color_rgba.hpp>

namespace visual_slam::debug
{

StereoDebugVisualizer::StereoDebugVisualizer(
  rclcpp::Node & node, const std::string & image_topic, const std::string & map_points_topic,
  const std::string & global_map_points_topic, const std::string & keyframe_poses_topic,
  const std::string & graph_markers_topic,
  const std::string & covisibility_markers_topic,
  const std::string & dense_map_topic,
  const std::string & keyframe_path_topic,
  double max_vertical_disparity_px,
  int max_drawn_matches)
: logger_(node.get_logger().get_child("stereo_debug_visualizer")),
  clock_(node.get_clock()),
  max_vertical_disparity_px_(std::max(0.0, max_vertical_disparity_px)),
  max_drawn_matches_(std::max(1, max_drawn_matches))
{
  if (!image_topic.empty())
  {
    image_pub_ = node.create_publisher<sensor_msgs::msg::Image>(image_topic, rclcpp::QoS(1).reliable());
    RCLCPP_INFO(logger_, "Stereo ORB debug image enabled on \"%s\"", image_topic.c_str());
  }
  if (!map_points_topic.empty())
  {
    map_points_pub_ =
      node.create_publisher<sensor_msgs::msg::PointCloud2>(map_points_topic, rclcpp::QoS(1).reliable());
    RCLCPP_INFO(logger_, "Stereo map point debug cloud enabled on \"%s\"", map_points_topic.c_str());
  }
  if (!global_map_points_topic.empty())
  {
    global_map_points_pub_ =
      node.create_publisher<sensor_msgs::msg::PointCloud2>(
      global_map_points_topic, rclcpp::QoS(1).reliable());
    RCLCPP_INFO(
      logger_, "Global map point debug cloud enabled on \"%s\"",
      global_map_points_topic.c_str());
  }
  if (!keyframe_poses_topic.empty())
  {
    keyframe_poses_pub_ =
      node.create_publisher<geometry_msgs::msg::PoseArray>(
      keyframe_poses_topic, rclcpp::QoS(1).reliable());
    RCLCPP_INFO(
      logger_, "Keyframe pose debug array enabled on \"%s\"",
      keyframe_poses_topic.c_str());
  }
  if (!graph_markers_topic.empty())
  {
    graph_markers_pub_ =
      node.create_publisher<visualization_msgs::msg::MarkerArray>(
      graph_markers_topic, rclcpp::QoS(1).reliable());
    RCLCPP_INFO(
      logger_, "Global graph marker array enabled on \"%s\"",
      graph_markers_topic.c_str());
  }
  if (!covisibility_markers_topic.empty())
  {
    covisibility_markers_pub_ =
      node.create_publisher<visualization_msgs::msg::MarkerArray>(
      covisibility_markers_topic, rclcpp::QoS(1).reliable());
    RCLCPP_INFO(
      logger_, "Covisibility marker array enabled on \"%s\"",
      covisibility_markers_topic.c_str());
  }
  if (!dense_map_topic.empty())
  {
    dense_map_pub_ =
      node.create_publisher<sensor_msgs::msg::PointCloud2>(
      dense_map_topic, rclcpp::QoS(1).reliable());
    RCLCPP_INFO(
      logger_, "Dense global map cloud enabled on \"%s\"",
      dense_map_topic.c_str());
  }
  if (!keyframe_path_topic.empty())
  {
    keyframe_path_pub_ =
      node.create_publisher<nav_msgs::msg::Path>(
      keyframe_path_topic, rclcpp::QoS(1).reliable());
    RCLCPP_INFO(
      logger_, "Optimized keyframe path enabled on \"%s\"",
      keyframe_path_topic.c_str());
  }
}

bool StereoDebugVisualizer::enabled() const
{
  return image_pub_ != nullptr;
}

bool StereoDebugVisualizer::mapPointsEnabled() const
{
  return map_points_pub_ != nullptr;
}

bool StereoDebugVisualizer::globalMapPointsEnabled() const
{
  return global_map_points_pub_ != nullptr;
}

bool StereoDebugVisualizer::keyframePosesEnabled() const
{
  return keyframe_poses_pub_ != nullptr;
}

bool StereoDebugVisualizer::graphMarkersEnabled() const
{
  return graph_markers_pub_ != nullptr;
}

bool StereoDebugVisualizer::covisibilityMarkersEnabled() const
{
  return covisibility_markers_pub_ != nullptr;
}

bool StereoDebugVisualizer::denseMapEnabled() const
{
  return dense_map_pub_ != nullptr;
}

bool StereoDebugVisualizer::keyframePathEnabled() const
{
  return keyframe_path_pub_ != nullptr;
}

void StereoDebugVisualizer::publishKeyframePath(
  const std::string & frame_id, const std_msgs::msg::Header & header,
  const std::vector<visual_slam::map::Keyframe> & keyframes)
{
  if (!keyframePathEnabled())
  {
    return;
  }

  std::vector<const visual_slam::map::Keyframe *> ordered;
  ordered.reserve(keyframes.size());
  for (const auto & keyframe : keyframes)
  {
    ordered.push_back(&keyframe);
  }
  std::sort(
    ordered.begin(), ordered.end(),
    [](const visual_slam::map::Keyframe * a, const visual_slam::map::Keyframe * b) {
      return a->stamp_sec < b->stamp_sec;
    });

  nav_msgs::msg::Path path;
  path.header = header;
  path.header.frame_id = frame_id;
  path.poses.reserve(ordered.size());
  for (const auto * keyframe : ordered)
  {
    geometry_msgs::msg::PoseStamped pose_stamped;
    pose_stamped.header.frame_id = frame_id;
    pose_stamped.header.stamp =
      rclcpp::Time(static_cast<int64_t>(keyframe->stamp_sec * 1e9));
    const Eigen::Quaterniond q(keyframe->pose.linear());
    pose_stamped.pose.position.x = keyframe->pose.translation().x();
    pose_stamped.pose.position.y = keyframe->pose.translation().y();
    pose_stamped.pose.position.z = keyframe->pose.translation().z();
    pose_stamped.pose.orientation.x = q.x();
    pose_stamped.pose.orientation.y = q.y();
    pose_stamped.pose.orientation.z = q.z();
    pose_stamped.pose.orientation.w = q.w();
    path.poses.push_back(pose_stamped);
  }
  keyframe_path_pub_->publish(path);
}

void StereoDebugVisualizer::publishOrbMatches(
  const std_msgs::msg::Header & header, const cv::Mat & left_gray_8u,
  const std::vector<cv::KeyPoint> & left_keypoints, const cv::Mat & left_descriptors,
  const cv::Mat & right_gray_8u, const std::vector<cv::KeyPoint> & right_keypoints,
  const cv::Mat & right_descriptors)
{
  if (!enabled())
  {
    return;
  }

  const std::vector<cv::DMatch> matches =
    matchStereoDescriptors(left_keypoints, left_descriptors, right_keypoints, right_descriptors);
  cv::Mat overlay = renderOverlay(left_gray_8u, left_keypoints, right_gray_8u, right_keypoints, matches);
  if (overlay.empty())
  {
    RCLCPP_WARN_THROTTLE(logger_, *clock_, 5000, "Failed to render stereo ORB debug image");
    return;
  }

  cv_bridge::CvImage image;
  image.header = header;
  image.encoding = sensor_msgs::image_encodings::BGR8;
  image.image = overlay;
  image_pub_->publish(*image.toImageMsg());
}

sensor_msgs::msg::PointCloud2 StereoDebugVisualizer::mapPointsToPointCloud2(
  const std::string frame_id, const std_msgs::msg::Header & header, const std::vector<visual_slam::map::MapPoint> & map_points) const
{
  sensor_msgs::msg::PointCloud2 cloud_msg;
  cloud_msg.header = header;
  cloud_msg.header.frame_id = frame_id;

  sensor_msgs::PointCloud2Modifier modifier(cloud_msg);
  modifier.setPointCloud2FieldsByString(1, "xyz");
  modifier.resize(map_points.size());

  sensor_msgs::PointCloud2Iterator<float> iter_x(cloud_msg, "x");
  sensor_msgs::PointCloud2Iterator<float> iter_y(cloud_msg, "y");
  sensor_msgs::PointCloud2Iterator<float> iter_z(cloud_msg, "z");
  for (const auto & point : map_points)
  {
    *iter_x = static_cast<float>(point.position.x());
    *iter_y = static_cast<float>(point.position.y());
    *iter_z = static_cast<float>(point.position.z());
    ++iter_x;
    ++iter_y;
    ++iter_z;
  }

  return cloud_msg;
}

sensor_msgs::msg::PointCloud2 StereoDebugVisualizer::mapPointsToPointCloud2Rgb(
  const std::string & frame_id, const std_msgs::msg::Header & header,
  const std::vector<visual_slam::map::MapPoint> & map_points) const
{
  sensor_msgs::msg::PointCloud2 cloud_msg;
  cloud_msg.header = header;
  cloud_msg.header.frame_id = frame_id;

  sensor_msgs::PointCloud2Modifier modifier(cloud_msg);
  modifier.setPointCloud2FieldsByString(2, "xyz", "rgb");
  modifier.resize(map_points.size());

  sensor_msgs::PointCloud2Iterator<float> iter_x(cloud_msg, "x");
  sensor_msgs::PointCloud2Iterator<float> iter_y(cloud_msg, "y");
  sensor_msgs::PointCloud2Iterator<float> iter_z(cloud_msg, "z");
  sensor_msgs::PointCloud2Iterator<uint8_t> iter_r(cloud_msg, "r");
  sensor_msgs::PointCloud2Iterator<uint8_t> iter_g(cloud_msg, "g");
  sensor_msgs::PointCloud2Iterator<uint8_t> iter_b(cloud_msg, "b");
  for (const auto & point : map_points)
  {
    *iter_x = static_cast<float>(point.position.x());
    *iter_y = static_cast<float>(point.position.y());
    *iter_z = static_cast<float>(point.position.z());
    *iter_r = point.r;
    *iter_g = point.g;
    *iter_b = point.b;
    ++iter_x;
    ++iter_y;
    ++iter_z;
    ++iter_r;
    ++iter_g;
    ++iter_b;
  }
  return cloud_msg;
}

void StereoDebugVisualizer::publishMapPoints(
  const std::string frame_id, const std_msgs::msg::Header & header, const std::vector<visual_slam::map::MapPoint> & map_points)
{
  if (!mapPointsEnabled())
  {
    return;
  }

  map_points_pub_->publish(mapPointsToPointCloud2(frame_id, header, map_points));
}

void StereoDebugVisualizer::publishGlobalMapPoints(
  const std::string & frame_id, const std_msgs::msg::Header & header,
  const std::vector<visual_slam::map::MapPoint> & map_points)
{
  if (!globalMapPointsEnabled())
  {
    return;
  }
  global_map_points_pub_->publish(
    mapPointsToPointCloud2Rgb(frame_id, header, map_points));
}

void StereoDebugVisualizer::publishKeyframePoses(
  const std::string & frame_id, const std_msgs::msg::Header & header,
  const std::vector<visual_slam::map::Keyframe> & keyframes)
{
  if (!keyframePosesEnabled())
  {
    return;
  }

  geometry_msgs::msg::PoseArray pose_array;
  pose_array.header = header;
  pose_array.header.frame_id = frame_id;
  pose_array.poses.reserve(keyframes.size());
  for (const auto & keyframe : keyframes)
  {
    Eigen::Quaterniond orientation(keyframe.pose.linear());
    orientation.normalize();

    geometry_msgs::msg::Pose pose;
    pose.position.x = keyframe.pose.translation().x();
    pose.position.y = keyframe.pose.translation().y();
    pose.position.z = keyframe.pose.translation().z();
    pose.orientation.x = orientation.x();
    pose.orientation.y = orientation.y();
    pose.orientation.z = orientation.z();
    pose.orientation.w = orientation.w();
    pose_array.poses.push_back(pose);
  }
  keyframe_poses_pub_->publish(pose_array);
}

void StereoDebugVisualizer::publishGraphMarkers(
  const std::string & frame_id, const std_msgs::msg::Header & header,
  const std::vector<visual_slam::map::Keyframe> & graph_keyframes,
  const std::vector<std::pair<size_t, size_t>> & edges,
  const std::vector<std::pair<size_t, size_t>> & loop_edges)
{
  if (!graphMarkersEnabled())
  {
    return;
  }

  std::unordered_map<size_t, geometry_msgs::msg::Point> node_positions;
  node_positions.reserve(graph_keyframes.size());
  for (const auto & keyframe : graph_keyframes)
  {
    geometry_msgs::msg::Point position;
    position.x = keyframe.pose.translation().x();
    position.y = keyframe.pose.translation().y();
    position.z = keyframe.pose.translation().z();
    node_positions.emplace(keyframe.id, position);
  }

  visualization_msgs::msg::MarkerArray marker_array;

  visualization_msgs::msg::Marker nodes_marker;
  nodes_marker.header = header;
  nodes_marker.header.frame_id = frame_id;
  nodes_marker.ns = "global_graph_nodes";
  nodes_marker.id = 0;
  nodes_marker.type = visualization_msgs::msg::Marker::SPHERE_LIST;
  nodes_marker.action = visualization_msgs::msg::Marker::ADD;
  nodes_marker.scale.x = 0.3;
  nodes_marker.scale.y = 0.3;
  nodes_marker.scale.z = 0.3;
  nodes_marker.color.r = 0.1F;
  nodes_marker.color.g = 0.8F;
  nodes_marker.color.b = 1.0F;
  nodes_marker.color.a = 1.0F;
  nodes_marker.pose.orientation.w = 1.0;
  nodes_marker.points.reserve(node_positions.size());
  for (const auto & keyframe : graph_keyframes)
  {
    nodes_marker.points.push_back(node_positions.at(keyframe.id));
  }
  marker_array.markers.push_back(nodes_marker);

  visualization_msgs::msg::Marker edges_marker;
  edges_marker.header = header;
  edges_marker.header.frame_id = frame_id;
  edges_marker.ns = "global_graph_edges";
  edges_marker.id = 1;
  edges_marker.type = visualization_msgs::msg::Marker::LINE_LIST;
  edges_marker.action = visualization_msgs::msg::Marker::ADD;
  edges_marker.scale.x = 0.05;
  edges_marker.color.r = 1.0F;
  edges_marker.color.g = 0.9F;
  edges_marker.color.b = 0.1F;
  edges_marker.color.a = 0.8F;
  edges_marker.pose.orientation.w = 1.0;
  edges_marker.points.reserve(edges.size() * 2);
  for (const auto & edge : edges)
  {
    const auto from_it = node_positions.find(edge.first);
    const auto to_it = node_positions.find(edge.second);
    if (from_it == node_positions.end() || to_it == node_positions.end())
    {
      continue;
    }
    edges_marker.points.push_back(from_it->second);
    edges_marker.points.push_back(to_it->second);
  }
  marker_array.markers.push_back(edges_marker);

  visualization_msgs::msg::Marker loop_edges_marker;
  loop_edges_marker.header = header;
  loop_edges_marker.header.frame_id = frame_id;
  loop_edges_marker.ns = "global_graph_loop_edges";
  loop_edges_marker.id = 2;
  loop_edges_marker.type = visualization_msgs::msg::Marker::LINE_LIST;
  loop_edges_marker.action = visualization_msgs::msg::Marker::ADD;
  loop_edges_marker.scale.x = 0.15;
  loop_edges_marker.color.r = 1.0F;
  loop_edges_marker.color.g = 0.1F;
  loop_edges_marker.color.b = 0.1F;
  loop_edges_marker.color.a = 1.0F;
  loop_edges_marker.pose.orientation.w = 1.0;
  loop_edges_marker.points.reserve(loop_edges.size() * 2);
  for (const auto & edge : loop_edges)
  {
    const auto from_it = node_positions.find(edge.first);
    const auto to_it = node_positions.find(edge.second);
    if (from_it == node_positions.end() || to_it == node_positions.end())
    {
      continue;
    }
    loop_edges_marker.points.push_back(from_it->second);
    loop_edges_marker.points.push_back(to_it->second);
  }
  marker_array.markers.push_back(loop_edges_marker);

  graph_markers_pub_->publish(marker_array);
}

void StereoDebugVisualizer::publishCovisibilityMarkers(
  const std::string & frame_id, const std_msgs::msg::Header & header,
  const std::vector<visual_slam::map::Keyframe> & keyframes,
  const std::vector<visual_slam::map::CovisibilityEdge> & covisibility_edges)
{
  if (!covisibilityMarkersEnabled())
  {
    return;
  }

  std::unordered_map<size_t, geometry_msgs::msg::Point> node_positions;
  node_positions.reserve(keyframes.size());
  for (const auto & keyframe : keyframes)
  {
    geometry_msgs::msg::Point position;
    position.x = keyframe.pose.translation().x();
    position.y = keyframe.pose.translation().y();
    position.z = keyframe.pose.translation().z();
    node_positions.emplace(keyframe.id, position);
  }

  // Three tiers so weight shows up as line width, not only colour: a
  // LINE_LIST applies its scale.x to every segment it holds, so varying
  // thickness needs one marker per width. Tiers are relative to the strongest
  // edge present (the list arrives sorted strongest-first) rather than a
  // fixed count, because shared-point totals move with the ORB budget and
  // keyframe rate — any constant would saturate or wash out after a retune.
  struct Tier
  {
    double min_weight;
    double width_m;
    std::array<float, 3> rgb;
    float alpha;
  };
  const std::array<Tier, 3> tiers{{
    {0.66, 0.45, {0.35F, 1.00F, 0.25F}, 1.00F},   // strong: thick bright green
    {0.33, 0.25, {0.20F, 0.75F, 0.55F}, 0.85F},   // medium: teal
    {0.00, 0.12, {0.15F, 0.45F, 0.70F}, 0.60F},   // weak: thin dim blue
  }};

  const double strongest_shared = covisibility_edges.empty() ?
    1.0 :
    static_cast<double>(
    std::max<size_t>(1, covisibility_edges.front().shared_points));

  visualization_msgs::msg::MarkerArray marker_array;
  for (size_t tier_index = 0; tier_index < tiers.size(); ++tier_index)
  {
    const Tier & tier = tiers[tier_index];
    visualization_msgs::msg::Marker edges_marker;
    edges_marker.header = header;
    edges_marker.header.frame_id = frame_id;
    edges_marker.ns = "covisibility_" + std::to_string(tier_index);
    edges_marker.id = static_cast<int>(tier_index);
    edges_marker.type = visualization_msgs::msg::Marker::LINE_LIST;
    // Always published, even when empty: an ADD marker that simply stops
    // being republished lingers in RViz forever, so a tier that empties out
    // would leave stale lines on screen.
    edges_marker.action = visualization_msgs::msg::Marker::ADD;
    edges_marker.scale.x = tier.width_m;
    edges_marker.color.r = tier.rgb[0];
    edges_marker.color.g = tier.rgb[1];
    edges_marker.color.b = tier.rgb[2];
    edges_marker.color.a = tier.alpha;
    edges_marker.pose.orientation.w = 1.0;

    for (const auto & edge : covisibility_edges)
    {
      const double weight = std::clamp(
        static_cast<double>(edge.shared_points) / strongest_shared, 0.0, 1.0);
      if (weight < tier.min_weight)
      {
        continue;
      }
      if (tier_index > 0 && weight >= tiers[tier_index - 1].min_weight)
      {
        continue;
      }
      const auto from_it = node_positions.find(edge.from);
      const auto to_it = node_positions.find(edge.to);
      if (from_it == node_positions.end() || to_it == node_positions.end())
      {
        continue;
      }
      edges_marker.points.push_back(from_it->second);
      edges_marker.points.push_back(to_it->second);
    }
    marker_array.markers.push_back(edges_marker);
  }

  covisibility_markers_pub_->publish(marker_array);
}

void StereoDebugVisualizer::publishDenseMapPoints(
  const std::string & frame_id, const std_msgs::msg::Header & header,
  const std::vector<visual_slam::map::DenseVizPoint> & world_points)
{
  if (!denseMapEnabled())
  {
    return;
  }

  sensor_msgs::msg::PointCloud2 cloud_msg;
  cloud_msg.header = header;
  cloud_msg.header.frame_id = frame_id;

  sensor_msgs::PointCloud2Modifier modifier(cloud_msg);
  modifier.setPointCloud2FieldsByString(2, "xyz", "rgb");
  modifier.resize(world_points.size());

  sensor_msgs::PointCloud2Iterator<float> iter_x(cloud_msg, "x");
  sensor_msgs::PointCloud2Iterator<float> iter_y(cloud_msg, "y");
  sensor_msgs::PointCloud2Iterator<float> iter_z(cloud_msg, "z");
  sensor_msgs::PointCloud2Iterator<uint8_t> iter_r(cloud_msg, "r");
  sensor_msgs::PointCloud2Iterator<uint8_t> iter_g(cloud_msg, "g");
  sensor_msgs::PointCloud2Iterator<uint8_t> iter_b(cloud_msg, "b");
  for (const auto & point : world_points)
  {
    *iter_x = point.position.x();
    *iter_y = point.position.y();
    *iter_z = point.position.z();
    *iter_r = point.r;
    *iter_g = point.g;
    *iter_b = point.b;
    ++iter_x;
    ++iter_y;
    ++iter_z;
    ++iter_r;
    ++iter_g;
    ++iter_b;
  }
  dense_map_pub_->publish(cloud_msg);
}

std::vector<cv::DMatch> StereoDebugVisualizer::matchStereoDescriptors(
  const std::vector<cv::KeyPoint> & left_keypoints, const cv::Mat & left_descriptors,
  const std::vector<cv::KeyPoint> & right_keypoints, const cv::Mat & right_descriptors) const
{
  std::vector<cv::DMatch> raw_matches;
  if (
    left_descriptors.empty() || right_descriptors.empty() || left_descriptors.type() != CV_8U ||
    right_descriptors.type() != CV_8U)
  {
    return raw_matches;
  }

  cv::BFMatcher matcher(cv::NORM_HAMMING, true);
  matcher.match(left_descriptors, right_descriptors, raw_matches);

  std::vector<cv::DMatch> filtered;
  filtered.reserve(raw_matches.size());
  for (const cv::DMatch & match : raw_matches)
  {
    if (
      match.queryIdx < 0 || match.trainIdx < 0 ||
      match.queryIdx >= static_cast<int>(left_keypoints.size()) ||
      match.trainIdx >= static_cast<int>(right_keypoints.size()))
    {
      continue;
    }

    const cv::Point2f & left_pt = left_keypoints[static_cast<size_t>(match.queryIdx)].pt;
    const cv::Point2f & right_pt = right_keypoints[static_cast<size_t>(match.trainIdx)].pt;
    if (std::abs(left_pt.y - right_pt.y) <= max_vertical_disparity_px_)
    {
      filtered.push_back(match);
    }
  }

  std::sort(filtered.begin(), filtered.end(), [](const cv::DMatch & a, const cv::DMatch & b)
  {
    return a.distance < b.distance;
  });
  if (filtered.size() > static_cast<size_t>(max_drawn_matches_))
  {
    filtered.resize(static_cast<size_t>(max_drawn_matches_));
  }
  return filtered;
}

cv::Mat StereoDebugVisualizer::renderOverlay(
  const cv::Mat & left_gray_8u, const std::vector<cv::KeyPoint> & left_keypoints, const cv::Mat & right_gray_8u,
  const std::vector<cv::KeyPoint> & right_keypoints, const std::vector<cv::DMatch> & matches) const
{
  if (left_gray_8u.empty() || right_gray_8u.empty())
  {
    return {};
  }

  cv::Mat left_bgr;
  cv::Mat right_bgr;
  cv::cvtColor(left_gray_8u, left_bgr, cv::COLOR_GRAY2BGR);
  cv::cvtColor(right_gray_8u, right_bgr, cv::COLOR_GRAY2BGR);

  const int width = left_bgr.cols + right_bgr.cols;
  const int height = std::max(left_bgr.rows, right_bgr.rows);
  cv::Mat canvas(height, width, CV_8UC3, cv::Scalar(0, 0, 0));
  left_bgr.copyTo(canvas(cv::Rect(0, 0, left_bgr.cols, left_bgr.rows)));
  right_bgr.copyTo(canvas(cv::Rect(left_bgr.cols, 0, right_bgr.cols, right_bgr.rows)));

  for (const cv::KeyPoint & keypoint : left_keypoints)
  {
    cv::circle(canvas, keypoint.pt, 2, cv::Scalar(0, 255, 255), 1, cv::LINE_AA);
  }
  for (const cv::KeyPoint & keypoint : right_keypoints)
  {
    const cv::Point2f shifted_pt(keypoint.pt.x + static_cast<float>(left_bgr.cols), keypoint.pt.y);
    cv::circle(canvas, shifted_pt, 2, cv::Scalar(255, 200, 0), 1, cv::LINE_AA);
  }

  for (const cv::DMatch & match : matches)
  {
    const cv::Point2f left_pt = left_keypoints[static_cast<size_t>(match.queryIdx)].pt;
    const cv::Point2f right_pt(
      right_keypoints[static_cast<size_t>(match.trainIdx)].pt.x + static_cast<float>(left_bgr.cols),
      right_keypoints[static_cast<size_t>(match.trainIdx)].pt.y);
    cv::line(canvas, left_pt, right_pt, cv::Scalar(0, 220, 0), 1, cv::LINE_AA);
    cv::circle(canvas, left_pt, 3, cv::Scalar(0, 90, 255), 1, cv::LINE_AA);
    cv::circle(canvas, right_pt, 3, cv::Scalar(0, 90, 255), 1, cv::LINE_AA);
  }

  const std::string label = "ORB stereo matches: " + std::to_string(matches.size());
  cv::putText(canvas, label, cv::Point(12, 24), cv::FONT_HERSHEY_SIMPLEX, 0.7, cv::Scalar(0, 0, 0), 3, cv::LINE_AA);
  cv::putText(canvas, label, cv::Point(12, 24), cv::FONT_HERSHEY_SIMPLEX, 0.7, cv::Scalar(255, 255, 255), 1, cv::LINE_AA);

  return canvas;
}

}  // namespace visual_slam::debug
