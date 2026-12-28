#include "visual_slam/ros/debug_visualizer.hpp"

#include <algorithm>
#include <array>
#include <string>
#include <unordered_map>
#include <utility>

#include <cv_bridge/cv_bridge.h>
#include <opencv2/imgproc.hpp>
#include <sensor_msgs/image_encodings.hpp>
#include <sensor_msgs/point_cloud2_iterator.hpp>

#include "visual_slam/ros/conversions.hpp"

namespace visual_slam
{

namespace
{

using visualization_msgs::msg::Marker;
using visualization_msgs::msg::MarkerArray;
using PositionById = std::unordered_map<size_t, geometry_msgs::msg::Point>;

std_msgs::msg::Header inMapFrame(std_msgs::msg::Header header)
{
  header.frame_id = "map";
  return header;
}

/** Cloud from any container whose elements have position and r/g/b. */
template <typename Points>
sensor_msgs::msg::PointCloud2 toPointCloud(const std_msgs::msg::Header & header, const Points & points)
{
  sensor_msgs::msg::PointCloud2 cloud;
  cloud.header = inMapFrame(header);
  sensor_msgs::PointCloud2Modifier modifier(cloud);
  modifier.setPointCloud2FieldsByString(2, "xyz", "rgb");
  modifier.resize(points.size());
  sensor_msgs::PointCloud2Iterator<float> xyz(cloud, "x");
  sensor_msgs::PointCloud2Iterator<uint8_t> bgr(cloud, "rgb");
  for(const auto & point : points)
  {
    for(int axis = 0; axis < 3; ++axis)
    {
      xyz[axis] = static_cast<float>(point.position[axis]);
    }
    bgr[0] = point.b;
    bgr[1] = point.g;
    bgr[2] = point.r;
    ++xyz;
    ++bgr;
  }
  return cloud;
}

Marker makeMarker(const std_msgs::msg::Header & header, const std::string & ns, int id, int type, double width, const std::array<float, 4> & rgba)
{
  Marker marker;
  marker.header = inMapFrame(header);
  marker.ns = ns;
  marker.id = id;
  marker.type = type;
  marker.action = Marker::ADD;
  marker.scale.x = width;
  marker.color.r = rgba[0];
  marker.color.g = rgba[1];
  marker.color.b = rgba[2];
  marker.color.a = rgba[3];
  marker.pose.orientation.w = 1.0;
  return marker;
}

PositionById keyframePositions(const MapStore & map)
{
  PositionById positions;
  for(const auto & [id, pose] : map.keyframePoses())
  {
    positions.emplace(id, toPointMsg(pose.translation()));
  }
  return positions;
}

void appendLine(Marker & marker, const PositionById & positions, size_t from, size_t to)
{
  const auto from_it = positions.find(from);
  const auto to_it = positions.find(to);
  if(from_it != positions.end() && to_it != positions.end())
  {
    marker.points.push_back(from_it->second);
    marker.points.push_back(to_it->second);
  }
}

void drawLabel(cv::Mat & image, const std::string & text, const cv::Point & origin)
{
  cv::putText(image, text, origin, cv::FONT_HERSHEY_SIMPLEX, 0.6, cv::Scalar(0, 0, 0), 3, cv::LINE_AA);
  cv::putText(image, text, origin, cv::FONT_HERSHEY_SIMPLEX, 0.6, cv::Scalar(255, 255, 255), 1, cv::LINE_AA);
}

void drawKeypoints(cv::Mat & image, const std::vector<cv::KeyPoint> & keypoints, const cv::Scalar & color)
{
  for(const auto & keypoint : keypoints)
  {
    cv::circle(image, keypoint.pt, 2, color, 1, cv::LINE_AA);
  }
}

void publishImage(rclcpp::Publisher<sensor_msgs::msg::Image> & publisher, const std_msgs::msg::Header & header, const cv::Mat & image)
{
  publisher.publish(*cv_bridge::CvImage(header, sensor_msgs::image_encodings::BGR8, image).toImageMsg());
}

}  // namespace

DebugVisualizer::DebugVisualizer(rclcpp::Node & node)
{
  const auto qos = rclcpp::QoS(1).reliable();
  stereo_overlay_pub_ = node.create_publisher<sensor_msgs::msg::Image>("/visual_slam/tracking/orb_overlay", qos);
  projection_overlay_pub_ = node.create_publisher<sensor_msgs::msg::Image>("/visual_slam/tracking/projection_overlay", qos);
  active_points_pub_ = node.create_publisher<sensor_msgs::msg::PointCloud2>("/visual_slam/submap/map_points", qos);
  global_points_pub_ = node.create_publisher<sensor_msgs::msg::PointCloud2>("/visual_slam/global_map/map_points", qos);
  dense_points_pub_ = node.create_publisher<sensor_msgs::msg::PointCloud2>("/visual_slam/global_map/dense_points", qos);
  keyframe_poses_pub_ = node.create_publisher<geometry_msgs::msg::PoseArray>("/visual_slam/submap/keyframe_poses", qos);
  keyframe_path_pub_ = node.create_publisher<nav_msgs::msg::Path>("/visual_slam/global_graph/keyframe_path", qos);
  pose_graph_pub_ = node.create_publisher<MarkerArray>("/visual_slam/global_graph/markers", qos);
  covisibility_pub_ = node.create_publisher<MarkerArray>("/visual_slam/global_graph/covisibility", qos);
}

void DebugVisualizer::publishStereoOverlay(const StereoFrame & frame)
{
  constexpr size_t kMaxDrawnMatches = 160;
  if(stereo_overlay_pub_->get_subscription_count() == 0)
  {
    return;
  }
  cv::Mat left;
  cv::Mat right;
  cv::cvtColor(frame.left_gray, left, cv::COLOR_GRAY2BGR);
  cv::cvtColor(frame.right_gray, right, cv::COLOR_GRAY2BGR);
  drawKeypoints(left, frame.left.keypoints, cv::Scalar(0, 255, 255));
  drawKeypoints(right, frame.right.keypoints, cv::Scalar(255, 200, 0));
  cv::Mat canvas;
  cv::hconcat(left, right, canvas);

  const cv::Point2f right_offset(static_cast<float>(left.cols), 0.0F);
  const size_t drawn = std::min(kMaxDrawnMatches, frame.stereo_points.size());
  for(size_t i = 0; i < drawn; ++i)
  {
    const StereoPoint & point = frame.stereo_points[i];
    cv::line(canvas, point.left_pixel, point.right_pixel + right_offset, cv::Scalar(0, 220, 0), 1, cv::LINE_AA);
  }
  drawLabel(canvas, "stereo matches: " + std::to_string(frame.stereo_points.size()) + " (drawn " + std::to_string(drawn) + ")", {12, 24});
  publishImage(*stereo_overlay_pub_, frame.header, canvas);
}

void DebugVisualizer::publishProjectionOverlay(const StereoFrame & frame, const Eigen::Isometry3d & world_to_cam, const PinholeCamera & camera,
                                               const MapStore & map)
{
  constexpr double kNearbyPx = 8.0;
  if(projection_overlay_pub_->get_subscription_count() == 0)
  {
    return;
  }
  cv::Mat canvas;
  cv::cvtColor(frame.left_gray, canvas, cv::COLOR_GRAY2BGR);
  const auto & keypoints = frame.left.keypoints;
  drawKeypoints(canvas, keypoints, cv::Scalar(0, 220, 255));

  size_t projected = 0;
  size_t nearby = 0;
  const auto map_points = map.activeMapPoints();
  for(const auto & point : map_points)
  {
    const auto pixel = camera.projectInside(world_to_cam * point.position, canvas.size());
    if(!pixel)
    {
      continue;
    }
    ++projected;
    cv::drawMarker(canvas, *pixel, cv::Scalar(255, 0, 255), cv::MARKER_CROSS, 8, 1, cv::LINE_AA);
    const auto nearest = std::min_element(keypoints.begin(), keypoints.end(),
                                          [&](const cv::KeyPoint & a, const cv::KeyPoint & b) { return cv::norm(a.pt - *pixel) < cv::norm(b.pt - *pixel); });
    if(nearest != keypoints.end() && cv::norm(nearest->pt - *pixel) < kNearbyPx)
    {
      ++nearby;
      cv::line(canvas, *pixel, nearest->pt, cv::Scalar(0, 255, 0), 1, cv::LINE_AA);
      cv::circle(canvas, nearest->pt, 4, cv::Scalar(0, 120, 255), 1, cv::LINE_AA);
    }
  }
  drawLabel(canvas,
            "features=" + std::to_string(keypoints.size()) + " submap_points=" + std::to_string(map_points.size()) + " projected=" + std::to_string(projected) +
                " nearby=" + std::to_string(nearby),
            {12, 24});
  drawLabel(canvas, "circle: detected feature, cross: projected submap point", {12, 48});
  publishImage(*projection_overlay_pub_, frame.header, canvas);
}

void DebugVisualizer::publishMap(const std_msgs::msg::Header & header, const MapStore & map, const Submap & submap, const IPoseGraph & pose_graph)
{
  publishMapPoints(header, map);
  publishKeyframes(header, map);
  publishPoseGraph(header, map, pose_graph);
  publishCovisibility(header, map, submap);
}

void DebugVisualizer::publishMapPoints(const std_msgs::msg::Header & header, const MapStore & map)
{
  const auto window = map.activeWindowIds();
  std::vector<MapPoint> active;
  std::vector<MapPoint> global;
  for(auto & point : map.allMapPoints())
  {
    if(observedByAny(point, window))
    {
      active.push_back(point);
    }
    else if(point.observations.size() >= kMinObservations)
    {
      global.push_back(point);
    }
  }
  active_points_pub_->publish(toPointCloud(header, active));
  global_points_pub_->publish(toPointCloud(header, global));
}

void DebugVisualizer::publishKeyframes(const std_msgs::msg::Header & header, const MapStore & map)
{
  const auto window = map.activeWindowIds();
  geometry_msgs::msg::PoseArray window_poses;
  window_poses.header = inMapFrame(header);
  nav_msgs::msg::Path path;
  path.header = window_poses.header;
  for(const auto & keyframe : map.allKeyframes())
  {
    geometry_msgs::msg::PoseStamped pose;
    pose.header.frame_id = path.header.frame_id;
    pose.header.stamp = rclcpp::Time(static_cast<int64_t>(keyframe.stamp_sec * 1e9));
    pose.pose = toPoseMsg(keyframe.pose);
    path.poses.push_back(pose);
    if(window.count(keyframe.id) > 0)
    {
      window_poses.poses.push_back(pose.pose);
    }
  }
  keyframe_poses_pub_->publish(window_poses);
  keyframe_path_pub_->publish(path);
}

void DebugVisualizer::publishPoseGraph(const std_msgs::msg::Header & header, const MapStore & map, const IPoseGraph & pose_graph)
{
  Marker nodes = makeMarker(header, "global_graph_nodes", 0, Marker::SPHERE_LIST, 0.8, {0.1F, 0.8F, 1.0F, 1.0F});
  nodes.scale.y = 0.3;
  nodes.scale.z = 0.3;
  Marker odometry = makeMarker(header, "global_graph_edges", 1, Marker::LINE_LIST, 0.3, {1.0F, 0.9F, 0.1F, 0.8F});
  Marker loops = makeMarker(header, "global_graph_loop_edges", 2, Marker::LINE_LIST, 0.3, {1.0F, 0.1F, 0.1F, 1.0F});
  const auto positions = keyframePositions(map);
  for(const auto & entry : positions)
  {
    nodes.points.push_back(entry.second);
  }
  for(const auto & edge : pose_graph.edges())
  {
    appendLine(edge.is_loop ? loops : odometry, positions, edge.from, edge.to);
  }
  MarkerArray markers;
  markers.markers = {nodes, odometry, loops};
  pose_graph_pub_->publish(markers);
}

void DebugVisualizer::publishCovisibility(const std_msgs::msg::Header & header, const MapStore & map, const Submap & submap)
{
  /** An edge goes to the first tier whose min_weight (share of the strongest edge) it reaches; lighter edges are not drawn. */
  struct Tier
  {
    double min_weight;
    double width_m;
    std::array<float, 4> rgba;
  };
  constexpr std::array<Tier, 3> kTiers{{
      {1.0, 0.45, {0.35F, 1.00F, 0.25F, 1.00F}},
      {1.0, 0.25, {0.20F, 0.75F, 0.55F, 0.85F}},
      {1.0, 0.12, {0.15F, 0.45F, 0.70F, 0.60F}},
  }};
  if(covisibility_pub_->get_subscription_count() == 0)
  {
    return;
  }

  MarkerArray markers;
  for(size_t i = 0; i < kTiers.size(); ++i)
  {
    markers.markers.push_back(
        makeMarker(header, "covisibility_" + std::to_string(i), static_cast<int>(i), Marker::LINE_LIST, kTiers[i].width_m, kTiers[i].rgba));
  }
  const auto positions = keyframePositions(map);
  const auto edges = submap.covisibilityEdges(map);
  for(const auto & edge : edges)
  {
    const double weight = static_cast<double>(edge.shared_points) / static_cast<double>(edges.front().shared_points);
    const auto tier = std::find_if(kTiers.begin(), kTiers.end(), [&](const Tier & candidate) { return weight >= candidate.min_weight; });
    if(tier != kTiers.end())
    {
      appendLine(markers.markers[static_cast<size_t>(tier - kTiers.begin())], positions, edge.from, edge.to);
    }
  }
  covisibility_pub_->publish(markers);
}

void DebugVisualizer::publishDenseMap(const std_msgs::msg::Header & header, const std::vector<ColorPoint> & points)
{
  dense_points_pub_->publish(toPointCloud(header, points));
}

}  // namespace visual_slam
