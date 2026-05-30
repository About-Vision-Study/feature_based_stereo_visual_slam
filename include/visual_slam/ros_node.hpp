#pragma once

#include <memory>

#include <message_filters/subscriber.h>
#include <message_filters/sync_policies/approximate_time.h>
#include <message_filters/synchronizer.h>
#include <opencv2/core.hpp>
#include <rclcpp/rclcpp.hpp>
#include <sensor_msgs/msg/image.hpp>
#include <std_msgs/msg/header.hpp>
#include <tf2_ros/static_transform_broadcaster.h>
#include <tf2_ros/transform_broadcaster.h>

#include "visual_slam/debug/stereo_debug_visualizer.hpp"
#include "visual_slam/map/global_map.hpp"
#include "visual_slam/paramserver.hpp"
#include "visual_slam/tracking/feature.hpp"
#include "visual_slam/tracking/initialization.hpp"

struct CameraIntrinsicsManager
{
  cv::Mat rect_K_;
  cv::Mat rect_D_;
  cv::Mat rect_R_;
  cv::Mat rect_P_;
  cv::Mat rect_map1_;
  cv::Mat rect_map2_;
  cv::Size rect_cached_map_size_;
  cv::Size rect_output_size_;
  bool rectification_ready_{false};
};

class RosNode : public rclcpp::Node
{
public:
  explicit RosNode(const rclcpp::NodeOptions & options);

private:
  using StereoSyncPolicy =
    message_filters::sync_policies::ApproximateTime<sensor_msgs::msg::Image, sensor_msgs::msg::Image>;

  void stereoImageCallback(
    const sensor_msgs::msg::Image::ConstSharedPtr & left, const sensor_msgs::msg::Image::ConstSharedPtr & right);

  bool rectifyImage(const sensor_msgs::msg::Image & src, bool left_camera, sensor_msgs::msg::Image & rectified);
  void publishTfTree(const std_msgs::msg::Header & header);

  ParamServer param_;
  visual_slam::tracking::Feature feature_;
  visual_slam::tracking::Initialization initialization_;
  visual_slam::debug::StereoDebugVisualizer stereo_debug_visualizer_;

  message_filters::Subscriber<sensor_msgs::msg::Image> left_image_sub_;
  message_filters::Subscriber<sensor_msgs::msg::Image> right_image_sub_;
  std::shared_ptr<message_filters::Synchronizer<StereoSyncPolicy>> stereo_sync_;
  std::unique_ptr<tf2_ros::TransformBroadcaster> tf_broadcaster_;
  std::unique_ptr<tf2_ros::StaticTransformBroadcaster> static_tf_broadcaster_;

  CameraIntrinsicsManager left_camera_manager_;
  CameraIntrinsicsManager right_camera_manager_;
  visual_slam::map::GlobalMap map_db_;

  bool rectification_logged_{false};
  size_t next_keyframe_id_{0};
  size_t next_map_point_id_{0};
  bool static_tf_published_{false};

  bool matFromVector(const std::vector<double> & values, int rows, int cols, cv::Mat & out)
  {
    if (values.size() != static_cast<size_t>(rows * cols))
    {
      out.release();
      return false;
    }

    out.create(rows, cols, CV_64F);
    for (int i = 0; i < rows * cols; ++i)
    {
      out.at<double>(i / cols, i % cols) = values[static_cast<size_t>(i)];
    }
    return true;
  }

  bool distCoeffsFromVector(const std::vector<double> & values, cv::Mat & out)
  {
    if (values.empty())
    {
      out.release();
      return false;
    }

    out.create(1, static_cast<int>(values.size()), CV_64F);
    for (size_t i = 0; i < values.size(); ++i)
    {
      out.at<double>(0, static_cast<int>(i)) = values[i];
    }
    return true;
  }

  cv::Mat newCameraMatrixFromProjection(const cv::Mat & P)
  {
    return P(cv::Rect(0, 0, 3, 3)).clone();
  }

  cv::Size sizeFromVector(const std::vector<double> & values)
  {
    if (values.size() < 2)
    {
      return {};
    }
    return cv::Size(static_cast<int>(std::lround(values[0])), static_cast<int>(std::lround(values[1])));
  }

  bool validProjectionMatrix(const cv::Mat & P)
  {
    return !P.empty() && P.rows == 3 && P.cols == 4 && P.type() == CV_64F;
  }
};
