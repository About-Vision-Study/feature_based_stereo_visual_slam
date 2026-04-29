#pragma once
// ROS2
#include <rclcpp/rclcpp.hpp>
#include <sensor_msgs/msg/point_cloud2.hpp>
#include <nav_msgs/msg/odometry.hpp>
#include <geometry_msgs/msg/pose_with_covariance_stamped.hpp>
#include <tf2/LinearMath/Quaternion.h>
#include <tf2/LinearMath/Matrix3x3.h>
#include <tf2/LinearMath/Quaternion.h>
// PCL
#include <pcl/point_cloud.h>
#include <pcl/point_types.h>
#include <pcl/filters/voxel_grid.h>
#include <pcl/common/transforms.h>
#include <pcl_conversions/pcl_conversions.h>
#include <pcl/filters/passthrough.h>
// Library
#include <Eigen/Dense>
// std
#include <deque>
#include <mutex>

struct PointXYZIC
{
    float x;
    float y;
    float z;
    uint8_t intensity;
    uint8_t return_type;
    uint16_t channel;
    EIGEN_MAKE_ALIGNED_OPERATOR_NEW
} __attribute__((aligned(16)));
POINT_CLOUD_REGISTER_POINT_STRUCT (PointXYZIC,
    (float, x, x) (float, y, y) (float, z, z) (uint8_t, intensity, intensity) (uint8_t, return_type, return_type)
    (uint16_t, channel, channel))

struct KeyFrame
{
    Eigen::Matrix4f pose;
    rclcpp::Time timestamp;
    std::vector<pcl::PointCloud<pcl::PointXYZI>> cloud;
};

namespace Utils
{

class Functions
{
public:
    Functions() {}

    void publishOdomData(const rclcpp::Time& stamp,
                         const std::string frame,
                         const std::string child_frame,
                         const Eigen::Matrix4f& transformation,
                         rclcpp::Publisher<nav_msgs::msg::Odometry>::SharedPtr pub)
    {
        nav_msgs::msg::Odometry odom_msg;
        odom_msg.header.stamp = stamp;
        odom_msg.header.frame_id = frame; // Global frame
        odom_msg.child_frame_id = child_frame;

        odom_msg.pose.pose.position.x = transformation(0, 3);
        odom_msg.pose.pose.position.y = transformation(1, 3);
        odom_msg.pose.pose.position.z = transformation(2, 3);

        Eigen::Matrix3f R = transformation.block<3,3>(0,0);
        Eigen::Quaternionf q(R);
        odom_msg.pose.pose.orientation.w = q.w();
        odom_msg.pose.pose.orientation.x = q.x();
        odom_msg.pose.pose.orientation.y = q.y();
        odom_msg.pose.pose.orientation.z = q.z();

        pub->publish(odom_msg);
    }

    void publishPoseWithCovarianceData(const rclcpp::Time& stamp,
                                       const std::string frame,
                                       const Eigen::Matrix4f& transformation,
                                       const Eigen::Matrix<double, 6, 6>& covariance,
                                       rclcpp::Publisher<geometry_msgs::msg::PoseWithCovarianceStamped>::SharedPtr pub)
    {
        geometry_msgs::msg::PoseWithCovarianceStamped pose_msg;
        pose_msg.header.stamp = stamp;
        pose_msg.header.frame_id = frame; // Global frame
        pose_msg.pose = matrixToPoseWithCovariance(transformation, covariance);
        pub->publish(pose_msg);
    }

    void publishScanData(const rclcpp::Time& stamp,
                         const std::string frame,
                         pcl::PointCloud<pcl::PointXYZ>::Ptr cloud,
                         rclcpp::Publisher<sensor_msgs::msg::PointCloud2>::SharedPtr publisher)
    {
        sensor_msgs::msg::PointCloud2 cloud_msg;
        pcl::toROSMsg(*cloud, cloud_msg);
        cloud_msg.header.stamp = stamp;
        cloud_msg.header.frame_id = frame; // Global frame
        publisher->publish(cloud_msg);
    }

    Eigen::Matrix4f odomMsgToMatrix(const nav_msgs::msg::Odometry& odom)
    {
        Eigen::Matrix4f mat = Eigen::Matrix4f::Identity();
        mat(0, 3) = odom.pose.pose.position.x;
        mat(1, 3) = odom.pose.pose.position.y;
        mat(2, 3) = odom.pose.pose.position.z;

        tf2::Quaternion q(
            odom.pose.pose.orientation.x,
            odom.pose.pose.orientation.y,
            odom.pose.pose.orientation.z,
            odom.pose.pose.orientation.w);
        tf2::Matrix3x3 m(q);

        for (int i = 0; i < 3; i++) {
            for (int j = 0; j < 3; j++) {
                mat(i, j) = m[i][j];
            }
        }
        return mat;
    }

    geometry_msgs::msg::PoseWithCovariance matrixToPoseWithCovariance(const Eigen::Matrix4f& transform,
                                                                      const Eigen::Matrix<double, 6, 6>& covariance)
    {
        geometry_msgs::msg::PoseWithCovariance pose_cov_msg;

        pose_cov_msg.pose.position.x = transform(0, 3);
        pose_cov_msg.pose.position.y = transform(1, 3);
        pose_cov_msg.pose.position.z = transform(2, 3);

        Eigen::Matrix3f rotation_matrix = transform.block<3, 3>(0, 0);
        Eigen::Quaternionf quaternion(rotation_matrix);

        pose_cov_msg.pose.orientation.x = quaternion.x();
        pose_cov_msg.pose.orientation.y = quaternion.y();
        pose_cov_msg.pose.orientation.z = quaternion.z();
        pose_cov_msg.pose.orientation.w = quaternion.w();

        pose_cov_msg.covariance.fill(0.0);

        double default_variance = 0.01;
        pose_cov_msg.covariance[0]  = covariance(0, 0); // x
        pose_cov_msg.covariance[7]  = covariance(1, 1); // y
        pose_cov_msg.covariance[14] = covariance(2, 2); // z
        pose_cov_msg.covariance[21] = covariance(3, 3); // roll
        pose_cov_msg.covariance[28] = covariance(4, 4); // pitch
        pose_cov_msg.covariance[35] = covariance(5, 5); // yaw

        return pose_cov_msg;
    }

    void findNearestOdom(const rclcpp::Time& stamp, std::deque<nav_msgs::msg::Odometry> odom_queue, Eigen::Matrix4f& current_pose)
    {
        double closest_dt = 1000.0;
        int closest_idx = -1;

        for (size_t i = 0; i < odom_queue.size(); ++i) {
            double dt = std::abs((stamp - odom_queue[i].header.stamp).seconds());
            if (dt < closest_dt) {
                closest_dt = dt;
                closest_idx = i;
            }
        }

        if (closest_idx != -1) {
            current_pose = odomMsgToMatrix(odom_queue[closest_idx]);

            while (odom_queue.size() > closest_idx + 5)
                odom_queue.pop_front();
        }
    }

    void voxelFilter(pcl::PointCloud<pcl::PointXYZ>::Ptr input_cloud,
                     pcl::PointCloud<pcl::PointXYZ>::Ptr output_cloud,
                     float leaf_size)
    {
        pcl::VoxelGrid<pcl::PointXYZ> downSizeFilter;
        downSizeFilter.setLeafSize(leaf_size, leaf_size, leaf_size);
        downSizeFilter.setInputCloud(input_cloud);
        downSizeFilter.filter(*output_cloud);
    }

    void cropFilter(pcl::PointCloud<pcl::PointXYZ>::Ptr input_cloud,
                    pcl::PointCloud<pcl::PointXYZ>::Ptr output_cloud,
                    const Eigen::Vector3d& min_point,
                    const Eigen::Vector3d& max_point)
    {
        pcl::PassThrough<pcl::PointXYZ> pass;
        pass.setInputCloud(input_cloud);
        pass.setFilterFieldName("x");
        pass.setFilterLimits(min_point[0], max_point[0]);
        pass.filter(*output_cloud);

        pass.setInputCloud(output_cloud);
        pass.setFilterFieldName("y");
        pass.setFilterLimits(min_point[1], max_point[1]);
        pass.filter(*output_cloud);

        pass.setInputCloud(output_cloud);
        pass.setFilterFieldName("z");
        pass.setFilterLimits(min_point[2], max_point[2]);
        pass.filter(*output_cloud);
    }
};

}