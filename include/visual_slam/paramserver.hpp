#pragma once
// ros library
#include <rclcpp/rclcpp.hpp>
#include <rmw/types.h>
// std library
#include <string>
#include <Eigen/Dense>

class ParamServer
{
public:
    bool debug_mode_;

    std::string historyPolicy_;
    std::string reliabilityPolicy_;

    std::string input_lidar_topic_;
    std::string input_cam_topic_;
    std::string input_fix_topic_;
    std::string input_imu_topic_;

    std::string output_odometry_topic_;
    std::string output_pose_topic_;

    double gravity_;

    ParamServer(rclcpp::Node * node)
    {
        //
        node->declare_parameter<bool>("debug_mode", true);
        node->get_parameter("debug_mode", debug_mode_);
        // QOS Param
        node->declare_parameter<std::string>("qos.history_policy", "history_keep_last");
        node->get_parameter("qos.history_policy", historyPolicy_);
        node->declare_parameter<std::string>("qos.reliability_policy", "reliability_reliable");
        node->get_parameter("qos.reliability_policy", reliabilityPolicy_);

        // Topic Params
        node->declare_parameter<std::string>("input.lidar_topic", "/lidar_points");
        node->get_parameter("input.lidar_topic", input_lidar_topic_);
        node->declare_parameter<std::string>("input.cam_topic", "/image");
        node->get_parameter("input.cam_topic", input_cam_topic_);
        node->declare_parameter<std::string>("input.fix_topic", "/fix");
        node->get_parameter("input.fix_topic", input_fix_topic_);
        node->declare_parameter<std::string>("input.imu_topic", "/imu");
        node->get_parameter("input.imu_topic", input_imu_topic_);

        node->declare_parameter<std::string>("output.odometry_topic", "/lidar_inertial/odometry");
        node->get_parameter("output.odometry_topic", output_odometry_topic_);
        node->declare_parameter<std::string>("output.pose_topic", "/lidar_inertial/pose_with_covariance");
        node->get_parameter("output.pose_topic", output_pose_topic_);

        // IMU Params
        node->declare_parameter<double>("imu.gravity", 9.81);
        node->get_parameter("imu.gravity", gravity_);
    }

    rclcpp::QoS paramQosPolicy(const std::string &history_policy, const std::string &reliability_policy)
    {
        rmw_qos_profile_t qos_profile = rmw_qos_profile_default;

        if (history_policy == "history_keep_last") {
            qos_profile.history = RMW_QOS_POLICY_HISTORY_KEEP_LAST;
        } else if (history_policy == "history_keep_all") {
            qos_profile.history = RMW_QOS_POLICY_HISTORY_KEEP_ALL;
        }

        if (reliability_policy == "reliability_reliable") {
            qos_profile.reliability = RMW_QOS_POLICY_RELIABILITY_RELIABLE;
        } else if (reliability_policy == "reliability_best_effort") {
            qos_profile.reliability = RMW_QOS_POLICY_RELIABILITY_BEST_EFFORT;
        }

        qos_profile.depth = 5;

        return rclcpp::QoS(rclcpp::QoSInitialization(qos_profile.history, qos_profile.depth), qos_profile);
    }
};