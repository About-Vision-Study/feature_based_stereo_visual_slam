cmake_minimum_required(VERSION 3.18)
project(visual_slam)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# find dependencies
find_package(ament_cmake REQUIRED)
find_package(rclcpp REQUIRED)
find_package(rclcpp_components REQUIRED)
find_package(sensor_msgs REQUIRED)
find_package(geometry_msgs REQUIRED)
find_package(nav_msgs REQUIRED)
find_package(visualization_msgs REQUIRED)
find_package(cv_bridge REQUIRED)
find_package(message_filters REQUIRED)
find_package(tf2 REQUIRED)
find_package(tf2_ros REQUIRED)
find_package(OpenCV REQUIRED)

find_package(Eigen3 REQUIRED)
set(EIGEN_INCLUDE_DIR "${EIGEN3_INCLUDE_DIRS}" CACHE PATH "Eigen include directory" FORCE)
find_package(Ceres 2.1 REQUIRED)

include_directories(
  lib
  include
  ${EIGEN3_INCLUDE_DIRS}
  ${OpenCV_INCLUDE_DIRS}
)

if(BUILD_TESTING)
  find_package(ament_lint_auto REQUIRED)
  set(ament_cmake_copyright_FOUND TRUE)
  set(ament_cmake_cpplint_FOUND TRUE)
  ament_lint_auto_find_test_dependencies()
endif()

add_executable(${PROJECT_NAME}_node
  src/core/image_utils.cpp
  src/core/map_store.cpp
  src/core/matching.cpp
  src/core/pnp.cpp

  src/optimization/ceres_costs.cpp
  src/optimization/ceres_pose_solver.cpp
  src/optimization/ceres_bundle_adjuster.cpp
  src/optimization/ceres_pose_graph.cpp

  src/frontend/stereo_rectifier.cpp
  src/frontend/orb_extractor.cpp
  src/frontend/bf_stereo_triangulator.cpp
  src/frontend/motion_model.cpp
  src/frontend/pose_tracker.cpp
  src/frontend/tracking_frontend.cpp

  src/backend/submap.cpp
  src/backend/local_bundle_adjustment.cpp
  src/backend/pnp_loop_detector.cpp
  src/backend/local_mapping.cpp
  src/backend/dense_map.cpp

  src/ros/params.cpp
  src/ros/debug_visualizer.cpp
  src/ros/gps_ground_truth.cpp
  src/ros/output_publisher.cpp
  src/ros/ros_node.cpp
  src/ros/visual_slam_node.cpp
)

ament_target_dependencies(${PROJECT_NAME}_node
  rclcpp
  sensor_msgs
  geometry_msgs
  nav_msgs
  visualization_msgs
  cv_bridge
  message_filters
  rclcpp_components
  tf2
  tf2_ros
)

target_link_libraries(${PROJECT_NAME}_node
  ${OpenCV_LIBS}
  Eigen3::Eigen
  Ceres::ceres
)

install(
  DIRECTORY "include/"
  DESTINATION include
)

install(TARGETS ${PROJECT_NAME}_node
  DESTINATION lib/${PROJECT_NAME}
)

install(PROGRAMS
  scripts/pointcloud_pub.py
  scripts/evaluate_trajectory.py
  DESTINATION lib/${PROJECT_NAME}
)

install(
  DIRECTORY include launch config rviz
  DESTINATION share/${PROJECT_NAME}
)

ament_package()
