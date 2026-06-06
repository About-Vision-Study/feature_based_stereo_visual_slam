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
find_package(PCL REQUIRED)
find_package(pcl_conversions REQUIRED)
find_package(GTSAM REQUIRED)

set(CMAKE_MODULE_PATH ${CMAKE_MODULE_PATH} "/usr/share/cmake/geographiclib/")
find_package(GeographicLib REQUIRED)

include_directories(
  lib
  include
  ${EIGEN3_INCLUDE_DIRS}
  ${PCL_INCLUDE_DIRS}
  ${OpenCV_INCLUDE_DIRS}
)

link_directories(
  lib
  ${PCL_LIBRARY_DIRS}
)

if(BUILD_TESTING)
  find_package(ament_lint_auto REQUIRED)
  set(ament_cmake_copyright_FOUND TRUE)
  set(ament_cmake_cpplint_FOUND TRUE)
  ament_lint_auto_find_test_dependencies()
endif()

add_executable(${PROJECT_NAME}_node
  src/map_io.cpp
  src/map/global_map.cpp
  src/map/keyframe.cpp
  src/map/submap.cpp
  src/map/loop.cpp
  src/debug/stereo_debug_visualizer.cpp
  src/tracking/feature.cpp
  src/tracking/initialization.cpp
  src/tracking/pose_optimization.cpp
  src/ros_node.cpp
  src/visual_slam_node.cpp
)

ament_target_dependencies(${PROJECT_NAME}_node
  rclcpp
  sensor_msgs
  geometry_msgs
  nav_msgs
  visualization_msgs
  cv_bridge
  pcl_conversions
  message_filters
  rclcpp_components
  tf2
  tf2_ros
)

target_link_libraries(${PROJECT_NAME}_node
  ${PCL_LIBRARIES}
  ${GeographicLib_LIBRARIES}
  ${OpenCV_LIBS}
  Eigen3::Eigen
  gtsam
)

install(
  DIRECTORY "include/"
  DESTINATION include
)

install(TARGETS ${PROJECT_NAME}_node
  DESTINATION lib/${PROJECT_NAME}
)

install(
  DIRECTORY include launch config rviz
  DESTINATION share/${PROJECT_NAME}
)

ament_package()
