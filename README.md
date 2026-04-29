# visual_slam

ROS 2 based visual SLAM package with three independent worker threads.

- Tracking thread
- Submapping thread
- Loop closing thread

## Pipeline

### Tracking thread
- Receive image and run OpenCV ORB feature extraction.
- Before initialization, gather multiple frames and run epipolar initialization using Essential matrix + triangulation.
- After initialization, match map-point descriptors to current ORB descriptors for projection tracking correspondences.
- Estimate camera pose with robust motion-only BA (Huber-weighted residual minimization).
- Build frame-to-frame pose prior with IMU preintegration.
- Register first keyframe after initial 3D map generation.
- Create keyframe every 1 meter.

### Submapping thread
- Build submap from latest keyframe + past 10 keyframes.
- Run full bundle adjustment stage for submap updates (hook implemented).
- Runs in a separate thread and does not require strict real-time.

### Loop closing thread
- Maintain global map as GTSAM pose graph.
- Manage keyframe poses as graph nodes.
- Detect revisit candidates and add loop constraints.
- Run loop closing and optimize with Levenberg-Marquardt.

## Parameters

`config/visual_slam.param.yaml`:

- `tracking.init.min_frames`
- `tracking.min_feature_count`
- `tracking.camera.fx`
- `tracking.camera.fy`
- `tracking.camera.cx`
- `tracking.camera.cy`
- `keyframe.distance_m`
- `submapping.window_size`
- `loop.min_inliers`
- `loop.candidate_distance_m`
- `loop.lm.max_iterations`
- `imu.gravity`

Debug visualization topics:
- `output.map_points_topic` (`sensor_msgs/PointCloud2`)
- `output.pose_graph_marker_topic` (`visualization_msgs/MarkerArray`)

## Build

```bash
colcon build --packages-select visual_slam
```

## Run

```bash
ros2 launch visual_slam visual_slam.launch.xml
```

## Source layout

```text
include/visual_slam/
├── ros_node.hpp
├── frontend.hpp
├── submapping.hpp
├── loop_closing.hpp
├── backend.hpp
├── slam_types.hpp
└── paramserver.hpp

src/
├── ros_node.cpp
├── frontend.cpp
├── submapping.cpp
├── loop_closing.cpp
├── backend.cpp
└── visual_slam_node.cpp
```