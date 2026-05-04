# visual_slam

ROS 2 visual SLAM (stereo / dual camera) with ORB features, stereo triangulation for initialization, motion-only pose refinement, and background mapping + loop closure.

## Architecture

| Layer | Role |
|--------|------|
| **`RosNode`** | Subscribes to left/right images (`message_filters` approximate-time sync), left/right `CameraInfo`, optional IMU. Runs **tracking + initialization** in the stereo callback. Publishes odometry, pose, debug map, ORB overlay, pose-graph markers. |
| **`visual_slam::tracking::Feature`** | ORB on left, or stereo ORB on both; side-by-side ORB debug image when enabled. |
| **`visual_slam::tracking::Initialization`** | First-frame stereo triangulation into initial map points + first keyframe. |
| **`visual_slam::tracking::PoseOptimization`** | Map–image descriptor matching, Huber motion BA, optional `solvePnPRansac` fallback; optional GTSAM IMU preintegration for pose **prediction** when enabled. |
| **`visual_slam::map::GlobalMap`** | Keyframes, map points, pose-graph edges. |
| **`visual_slam::map::Keyframe`** | Map record + distance-based “create next keyframe” helper. |
| **`visual_slam::map::Submap`** | Sliding-window style local refinement (separate thread). |
| **`visual_slam::map::Loop`** | Loop detection + LM pose-graph optimization (separate thread). |

## Threads

- **Main / executor**: stereo image callback → feature extraction → initialization (until done) → pose tracking.
- **Submapping thread**: periodic `Submap::runFullBundleAdjustment`.
- **Loop closing thread**: periodic `Loop::runOnce`.

There is **no** dedicated tracking thread; tracking runs synchronously in the image callback.

## Stereo pipeline (callback)

1. Wait until stereo projection `P_left`, `P_right` are available (see **Projection** below).
2. **Not initialized**: `extractStereo` → `Initialization::tryStereoFirstKeyframe` (LR match + `cv::triangulatePoints`).
3. **Initialized**: `extractLeft` (or `extractStereo` if ORB debug is enabled) → `PoseOptimization::processLeftFrame` → optional new `Keyframe` by travel distance.

## Projection (two cameras)

`stereo.projection.source` in `config/visual_slam.param.yaml`:

| Value | Meaning |
|--------|---------|
| **`camera_info`** (default) | `P_left` / `P_right` from each message’s `CameraInfo.p` (or `K` with identity extrinsic when `P` is empty). Typical for **rectified** stereo bags. |
| **`param_extrinsic`** | `P_left = K_left [I \| 0]`, `P_right = K_right [R \| t]` using **intrinsics from both `CameraInfo.k`** and **extrinsic** `stereo.right_in_left.*`: same optical-frame convention \(p_\text{right} = R\,p_\text{left} + t\) (meters for `t`). Use when you trust your calibration more than the published `P` matrices. |

If `param_extrinsic` is used, set a non-negligible baseline in `tx,ty,tz`; near-zero translation makes triangulation ill-conditioned.

## IMU (optional)

- `tracking.use_imu_preintegration: false` (**default**): pose prediction uses the **previous frame pose** (visual-only). No IMU subscription.
- `true`: subscribe to `input.imu_topic` and use GTSAM preintegration between frames for the **predicted** pose before motion BA.

## Parameters

See **`config/visual_slam.param.yaml`** for the full list. Notable groups:

- **Input**: `input.left_cam_topic`, `input.right_cam_topic`, `input.left_camera_info_topic`, `input.right_camera_info_topic`, `input.imu_topic`
- **Stereo**: `stereo.sync_queue_size`, `stereo.min_matches`, `stereo.min_initial_map_points`, `stereo.max_vertical_disparity_px`, `stereo.projection.source`, `stereo.right_in_left.{qw,qx,qy,qz,tx,ty,tz}`
- **Tracking**: `tracking.min_feature_count`, `tracking.camera.{fx,fy,cx,cy}` (fallback before `CameraInfo`), `tracking.use_imu_preintegration`
- **Keyframe / map / loop**: `keyframe.distance_m`, `submapping.window_size`, `loop.*`
- **IMU gravity**: `imu.gravity`

## Debug / visualization

| Topic param | Message |
|-------------|---------|
| `output.map_points_topic` | `sensor_msgs/PointCloud2` |
| `output.pose_graph_marker_topic` | `visualization_msgs/MarkerArray` |
| `output.orb_debug_image_topic` | `sensor_msgs/Image` — **left \| right** BGR panel with ORB keypoints (only published if non-empty string). |

## Build

```bash
cd /path/to/ros2_ws
source /opt/ros/$ROS_DISTRO/setup.bash
colcon build --packages-select visual_slam
```

## Run

```bash
ros2 launch visual_slam visual_slam.launch.xml
```

Optional: `param_file`, `use_sim_time`, `rviz_config` (see `launch/visual_slam.launch.xml`).

## Map dump on shutdown

On node destruction, a snapshot is written under `output.map_save_directory` (or `./visual_slam_map_dumps` if empty), in a `shutdown_YYYYMMDD_HHMMSS` folder (`pose_graph_nodes.txt`, `pose_graph_edges.txt`, `global_map_points.txt`). Implemented in `map_io`.

## Source layout

```text
include/visual_slam/
├── ros_node.hpp
├── paramserver.hpp
├── utils.hpp
├── map_io.hpp
├── slam_types.hpp          # thin aliases → visual_slam::map
├── map/
│   ├── types.hpp           # Frame, MapPoint, PoseGraphEdge
│   ├── keyframe.hpp
│   ├── global_map.hpp
│   ├── submap.hpp
│   └── loop.hpp
└── tracking/
    ├── feature.hpp
    ├── initialization.hpp
    └── pose_optimization.hpp

src/
├── ros_node.cpp
├── visual_slam_node.cpp
├── map_io.cpp
├── map/
│   ├── global_map.cpp
│   ├── keyframe.cpp
│   ├── submap.cpp
│   └── loop.cpp
└── tracking/
    ├── feature.cpp
    ├── initialization.cpp
    └── pose_optimization.cpp

config/visual_slam.param.yaml
launch/visual_slam.launch.xml
```

## License

See `package.xml` (Apache 2.0).
