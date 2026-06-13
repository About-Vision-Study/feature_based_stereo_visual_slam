# visual_slam

ROS 2 visual SLAM (stereo / dual camera) with ORB features, stereo map-point creation, GTSAM motion-only pose refinement, and lightweight background submapping.

## Architecture

| Layer | Role |
|--------|------|
| **`RosNode`** | Subscribes to left/right images (`message_filters` approximate-time sync). Runs tracking + initialization in the stereo callback. Publishes odometry, map points, ORB overlay, and projection debug images. |
| **`visual_slam::tracking::Feature`** | ORB extraction and left/right stereo map-point creation. |
| **`visual_slam::tracking::Initialization`** | First-frame stereo triangulation into initial map points + first keyframe. |
| **`visual_slam::tracking::PoseOptimization`** | Projects active map points, matches descriptors against the current left image, and runs GTSAM motion-only BA. |
| **`visual_slam::map::GlobalMap`** | Keyframes and map points. |
| **`visual_slam::map::Keyframe`** | Map record + distance-based “create next keyframe” helper. |
| **`visual_slam::map::Submap`** | Sliding-window style local refinement (separate thread). |

## Threads

- **Main / executor**: stereo image callback → feature extraction → initialization (until done) → pose tracking.
- **Submapping thread**: periodic `Submap::runFullBundleAdjustment`.

There is **no** dedicated tracking thread; tracking runs synchronously in the image callback.

## Stereo pipeline (callback)

1. Wait until stereo projection matrices `tracking.rectification.left.p` and `tracking.rectification.right.p` are available.
2. **Not initialized**: ORB on both images → left/right descriptor matching → stereo depth from `P0/P1` or `P2/P3` → first keyframe + initial map points.
3. **Initialized**: project active map points into the current left image → descriptor match → GTSAM motion-only BA → optional new keyframe by travel distance.

## Parameters

See **`config/visual_slam.param.yaml`** for the full list. Notable groups:

- **Input**: `input.left_cam_topic`, `input.right_cam_topic`
- **Stereo**: `tracking.stereo.sync_queue_size`, `tracking.stereo.min_matches`, `tracking.stereo.min_initial_map_points`, `tracking.stereo.max_vertical_disparity_px`, `tracking.stereo.init.{min_depth_m,max_depth_m,median_span_ratio}`
- **Tracking**: `tracking.min_feature_count`, `tracking.orb.*`, `tracking.stereo_vo.min_correspondences`
- **Calibration**: `tracking.rectification.enable`, `tracking.rectification.left.p`, `tracking.rectification.right.p`
- **Keyframe / map**: `keyframe.distance_m`, `submapping.window_size`

## Debug / visualization

| Topic param | Message |
|-------------|---------|
| `output.map_points_topic` | `sensor_msgs/PointCloud2` |
| `output.dense_depth_points_topic` | `sensor_msgs/PointCloud2` — all valid dense stereo pixels using the tracking depth formula in `base_link` |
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

## Source layout

```text
include/visual_slam/
├── ros_node.hpp
├── paramserver.hpp
├── slam_types.hpp          # thin aliases → visual_slam::map
├── map/
│   ├── types.hpp           # Frame, MapPoint
│   ├── keyframe.hpp
│   ├── global_map.hpp
│   └── submap.hpp
└── tracking/
    ├── feature.hpp
    ├── initialization.hpp
    └── pose_optimization.hpp

src/
├── ros_node.cpp
├── visual_slam_node.cpp
├── map/
│   ├── global_map.cpp
│   ├── keyframe.cpp
│   └── submap.cpp
└── tracking/
    ├── feature.cpp
    ├── initialization.cpp
    └── pose_optimization.cpp

config/visual_slam.param.yaml
launch/visual_slam.launch.xml
```

## License

See `package.xml` (Apache 2.0).
