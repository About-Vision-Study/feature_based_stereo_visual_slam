# visual_slam

ROS 2 visual SLAM (stereo / dual camera) with ORB features, stereo 3D map-point creation, GTSAM pose refinement, and lightweight background local mapping.

## Architecture

| Layer | Role |
|--------|------|
| **`RosNode`** | Subscribes to left/right images (`message_filters` approximate-time sync). Runs tracking + initialization in the stereo callback. Publishes odometry, map points, ORB overlay, and projection debug images. |
| **`visual_slam::tracking::Feature`** | ORB extraction, left/right stereo feature matching, and stereo 3D point creation. |
| **`visual_slam::tracking::Initialization`** | First-frame stereo triangulation into initial map points + first keyframe. |
| **`visual_slam::tracking::PoseOptimization`** | Matches current stereo 3D points to the active submap, runs coarse point-to-point pose refinement, then GTSAM motion-only BA. Falls back to projection tracking when coarse 3D tracking is unavailable. |
| **`visual_slam::map::GlobalMap`** | Keyframes and map points. |
| **`visual_slam::map::Keyframe`** | Map record + keyframe decision helper based on tracked correspondences, visible map points, feature overlap, new stereo points, and view change. |
| **`visual_slam::map::Submap`** | Active local map selection, existing map-point matching, point fusion/culling, and sliding-window pose-only local BA. |

## Threads

- **Main / executor**: stereo image callback → feature extraction → initialization (until done) → pose tracking.
- **Local mapping thread**: consumes queued keyframes, matches/fuses local map points, creates filtered stereo map points, and runs pose-only local BA.

There is **no** dedicated tracking thread; tracking runs synchronously in the image callback.

## Stereo pipeline (callback)

1. Wait until stereo projection matrices `tracking.rectification.left.p` and `tracking.rectification.right.p` are available.
2. **Not initialized**: ORB on both images → left/right descriptor matching → stereo depth from projection matrices → depth/median filtering → first keyframe + initial map points.
3. **Initialized**: current stereo 3D points → active-submap 3D matching → coarse point-to-point pose refinement → motion-only BA. If coarse 3D tracking is rejected, projection tracking is used as a fallback.
4. A new keyframe is queued when tracked correspondences or visible map points are low, feature overlap drops, enough new stereo 3D points are available, or the view direction changes.
5. Local mapping filters new stereo map points by depth, inserts observations, fuses duplicate local map points, and optionally runs local pose-only BA.

## Parameters

See **`config/visual_slam.param.yaml`** for the full list. Notable groups:

- **Input**: `input.left_cam_topic`, `input.right_cam_topic`
- **Stereo**: `tracking.stereo.sync_queue_size`, `tracking.stereo.min_matches`, `tracking.stereo.min_initial_map_points`, `tracking.stereo.max_vertical_disparity_px`, `tracking.stereo.max_descriptor_distance`, `tracking.stereo.init.{min_depth_m,max_depth_m,median_span_ratio}`
- **Tracking**: `tracking.min_feature_count`, `tracking.orb.*`, `tracking.stereo_vo.min_correspondences`, `tracking.coarse_tracking.*`
- **Calibration**: `tracking.rectification.enable`, `tracking.rectification.left.p`, `tracking.rectification.right.p`
- **Keyframe / map**: `keyframe.{min_tracked_correspondences,min_visible_map_points,min_new_map_points,min_feature_overlap_ratio,view_change_deg}`, `submapping.window_size`, `submapping.ba.*`, `submapping.merge.*`

## Debug / visualization

| Topic param | Message |
|-------------|---------|
| `output.map_points_topic` | `sensor_msgs/PointCloud2` — active local map points |
| `output.global_map_points_topic` | `sensor_msgs/PointCloud2` — all retained map points |
| `output.keyframe_poses_topic` | `geometry_msgs/PoseArray` — keyframe camera poses |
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
│   ├── types.hpp           # Frame, MapPoint, StereoFeaturePoint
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
