# visual_slam

ROS 2 visual SLAM (stereo / dual camera) with ORB features, stereo triangulation for initialization, motion-only pose refinement, and background mapping + loop closure.

## Architecture

| Layer | Role |
|--------|------|
| **`RosNode`** | Subscribes to left/right images (`message_filters` approximate-time sync), left/right `CameraInfo`, optional IMU. Runs **tracking + initialization** in the stereo callback. Publishes odometry, pose, debug map, ORB overlay, pose-graph markers. |
| **`visual_slam::tracking::Feature`** | ORB on left, or stereo ORB on both; side-by-side ORB debug image when enabled. |
| **`visual_slam::tracking::Initialization`** | First-frame stereo triangulation into initial map points + first keyframe. |
| **`visual_slam::tracking::PoseOptimization`** | **Stereo visual odometry** (optional): 3D from previous-frame L/R triangulation + temporal L–L ORB + Huber motion BA; always falls back to **map–left** descriptor matching if stereo history is missing or too few matches. Optional GTSAM IMU preintegration for pose **prediction** when enabled. |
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
3. **Initialized** (see **Stereo visual odometry** below): `extractStereo` when `tracking.stereo_vo.enable` is true (or when ORB debug is on) → `PoseOptimization::processStereoTrackingFrame`; otherwise `extractLeft` → `processLeftFrame` → optional new `Keyframe` by travel distance.

## Stereo visual odometry (two-frame, sparse)

When `tracking.stereo_vo.enable: true` (default), each frame after map initialization:

1. **ORB on both** left and right images (same as initialization).
2. **Previous frame** (t−1): match **left↔right** descriptors, keep epipolar-consistent pairs, **`cv::triangulatePoints(P_left, P_right, …)`** → 3D in the **left camera at t−1** (rectified optical frame, +Z forward).
3. **World 3D**: `P_w = T_{c_{t-1} \leftarrow w} \, P_\text{cam} = \texttt{pose\_prior}^{-1} \, P_\text{cam}` where `pose_prior` is the **left camera** world→camera transform at the end of the **previous** image (i.e. “where the vehicle was” for the last processed stereo pair).
4. **Current frame** (t): **temporal** left↔left ORB match (t−1 → t). Each match gives a **3D point in the map** and a **2D** observation in the current left image → the same **Huber motion-only BA** (and PnP fallback) as the monocular path.
5. If there are not enough stereo-VO correspondences (new node, fast motion, occlusion), the node **falls back** to the original **map descriptor** pipeline (`map` point ORB match on the left image only).
6. The current stereo is **buffered** for the next timestep.

**Why this is “stereo VO”:** scale comes from the **fixed-baseline** `P` at every step, not from monocular structure-from-motion. The first frame after initialization has no t−1 buffer, so it uses **map** tracking only; from the second frame on, true two-frame stereo constraints are used when available.

**Tuning:** `tracking.stereo_vo.min_correspondences` (default 20), `tracking.stereo_vo.max_vertical_disparity_px` (epipolar band for L/R matches, same idea as `stereo.max_vertical_disparity_px` for init).

## Projection (two cameras)

`stereo.projection.source` in `config/visual_slam.param.yaml`:

| Value | Meaning |
|--------|---------|
| **`camera_info`** (default) | `P_left` / `P_right` from each message’s `CameraInfo.p` (or `K` with identity extrinsic when `P` is empty). Typical for **rectified** stereo bags. |
| **`param_extrinsic`** | `P_left = K_left [I \| 0]`, `P_right = K_right [R \| t]` using **intrinsics from both `CameraInfo.k`** and **extrinsic** `stereo.right_in_left.*`: same optical-frame convention \(p_\text{right} = R\,p_\text{left} + t\) (meters for `t`). Use when you trust your calibration more than the published `P` matrices. |

If `param_extrinsic` is used, set a non-negligible baseline in `tx,ty,tz`; near-zero translation makes triangulation ill-conditioned.

### Initialization map points look huge (e.g. thousands / tens of thousands)

Triangulation writes **3D in the left camera frame**. Numbers should look like **depth a few meters to ~100 m** for typical driving if **`P` matches the pixels** (same gray/color pair, **rectified** `image_rect*` + matching `camera_info`). Ridiculous coordinates usually mean **wrong `CameraInfo` for the image**, **`image_raw` + `P_rect` mismatch**, or **bad stereo matches** — fix topics first. After that, **`stereo.init.{min_depth_m,max_depth_m}`** clips absurd depths and **`stereo.init.median_span_ratio`** drops outliers whose depth is far from the median (see `Initialization`).

## IMU (optional)

- `tracking.use_imu_preintegration: false` (**default**): pose prediction uses the **previous frame pose** (visual-only). No IMU subscription.
- `true`: subscribe to `input.imu_topic` and use GTSAM preintegration between frames for the **predicted** pose before motion BA.

## Parameters

See **`config/visual_slam.param.yaml`** for the full list. Notable groups:

- **Input**: `input.left_cam_topic`, `input.right_cam_topic`, `input.left_camera_info_topic`, `input.right_camera_info_topic`, `input.imu_topic`
- **Stereo**: `stereo.sync_queue_size`, `stereo.min_matches`, `stereo.min_initial_map_points`, `stereo.max_vertical_disparity_px`, `stereo.init.{min_depth_m,max_depth_m,median_span_ratio}`, `stereo.projection.source`, `stereo.right_in_left.{qw,qx,qy,qz,tx,ty,tz}`
- **Tracking**: `tracking.min_feature_count`, `tracking.camera.{fx,fy,cx,cy}` (fallback before `CameraInfo`), `tracking.use_imu_preintegration`, `tracking.stereo_vo.{enable,max_vertical_disparity_px,min_correspondences}`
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
