# visual_slam

ROS 2 visual SLAM (stereo / dual camera) with ORB features, stereo 3D map-point creation, GTSAM pose refinement, and lightweight background local mapping.

## Architecture

The code is layered so that every algorithm stage is replaceable behind an
interface in `core/interfaces/`. The dependency rule: **implementations in
`modules/` only include `core/`; the pipeline only sees interfaces; ROS types
stay in `ros/` and the pipeline boundary.** Concrete implementations are named
in exactly one place — `assembleSlamComponents()` (`ros/assembly.cpp`) — so
swapping a module is a one-line change there plus the new implementation.

| Layer | Contents | Role |
|--------|----------|------|
| **`core/`** | `types.hpp`, `keyframe.hpp`, `interfaces/` | Shared vocabulary (Frame, MapPoint, Keyframe) and the four swap-point interfaces: `IFeatureExtractor`, `IStereoTriangulator`, `ILocalRefiner`(+`Factory`), `IMapStore`. |
| **`modules/features/`** | `OrbExtractor`, `BfStereoTriangulator`, `DenseStereoMapper` | ORB extraction; BF-Hamming stereo matching + triangulation; SGBM dense debug clouds. |
| **`modules/refine/`** | `Submap`(+`SubmapRefinerFactory`), `PoseOptimization`, `GlobalGraph`, `ba_factors.hpp` | Sliding-window local BA, motion-only BA tracking, iSAM2 global graph, shared GTSAM factors. |
| **`modules/map/`** | `InMemoryMapStore` | Mutex-guarded `IMapStore` implementation shared by both threads. |
| **`modules/camera/`** | `StereoRectifier` | Calibration ownership + rectification; single owner of P_left/P_right. |
| **`pipeline/`** | `TrackingFrontend`, `LocalMapping`, `Initialization` | Per-frame tracking flow, the mapping thread, and stereo bootstrap — wired to interfaces only. |
| **`ros/`** | `RosNode`, `assembly.cpp`, `params/*_params.hpp`, `OutputPublisher`, `StereoDebugVisualizer` | ROS wiring: subscription/sync, per-module parameter loaders, odometry/TF/debug publishing, and the concrete-module assembly point. |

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

`src/` mirrors `include/visual_slam/` one-to-one.

```text
include/visual_slam/
├── core/                        # stable contracts — depend on this freely
│   ├── types.hpp                # Frame, MapPoint, StereoFeaturePoint, Observation
│   ├── keyframe.hpp
│   └── interfaces/
│       ├── feature_extractor.hpp    # IFeatureExtractor
│       ├── stereo_triangulator.hpp  # IStereoTriangulator
│       ├── local_refiner.hpp        # ILocalRefiner + ILocalRefinerFactory
│       └── map_store.hpp            # IMapStore
├── modules/                     # implementations — include core/ only
│   ├── features/                # orb_extractor, bf_stereo_triangulator,
│   │                            # dense_stereo_mapper, feature_utils
│   ├── refine/                  # submap (+factory), pose_optimization,
│   │                            # global_graph, ba_factors, submap_utils
│   ├── map/                     # inmemory_map_store
│   └── camera/                  # stereo_rectifier, calibration_utils
├── pipeline/                    # flow — sees interfaces only
│   ├── tracking_frontend.hpp
│   ├── local_mapping.hpp
│   └── initialization.hpp (+ initialization_utils.hpp)
└── ros/                         # ROS boundary
    ├── ros_node.hpp
    ├── assembly.hpp             # assembleSlamComponents(): the one place
    │                            # that names concrete implementations
    ├── params/                  # one parameter loader per module
    ├── output_publisher.hpp (+ output_utils.hpp)
    └── debug/stereo_debug_visualizer.hpp

config/visual_slam.param.yaml
launch/visual_slam.launch.xml
```

## License

See `package.xml` (Apache 2.0).
