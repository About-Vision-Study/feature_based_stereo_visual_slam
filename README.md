# visual_slam

ROS 2 visual SLAM (stereo / dual camera) with ORB features, stereo 3D map-point creation, GTSAM pose refinement, loop closing on the iSAM2 global graph, and lightweight background local mapping. GPS (`NavSatFix`) can be consumed as an evaluation-only ground truth aligned to the SLAM map frame.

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
| **`modules/features/`** | `OrbExtractor`, `BfStereoTriangulator`, `DenseStereoMapper` | ORB extraction; BF-Hamming stereo matching + triangulation; SGBM dense debug clouds (visualization only). |
| **`modules/refine/`** | `Submap`(+`SubmapRefinerFactory`), `PoseOptimization`, `GlobalGraph`, `ba_factors.hpp` | Sliding-window local BA, motion-only BA tracking, iSAM2 global graph with loop-closure BetweenFactors, shared GTSAM factors. |
| **`modules/loop/`** | `LoopDetector` | Loop-closure detection (radius candidate search → ORB map-point matching → PnP-RANSAC verification → relative-pose constraint) and appearance-based global relocalization for a lost tracker (frame descriptors vs all map points → keyframe voting → PnP-RANSAC). |
| **`modules/map/`** | `InMemoryMapStore` | Mutex-guarded `IMapStore` implementation shared by both threads. |
| **`modules/camera/`** | `StereoRectifier` | Calibration ownership + rectification; single owner of P_left/P_right. |
| **`pipeline/`** | `TrackingFrontend`, `LocalMapping`, `Initialization` | Per-frame tracking flow, the mapping thread, and stereo bootstrap — wired to interfaces only. |
| **`ros/`** | `RosNode`, `assembly.cpp`, `params/*_params.hpp`, `OutputPublisher`, `StereoDebugVisualizer` | ROS wiring: subscription/sync, per-module parameter loaders, odometry/TF/debug publishing, and the concrete-module assembly point. |

## Swapping a module

Example — replacing ORB with another feature extractor:

1. Implement `tracking::IFeatureExtractor` under `modules/features/`
   (e.g. `superpoint_extractor.{hpp,cpp}`), add the `.cpp` to `CMakeLists.txt`.
2. Add a parameter loader for it under `ros/params/` if it needs config
   (declare parameters via `params::declareAndGet()` so shared names stay
   order-independent).
3. Change the one line in `assembleSlamComponents()` (`ros/assembly.cpp`)
   that constructs `OrbExtractor`.

The same recipe applies to `IStereoTriangulator` (stereo matching),
`ILocalRefinerFactory` (submap/local BA — note it is a *factory*: refiners are
created per call so the tracking and mapping threads never share mutable
state), and `IMapStore` (map storage). Non-binary descriptors also require
revisiting the Hamming-distance thresholds used by the matching stages.

## Threads

- **Main / executor**: stereo image callback → rectification → feature
  extraction → initialization (until done) → pose tracking (motion prediction
  + motion-only BA) → keyframe selection/enqueue.
- **Local mapping thread** (`LocalMapping::run()`): consumes queued keyframes,
  matches/fuses local map points, triangulates new stereo map points, runs
  sliding-window local BA (full or pose-only per
  `submapping.ba.optimize_landmarks`), updates the iSAM2 global graph, and
  publishes debug/dense clouds.

There is **no** dedicated tracking thread; tracking runs synchronously in the
image callback. The two threads share the `IMapStore` (thread-safe) and the
initialization state (guarded by a mutex).

## Stereo pipeline (callback)

1. Wait until stereo projection matrices `tracking.rectification.left.p` and `tracking.rectification.right.p` are available.
2. **Not initialized**: ORB on both images → left/right descriptor matching → stereo depth from projection matrices → depth/median filtering → first keyframe + initial map points (processed on the mapping thread; retried until it succeeds).
3. **Initialized**: constant-velocity motion prediction → current stereo 3D points → active-submap 3D matching → coarse point-to-point pose refinement → motion-only BA. If coarse 3D tracking is rejected, projection tracking is used as a fallback.
4. A new keyframe is queued when tracked correspondences or visible map points are low, feature overlap drops, enough new stereo 3D points are available, or the view direction changes.
5. The mapping thread filters new stereo map points by depth, inserts observations, fuses duplicate local map points, runs local BA, and folds the keyframe into the global graph.

## Parameters

See **`config/visual_slam.param.yaml`** for the full list. Loading is split
per module under `include/visual_slam/ros/params/` (one `load*Params()` per
module). Notable groups:

- **Node/IO**: `debug_mode`, `qos.{history_policy,reliability_policy}`, `input.left_cam_topic`, `input.right_cam_topic`, `output.*`
- **Stereo**: `tracking.stereo.sync_queue_size`, `tracking.stereo.min_matches`, `tracking.stereo.min_initial_map_points`, `tracking.stereo.max_vertical_disparity_px`, `tracking.stereo.max_descriptor_distance`, `tracking.stereo.init.{min_depth_m,max_depth_m,median_span_ratio}`, `tracking.stereo.{disparity_sigma_px,max_depth_uncertainty_ratio}`
- **Tracking**: `tracking.min_feature_count`, `tracking.orb.*`, `tracking.stereo_vo.min_correspondences`, `tracking.motion_prediction.*`, `tracking.coarse_tracking.*`
- **Calibration**: `tracking.rectification.enable`, `tracking.rectification.left.p`, `tracking.rectification.right.p`
- **Keyframe / submap**: `keyframe.{min_tracked_correspondences,min_visible_map_points,min_new_map_points,min_feature_overlap_ratio,view_change_deg}`, `submapping.window_size`, `submapping.window_hysteresis_margin`, `submapping.max_pending_keyframes`, `submapping.ba.*`, `submapping.merge.*`
- **Global graph**: `global_graph.{enabled,use_projection_factors,odometry_translation_sigma_m,odometry_rotation_sigma_deg,projection_sigma_px,huber_k,prior_sigma,update_every_n_keyframes,loop_translation_sigma_m,loop_rotation_sigma_deg,loop_huber_k,loop_extra_update_iterations}`
- **Loop closure**: `loop_closure.{enabled,min_keyframe_gap,search_radius_m,max_candidates,max_descriptor_distance,descriptor_ratio,min_matches,pnp_reprojection_error_px,pnp_iterations,pnp_min_inliers,pnp_min_inlier_ratio,max_correction_m,max_correction_deg,cooldown_keyframes}`
- **Relocalization**: `loop_closure.relocalization.{enabled,min_inliers,max_distance_from_candidate_m}`, `global_graph.{odometry_jump_threshold_m,odometry_jump_sigma_scale}`
- **Ground truth**: `input.gps_fix_topic`, `ground_truth.min_heading_distance_m`, `output.ground_truth_path_topic`
- **Dense debug map**: `dense_map.{enabled,max_points_per_keyframe,min_depth_m,max_depth_m,publish_every_n_keyframes,voxel_size_m}`

## Outputs / visualization

`output.odometry_topic` (`nav_msgs/Odometry` + map→base_link TF) is always
published. Everything below is gated by `debug_mode: true` and disabled when
its topic string is empty:

| Topic param | Message |
|-------------|---------|
| `output.map_points_topic` | `sensor_msgs/PointCloud2` — active local map points |
| `output.global_map_points_topic` | `sensor_msgs/PointCloud2` — all retained map points |
| `output.keyframe_poses_topic` | `geometry_msgs/PoseArray` — keyframe camera poses |
| `output.graph_markers_topic` | `visualization_msgs/MarkerArray` — global-graph nodes + odometry edges |
| `output.dense_map_points_topic` | `sensor_msgs/PointCloud2` — accumulated per-keyframe SGBM dense cloud, re-transformed with optimized poses |
| `output.orb_debug_image_topic` | `sensor_msgs/Image` — **left \| right** BGR panel with ORB keypoints |
| `output.projection_debug_image_topic` | `sensor_msgs/Image` — left overlay of detected features vs projected map points |
| `output.keyframe_path_topic` | `nav_msgs/Path` — full optimized keyframe trajectory (rewritten by loop closures) |

Always-on (not gated by `debug_mode`):

| Topic param | Message |
|-------------|---------|
| `output.path_topic` | `nav_msgs/Path` — online estimated trajectory |
| `output.ground_truth_path_topic` | `nav_msgs/Path` — GPS ground truth in the map frame (first fix = origin, initial heading = +x) |

## Loop closing

`LoopDetector` (`modules/loop/`) runs on the LocalMapping thread after each
keyframe: past keyframes at least `loop_closure.min_keyframe_gap` older and
within `loop_closure.search_radius_m` of the current pose are candidates;
each candidate's map points are ORB-matched against the current keyframe and
verified with PnP-RANSAC. An accepted closure becomes a robust
`BetweenFactor` in the iSAM2 pose graph and forces an immediate optimization;
the resulting per-keyframe pose deltas are written back to the map (keyframes
+ the landmarks they created) and the tracking frontend re-anchors itself to
the corrected map on the next frame.

## Relocalization

When tracking has been lost for several consecutive frames the frontend runs
appearance-based global relocalization (`LoopDetector::relocalize`): the
frame's ORB descriptors are matched against every map point, matched points
vote for the keyframes observing them, and the top-voted keyframes are
verified with PnP-RANSAC (`loop_closure.relocalization.min_inliers`
consensus required). On success the tracking pose is replaced and the active
submap window is re-pointed at the relocalized area. The pose jump this
creates between consecutive keyframes is detected by the global graph
(`global_graph.odometry_jump_threshold_m`) and its odometry factor is
de-weighted (`odometry_jump_sigma_scale`) so the false "motion" cannot
constrain the pose graph — the loop closure that typically follows pins the
revisited area properly instead.

## Evaluating against GPS ground truth

The node logs a running `SLAM vs GPS ground truth: ... rmse=...` line while
running. For offline evaluation, record the SLAM output and compare it with
the GPS track of the original bag:

```bash
ros2 bag record -o result_bag /visual_slam/tracking/odom /visual_slam/global_graph/keyframe_path
python3 scripts/evaluate_trajectory.py \
  --result-bag result_bag \
  --kitti-bag ~/data/kitti/2011_09_30/2011_09_30_drive_0027_sync_bag \
  --plot trajectory.png
```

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
