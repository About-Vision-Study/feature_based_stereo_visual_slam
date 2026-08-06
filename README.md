# visual_slam

ROS 2 visual SLAM (stereo / dual camera) with ORB features, stereo 3D map-point creation, GTSAM pose refinement, loop closing on the iSAM2 global graph, and lightweight background local mapping. GPS (`NavSatFix`) can be consumed as an evaluation-only ground truth aligned to the SLAM map frame.

## Architecture

The code is organized around how often each part is expected to change:

- **`frontend/`** — odometry estimation. This is the part that gets swapped
  and re-tuned often, so the feature stage sits behind two small interfaces
  (`IFeatureExtractor`, `IStereoTriangulator`) whose concrete implementations
  are chosen in one place (`makeFeatureExtractor()` /
  `makeStereoTriangulator()` in `ros/ros_node.cpp`).
- **`backend/`** — mapping and global consistency. Concrete classes, no
  interfaces: the planned changes here (different loop detection, 3DGS
  fitting, post-loop map correction) are additions around `LoopDetector` /
  `GlobalGraph`, not wholesale replacements.
- **`core/`** — shared vocabulary and utilities used by both sides.
- **`ros/`** — everything that touches ROS: node wiring, parameter loading
  (one file: `ros/params.hpp`), publishing, debug visualization.

| Layer | Contents | Role |
|--------|----------|------|
| **`core/`** | `types.hpp`, `keyframe.hpp`, `map_store.hpp`, `feature_utils.hpp`, `gtsam_utils.hpp` | Frame/MapPoint/Keyframe types, the thread-safe `MapStore` shared by both threads, image/descriptor helpers, shared GTSAM conversions + custom factors. |
| **`frontend/`** | `TrackingFrontend`, `PoseOptimization`, `Initialization`, `StereoRectifier`, `IFeatureExtractor`+`OrbExtractor`, `IStereoTriangulator`+`BfStereoTriangulator` | Per-frame tracking flow: rectification, ORB extraction, stereo triangulation, motion prediction, coarse 3D tracking + motion-only BA, keyframe selection, stereo bootstrap. |
| **`backend/`** | `LocalMapping`, `Submap`, `GlobalGraph`, `LoopDetector`, `DenseStereoMapper` | Mapping thread: keyframe insertion (fusion/culling), sliding-window local BA, iSAM2 pose graph + loop closures, dense debug clouds. |
| **`ros/`** | `RosNode`, `params.hpp`, `OutputPublisher`, `StereoDebugVisualizer`, `GpsGroundTruth` | ROS wiring: subscription/sync, parameter loading, odometry/TF/debug publishing. |

## Swapping a frontend module

Example — replacing ORB with another feature extractor:

1. Implement `tracking::IFeatureExtractor` under `frontend/`
   (e.g. `superpoint_extractor.{hpp,cpp}`), add the `.cpp` to `CMakeLists.txt`.
2. Change the one line in `makeFeatureExtractor()` (`ros/ros_node.cpp`) that
   constructs `OrbExtractor`. If it needs config, declare parameters in
   `ros/params.hpp` via `params::declareAndGet()`.

The same recipe applies to `IStereoTriangulator` (stereo matching).
Non-binary descriptors also require revisiting the Hamming-distance
thresholds used by the matching stages.

Backend classes (`Submap`, `GlobalGraph`, `LoopDetector`) are used directly —
to change loop detection, extend or replace `LoopDetector` and adjust its
call sites in `LocalMapping::processNewKeyframe()`.

## Threads

- **Main / executor**: stereo image callback → rectification → feature
  extraction → initialization (until done) → pose tracking (motion prediction
  + motion-only BA) → keyframe selection/enqueue.
- **Local mapping thread** (`LocalMapping::run()`): consumes queued keyframes,
  matches/fuses local map points, triangulates new stereo map points, runs
  sliding-window local BA (full or pose-only per
  `localmap.ba.optimize_landmarks`), updates the iSAM2 global graph, and
  publishes debug/dense clouds.

There is **no** dedicated tracking thread; tracking runs synchronously in the
image callback. The two threads share the `MapStore` (thread-safe) and the
initialization state (guarded by a mutex).

## Stereo pipeline (callback)

1. Wait until stereo projection matrices `tracking.rectification.left.p` and `tracking.rectification.right.p` are available.
2. **Not initialized**: ORB on both images → left/right descriptor matching → stereo depth from projection matrices → depth/median filtering → first keyframe + initial map points (processed on the mapping thread; retried until it succeeds).
3. **Initialized**: constant-velocity motion prediction → current stereo 3D points → active-submap 3D matching → coarse point-to-point pose refinement → motion-only BA. If coarse 3D tracking is rejected, projection tracking is used as a fallback.
4. A new keyframe is queued when tracked correspondences or visible map points are low, feature overlap drops, enough new stereo 3D points are available, or the view direction changes.
5. The mapping thread filters new stereo map points by depth, inserts observations, fuses duplicate local map points, runs local BA, and folds the keyframe into the global graph.

## Parameters

**`config/visual_slam.param.yaml`** exposes, per pipeline stage, the
parameters that decide performance (gates, sigmas, thresholds) plus the
per-dataset knobs. Everything is loaded in one file,
`include/visual_slam/ros/params.hpp`:

- **Node/IO**: `debug_mode`, `input.{left_cam_topic,right_cam_topic,gps_fix_topic,imu_topic}`
- **Tracking**: `tracking.{min_feature_count,use_imu_orientation,imu_rotation_prior_sigma_deg}`, `tracking.stereo_vo.min_correspondences`, `tracking.motion_prediction.*`, `tracking.pose_fusion.*`, `tracking.coarse_tracking.*`
- **Features/stereo**: `tracking.orb.{n_features,scale_factor,n_levels,fast_threshold}`, `tracking.stereo.{max_vertical_disparity_px,max_descriptor_distance,cross_check,max_depth_uncertainty_ratio}`, `tracking.stereo.init.{min_depth_m,max_depth_m,median_span_ratio}`
- **Calibration**: `tracking.rectification.enable`, `tracking.rectification.{left,right}.{rect_size,p}`
- **Keyframe / submap**: `keyframe.{min_tracked_correspondences,min_visible_map_points,min_feature_overlap_ratio,view_change_deg,cooldown_frames}`, `localmap.{window_size,max_pending_keyframes}`, `localmap.ba.{enabled,optimize_landmarks,max_optimized_landmark_depth_m,landmark_prior_sigma_m,outlier_chi2_threshold,reprojection_sigma_px,huber_k}`, `localmap.cull.*`, `localmap.merge.*`
- **Global graph**: `global_graph.{enabled,use_projection_factors,odometry_*,projection_sigma_px,update_every_n_keyframes,loop_*}`
- **Loop closure**: `loop_closure.{enabled,min_keyframe_gap,search_radius_m,max_candidates,max_descriptor_distance,descriptor_ratio,min_matches,pnp_*,max_correction_m,max_correction_deg,cooldown_keyframes}`, `loop_closure.relocalization.*`
- **Debug**: `dense_map.enabled`

Solver internals that are never tuned per run (iteration counts, LM lambda,
anchor/prior sigmas, fixed matcher constants, dense-map density) are C++
defaults in the owning module's `Params` struct (e.g. `Submap::Params`,
`GlobalGraph::Params`, `PoseOptimization::CoarseTrackingParams`).

Output topics are fixed (see `params::NodeParams` defaults). Debug topics are
published only when `debug_mode` is true:

| Topic | Message |
|-------|---------|
| `/visual_slam/submap/map_points` | `sensor_msgs/PointCloud2` — active local map points |
| `/visual_slam/global_map/map_points` | `sensor_msgs/PointCloud2` — all retained map points |
| `/visual_slam/submap/keyframe_poses` | `geometry_msgs/PoseArray` — keyframe camera poses |
| `/visual_slam/global_graph/markers` (+ `/visual_slam/global_graph/covisibility`) | `visualization_msgs/MarkerArray` — global-graph nodes + odometry edges |
| `/visual_slam/global_map/dense_points` | `sensor_msgs/PointCloud2` — accumulated per-keyframe SGBM dense cloud, re-transformed with optimized poses |
| `/visual_slam/tracking/orb_overlay` | `sensor_msgs/Image` — **left \| right** BGR panel with ORB keypoints |
| `/visual_slam/tracking/projection_overlay` | `sensor_msgs/Image` — left overlay of detected features vs projected map points |
| `/visual_slam/global_graph/keyframe_path` | `nav_msgs/Path` — full optimized keyframe trajectory (rewritten by loop closures) |

Always-on (not gated by `debug_mode`):

| Topic | Message |
|-------|---------|
| `/visual_slam/tracking/path` (+ `/visual_slam/tracking/odom`) | `nav_msgs/Path` — online estimated trajectory |
| `/visual_slam/ground_truth/path` | `nav_msgs/Path` — GPS ground truth in the map frame (first fix = origin, initial heading = +x) |

## Loop closing

`LoopDetector` (`backend/`) runs on the LocalMapping thread after each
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
├── core/                        # shared by frontend and backend
│   ├── types.hpp                # Frame, MapPoint, StereoFeaturePoint, Observation
│   ├── keyframe.hpp             # Keyframe + successor-selection rule
│   ├── map_store.hpp            # thread-safe keyframe/landmark store
│   ├── feature_utils.hpp        # image conversion, descriptor helpers
│   └── gtsam_utils.hpp          # Eigen<->GTSAM conversions, custom factors
├── frontend/                    # odometry estimation (frequently swapped)
│   ├── feature_extractor.hpp    # IFeatureExtractor (swap point)
│   ├── orb_extractor.hpp
│   ├── stereo_triangulator.hpp  # IStereoTriangulator (swap point)
│   ├── bf_stereo_triangulator.hpp
│   ├── stereo_rectifier.hpp
│   ├── initialization.hpp
│   ├── pose_optimization.hpp    # coarse 3D tracking + motion-only BA
│   └── tracking_frontend.hpp
├── backend/                     # mapping / global consistency
│   ├── local_mapping.hpp        # mapping thread
│   ├── submap.hpp               # sliding-window local BA
│   ├── global_graph.hpp         # iSAM2 pose graph + loop factors
│   ├── loop_detector.hpp        # loop closure + relocalization
│   └── dense_stereo_mapper.hpp  # SGBM debug clouds (visualization only)
└── ros/                         # ROS boundary
    ├── ros_node.hpp             # wiring + frontend swap points
    ├── params.hpp               # ALL parameter loading
    ├── output_publisher.hpp
    ├── gps_ground_truth.hpp
    └── stereo_debug_visualizer.hpp

config/visual_slam.param.yaml    # per-dataset knobs only
launch/visual_slam.launch.xml
```

## License

See `package.xml` (Apache 2.0).
