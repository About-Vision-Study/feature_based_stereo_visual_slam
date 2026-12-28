# visual_slam

ROS 2 visual SLAM (stereo / dual camera) with ORB features, stereo 3D map-point creation, Ceres pose refinement and bundle adjustment, loop closing on a global pose graph, and lightweight background local mapping. GPS (`NavSatFix`) can be consumed as an evaluation-only ground truth aligned to the SLAM map frame.

## Architecture

Everything that may be swapped is an interface in `interfaces/`; every other
class is concrete. `RosNode` (`ros/ros_node.cpp`) is the only place that names
the concrete types: it creates them and hands them out by reference.

| Interface | Implementation | Responsibility |
|-----------|----------------|----------------|
| `IFeatureExtractor` | `OrbExtractor` | Keypoints + binary descriptors of one image |
| `IStereoTriangulator` | `BfStereoTriangulator` | Left/right matching and depth |
| `IPoseSolver` | `CeresPoseSolver` | 3D-3D alignment and motion-only BA |
| `IBundleAdjuster` | `CeresBundleAdjuster` | Local BA over the keyframe window |
| `IPoseGraph` | `CeresPoseGraph` | Odometry chain + loop closures |
| `ILoopDetector` | `PnpLoopDetector` | Loop detection and relocalization |

| Layer | Contents | Role |
|--------|----------|------|
| **`core/`** | `types`, `geometry`, `map_store`, `matching`, `pnp`, `image_utils` | Shared types, camera models, the thread-safe `MapStore`, descriptor matching and PnP helpers. |
| **`interfaces/`** | the six interfaces above | Swap points. No solver or ROS node types. |
| **`optimization/`** | `ceres_costs`, `ceres_pose_solver`, `ceres_bundle_adjuster`, `ceres_pose_graph` | The only layer that uses Ceres. |
| **`frontend/`** | `TrackingFrontend`, `PoseTracker`, `motion_model`, `StereoRectifier`, `OrbExtractor`, `BfStereoTriangulator` | Per-frame tracking: rectification, features, stereo, motion prediction, the three-stage pose cascade, keyframe selection. |
| **`backend/`** | `LocalMapping`, `Submap`, `LocalBundleAdjustment`, `PnpLoopDetector`, `DenseMap` | Mapping thread: stereo bootstrap, keyframe insertion (fusion/culling), local BA, loop closing, dense debug clouds. |
| **`ros/`** | `RosNode`, `params`, `OutputPublisher`, `DebugVisualizer`, `GpsGroundTruth` | Wiring, parameter loading, publishing. |

## Optimization

All Ceres costs live in `optimization/ceres_costs.{hpp,cpp}` as
`ceres::SizedCostFunction`s with hand-written `Evaluate()` Jacobians; AutoDiff
is not used.

A pose block is `[qx qy qz qw tx ty tz]` (camera to world). `PoseManifold`
updates it as `q * Exp(dtheta), t + dt` and reports `PlusJacobian = [I6; 0]`,
so a pose cost writes its derivative with respect to `[dtheta dt]` straight
into the first 6 columns and zeros the 7th.

| Cost | Residual | Used by |
|------|----------|---------|
| `PointAlignmentCost` | `R p_camera + t - p_world` | coarse 3D-3D tracking |
| `ReprojectionCost` | `project(R^T (p_world - t)) - pixel` | motion-only BA, local BA |
| `RotationPriorCost` | `Log(R_prior^T R)` | optional IMU prior in motion-only BA |
| `PointPriorCost` | `p - p_prior` | free landmarks in local BA |
| `RelativePoseCost` | `[Log(R_ij^T R_i^T R_j); R_i^T (t_j - t_i) - t_ij]` | pose graph |

When adding a cost, compare its Jacobian with central differences taken
through `PoseManifold::Plus`.

## Swapping a module

Example: replacing ORB with another feature extractor.

1. Implement `IFeatureExtractor` under `frontend/`
   (e.g. `superpoint_extractor.{hpp,cpp}`) and add the `.cpp` to
   `CMakeLists.txt`.
2. Change the one line in the `RosNode` constructor that creates
   `OrbExtractor`. If it needs config, add its `Params` struct to `NodeParams`
   and load it in `ros/params.cpp`.

The other five interfaces work the same way. Non-binary descriptors also
require revisiting the Hamming-distance thresholds used by the matching stages.

## Threads

- **Main / executor**: stereo image callback → rectification → feature
  extraction → stereo matching → pose tracking (motion prediction →
  three-stage cascade → motion-only BA) → keyframe selection/enqueue. Keyframe
  selection is skipped entirely during the cooldown, which also saves the
  existing-point matching that only feeds the decision.
- **Local mapping thread** (`LocalMapping::run()`): consumes queued keyframes,
  matches/fuses local map points, triangulates new stereo map points, culls
  points that keep failing to match, runs sliding-window local BA (full or
  pose-only per `localmap.ba.optimize_landmarks`), closes loops on the global
  pose graph, and publishes debug/dense clouds. The queue is bounded by
  `localmap.max_pending_keyframes`; anything arriving when it is full is
  dropped, which is why the keyframe cooldown matters.

There is **no** dedicated tracking thread; tracking runs synchronously in the
image callback. The two threads share the thread-safe `MapStore`; keyframes are
handed over through the queue in `LocalMapping`.

## Stereo pipeline (callback)

1. Wait until stereo projection matrices `tracking.rectification.left.p` and `tracking.rectification.right.p` are available.
2. Every frame: ORB on both images → left/right descriptor matching → stereo depth from projection matrices. The result is computed once and reused by tracking and mapping.
3. **Not initialized**: depth/median filtering → first keyframe + initial map points (processed on the mapping thread; retried until it succeeds).
4. **Initialized**: motion prediction (constant-velocity, overridden by the IMU
   rotation prior when available), then a three-stage tracking cascade, each
   stage used only if the previous one is rejected:
   1. **Coarse 3D-3D** — current stereo points matched to active-submap points
      inside `tracking.coarse_tracking.spatial_gate_m`, point-to-point refinement, then
      motion-only BA (`coarse_3d_motion_only_ba`).
   2. **Projection 2D-3D** — submap points reprojected into the frame and
      matched to left keypoints, PnP-RANSAC, motion-only BA
      (`submap_motion_only_ba`). After 5 consecutive misses the association
      gate widens 3x and a stronger RANSAC consensus is demanded (recovery mode).
   3. **Frame-to-frame VO** — PnP against the *previous frame's* stereo points.
      Needs no map, so it keeps odometry alive across unmapped stretches
      (`frame_to_frame_vo`).

   The stage that produced each pose is logged as `Tracking: stage=...`; only
   these three success stages are allowed to seed a keyframe.
5. A new keyframe is queued when tracked correspondences or visible map points
   are low, feature overlap drops, or the view direction changes — but never within `keyframe.cooldown_frames`
   of the previous one. The triggers stay latched for several frames after they
   fire, so without the cooldown one event yields a burst of near-identical
   keyframes that overflows `localmap.max_pending_keyframes` and makes the
   mapping thread drop the later, genuinely new ones.
6. The mapping thread filters new stereo map points by depth, inserts
   observations, fuses duplicate local map points, culls map points that keep
   failing to match (see below), runs local BA, and adds the keyframe to the
   global pose graph, which is solved whenever a loop is accepted.

## Parameters

**`config/visual_slam.param.yaml`** exposes, per pipeline stage, the
parameters that decide performance (gates, sigmas, thresholds) plus the
per-dataset knobs. Everything is loaded in one file, `src/ros/params.cpp`:

- **Node/IO**: `debug_mode`, `input.{left_cam_topic,right_cam_topic,gps_fix_topic,imu_topic}`
- **Tracking**: `tracking.{min_feature_count,use_imu_orientation,imu_rotation_prior_sigma_deg}`, `tracking.stereo_vo.min_correspondences`, `tracking.motion_prediction.*`, `tracking.pose_fusion.*`, `tracking.coarse_tracking.*`
- **Features/stereo**: `tracking.orb.{n_features,scale_factor,n_levels,fast_threshold}`, `tracking.stereo.{max_vertical_disparity_px,max_descriptor_distance,cross_check,max_depth_uncertainty_ratio}`, `tracking.stereo.init.{min_depth_m,max_depth_m,median_span_ratio}`
- **Calibration**: `tracking.rectification.enable`, `tracking.rectification.{left,right}.{rect_size,p}`
- **Keyframe / submap**: `keyframe.{min_tracked_correspondences,min_visible_map_points,min_feature_overlap_ratio,view_change_deg,cooldown_frames}`, `localmap.{window_size,max_pending_keyframes}`, `localmap.ba.{enabled,optimize_landmarks,max_optimized_landmark_depth_m,landmark_prior_sigma_m,outlier_chi2_threshold,reprojection_sigma_px,huber_k}`, `localmap.cull.*`, `localmap.merge.*`
- **Global graph**: `global_graph.{enabled,odometry_*,loop_translation_sigma_m,loop_rotation_sigma_deg,loop_huber_k}`
- **Loop closure**: `loop_closure.{enabled,min_keyframe_gap,search_radius_m,max_candidates,max_descriptor_distance,descriptor_ratio,min_matches,pnp_*,max_correction_m,max_correction_deg,cooldown_keyframes}`, `loop_closure.relocalization.*`
- **Debug**: `dense_map.enabled`

Solver internals that are never tuned per run (iteration counts, fixed matcher
constants, dense-map density) are C++ defaults in the owning module's `Params`
struct or constants next to the code that uses them.

Output topics are fixed. Debug topics are
published only when `debug_mode` is true:

| Topic | Message |
|-------|---------|
| `/visual_slam/submap/map_points` | `sensor_msgs/PointCloud2` — active local map points |
| `/visual_slam/global_map/map_points` | `sensor_msgs/PointCloud2` — all retained map points |
| `/visual_slam/submap/keyframe_poses` | `geometry_msgs/PoseArray` — keyframe camera poses |
| `/visual_slam/global_graph/markers` | `visualization_msgs/MarkerArray` — pose-graph nodes, odometry edges (yellow), loop edges (red). Edge "weight" here is a noise sigma, not an overlap count |
| `/visual_slam/global_graph/covisibility` | `visualization_msgs/MarkerArray` — covisibility graph, edge weight = **map points the two keyframes share**. Split across three markers so weight shows as line thickness as well as colour |
| `/visual_slam/global_map/dense_points` | `sensor_msgs/PointCloud2` — accumulated per-keyframe SGBM dense cloud, re-transformed with optimized poses |
| `/visual_slam/tracking/orb_overlay` | `sensor_msgs/Image` — **left \| right** BGR panel with ORB keypoints and the stereo matches used for depth |
| `/visual_slam/tracking/projection_overlay` | `sensor_msgs/Image` — left overlay of detected features vs the projected **active submap** (the same points tracking associates against, not the whole map) |
| `/visual_slam/global_graph/keyframe_path` | `nav_msgs/Path` — full optimized keyframe trajectory (rewritten by loop closures) |

Always-on (not gated by `debug_mode`):

| Topic | Message |
|-------|---------|
| `/visual_slam/tracking/path` (+ `/visual_slam/tracking/odom`) | `nav_msgs/Path` — online estimated trajectory |
| `/visual_slam/ground_truth/path` | `nav_msgs/Path` — GPS ground truth in the map frame (first fix = origin, initial heading = +x) |

## Map-point culling

Two independent mechanisms retire bad map points, because they catch different
failures and one of them only runs when local BA is on:

- **Post-BA outlier rejection** (`localmap.ba.outlier_chi2_threshold`) deletes
  window observations whose reprojection error fails a chi-square test. Needs
  `localmap.ba.enabled`.
- **Found-ratio cull** (`localmap.cull.*`) runs at *every* keyframe insertion,
  so it works with local BA off. `MapPoint::visible_count` counts how often a
  point projected inside the image and was offered to the matcher;
  `observations.size()` counts how often it actually matched. A point that keeps
  landing in view but never lines up with a real feature is mis-triangulated or
  wrongly associated, and is dropped once it has had `min_visible` chances and
  matched in fewer than `min_found_ratio` of them.

The two cull parameters are coupled to `localmap.window_size`: a point stops
accumulating chances as soon as it leaves the active window, and a point that
never matches leaves it fastest. Because every point carries its creating
keyframe's observation, culling a 1-observation point requires
`min_found_ratio > 1/min_visible` — the defaults (3 / 0.40) fire on the third
miss, while 5 / 0.25 needs five chances and is a no-op below a window of ~7.

## Loop closing

`PnpLoopDetector` (`backend/`) runs on the LocalMapping thread after each
keyframe: past keyframes at least `loop_closure.min_keyframe_gap` older and
within `loop_closure.search_radius_m` of the current pose are candidates;
each candidate's map points are ORB-matched against the current keyframe and
verified with PnP-RANSAC. An accepted closure becomes a robust relative-pose
edge and the whole pose graph is solved right away (without a new loop the
odometry chain is already optimal, so nothing is solved);
the resulting per-keyframe pose deltas are written back to the map (keyframes
+ the landmarks they created) and the tracking frontend re-anchors itself to
the corrected map on the next frame. Queued keyframe jobs still holding
pre-correction poses are migrated by the same delta, so the map, the submap and
tracking all end up in one frame.

Two gates can silently discard a *correct* closure, and both must stay above
the drift the run actually accumulates:

- `loop_closure.max_correction_m` / `max_correction_deg` reject the closure at
  detection time. Genuine closures with 27-70 PnP inliers have been observed
  being dropped here once end-of-course drift exceeded the default 40 m, logged
  as `Appearance loop rejected (correction gate)`.
- The frontend's re-anchor guard (60 m, `TrackingFrontend::applyMapCorrection`)
  rejects the pose jump afterwards. It must stay **larger** than
  `max_correction_m`, or tracking strands itself in the pre-correction frame
  while the map moves on.

Whether the end-of-course loop fires is the single largest source of run-to-run
ATE variance — repeated runs of one configuration have landed anywhere between
8.6 m and 28.8 m purely on this. Compare configurations over several runs, never
one.

## Relocalization

When tracking has been lost for several consecutive frames the frontend runs
appearance-based global relocalization (`ILoopDetector::relocalize`): the
frame's ORB descriptors are matched against every map point, matched points
vote for the keyframes observing them, and the top-voted keyframes are
verified with PnP-RANSAC (`loop_closure.relocalization.min_inliers`
consensus required). On success the tracking pose is replaced and the active
submap window is re-pointed at the relocalized area. The pose jump this
creates between consecutive keyframes is detected by the global graph
(`global_graph.odometry_jump_threshold_m`) and its odometry edge is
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
  --kitti-bag ~/data/kitti/2011_09_30/mapping_bag \
  --plot trajectory.png
```

The node is roughly 1.5-2x slower than real time, so let the bag finish and
then drain for ~40 s before stopping the recorder, otherwise the last keyframes
(and usually the loop closure) never make it into the result bag.

Reported ATE is raw — the GPS track is placed in the map frame using the first
fix as origin and the IMU's initial yaw as +x, with no Umeyama fit hiding
drift. A residual global yaw therefore shows up at full magnitude; when the
loop closure lands, that yaw collapses to well under a degree.

`results/` keeps the plots and a per-date log of what each run changed.

## Build

Needs Ceres 2.1 or newer (the `ceres::Manifold` API). Ubuntu 22.04 ships 2.0,
so build Ceres from source there. The other dependencies are in `package.xml`.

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
├── core/                          # shared by every layer
│   ├── types.hpp                  # StereoFrame, StereoPoint, Keyframe, MapPoint
│   ├── geometry.hpp               # axis conventions, pinhole/stereo cameras
│   ├── map_store.hpp              # thread-safe keyframe/landmark store
│   ├── matching.hpp               # descriptor matching helpers
│   ├── pnp.hpp                    # PnP-RANSAC
│   └── image_utils.hpp            # ROS image conversion
├── interfaces/                    # swap points
│   ├── feature_extractor.hpp
│   ├── stereo_triangulator.hpp
│   ├── pose_solver.hpp
│   ├── bundle_adjuster.hpp
│   ├── pose_graph.hpp
│   └── loop_detector.hpp
├── optimization/                  # the only Ceres users
│   ├── ceres_costs.hpp            # PoseManifold + hand-written costs
│   ├── ceres_pose_solver.hpp
│   ├── ceres_bundle_adjuster.hpp
│   └── ceres_pose_graph.hpp
├── frontend/                      # tracking (image callback)
│   ├── stereo_rectifier.hpp
│   ├── orb_extractor.hpp
│   ├── bf_stereo_triangulator.hpp
│   ├── motion_model.hpp           # constant velocity, IMU orientation
│   ├── pose_tracker.hpp           # coarse 3D-3D / projection / frame-to-frame
│   └── tracking_frontend.hpp      # per-frame flow + keyframe selection
├── backend/                       # mapping thread
│   ├── local_mapping.hpp          # the thread and its keyframe queue
│   ├── submap.hpp                 # active window, fusion, culling
│   ├── local_bundle_adjustment.hpp
│   ├── pnp_loop_detector.hpp      # loop closure + relocalization
│   └── dense_map.hpp              # SGBM debug clouds (visualization only)
└── ros/                           # ROS boundary
    ├── ros_node.hpp               # composition root
    ├── params.hpp                 # ALL parameters
    ├── conversions.hpp
    ├── output_publisher.hpp
    ├── debug_visualizer.hpp
    └── gps_ground_truth.hpp

config/visual_slam.param.yaml    # per-dataset knobs only
launch/visual_slam.launch.xml
```

## License

See `package.xml` (Apache 2.0).
