# visual_slam

ROS 2 stereo visual-inertial SLAM. The front end is a sliding-window VIO (marginalization prior + IMU preintegration + visual factors, solved with Ceres) that estimates pose, velocity, gyro and accelerometer bias and the gravity direction together. The back end is a pose graph with two kinds of edges only: VIO and loop closure. GPS (`NavSatFix`) can be consumed as an evaluation-only ground truth aligned to the SLAM map frame.

An IMU is required (`input.imu_topic`): without it no frame is tracked.

## Architecture

Everything that may be swapped is an interface in `interfaces/`; every other
class is concrete. `RosNode` (`ros/ros_node.cpp`) is the only place that names
the concrete types: it creates them and hands them out by reference.

| Interface | Implementation | Responsibility |
|-----------|----------------|----------------|
| `IFeatureExtractor` | `OrbExtractor` | Keypoints + binary descriptors of one image |
| `IStereoTriangulator` | `BfStereoTriangulator` | Left/right matching and depth |
| `IVioOptimizer` | `CeresVioOptimizer` | Sliding-window solve and marginalization |
| `IPoseGraph` | `CeresPoseGraph` | VIO edges + loop edges |
| `ILoopDetector` | `PnpLoopDetector` | Loop detection |

| Layer | Contents | Role |
|--------|----------|------|
| **`core/`** | `types`, `geometry`, `so3`, `imu`, `map_store`, `matching`, `projection_matcher`, `pnp`, `image_utils` | Shared types, camera models, IMU buffer and preintegration, the thread-safe `MapStore`, matching and PnP helpers. |
| **`interfaces/`** | the five interfaces above | Swap points. No solver or ROS node types. |
| **`optimization/`** | `ceres_costs`, `ceres_vio_optimizer`, `ceres_pose_graph` | The only layer that uses Ceres. |
| **`frontend/`** | `TrackingFrontend`, `VioEstimator`, `StereoRectifier`, `OrbExtractor`, `BfStereoTriangulator` | Per-frame tracking: rectification, features, stereo, association around the IMU prediction, the VIO window, keyframe selection. |
| **`backend/`** | `LocalMapping`, `PnpLoopDetector`, `DenseMap` | Mapping thread: map and pose graph insertion, loop closing, dense debug clouds. |
| **`ros/`** | `RosNode`, `params`, `OutputPublisher`, `DebugVisualizer`, `GpsGroundTruth` | Wiring, parameter loading, publishing. |

## Optimization

All Ceres costs live in `optimization/ceres_costs.{hpp,cpp}` as
`ceres::SizedCostFunction`s with hand-written `Evaluate()` Jacobians; AutoDiff
is not used.

A pose block is `[qx qy qz qw tx ty tz]` (body to world: the IMU in the VIO,
the camera in the pose graph). `PoseManifold` updates it as
`q * Exp(dtheta), t + dt` and reports `PlusJacobian = [I6; 0]`, so a pose cost
writes its derivative with respect to `[dtheta dt]` straight into the first 6
columns and zeros the 7th. Gravity lives on a sphere (`GravityManifold`,
2 degrees of freedom, fixed magnitude).

| Cost | Residual | Used by |
|------|----------|---------|
| `VioPriorCost` | `r0 + J (x - x0)` over the window states and gravity | VIO: everything already marginalized |
| `ImuCost` | preintegrated rotation, velocity, position + bias random walk | VIO: consecutive frames of the window |
| `StereoReprojectionCost` | `(u_left, v_left, u_right)` of a landmark | VIO: every observation in the window |
| `RelativePoseCost` | `[Log(R_ij^T R_i^T R_j); R_i^T (t_j - t_i) - t_ij]` | pose graph: VIO and loop edges |

### The VIO window

The window holds `vio.window_size` keyframes plus the current frame. A frame
that does not become a keyframe is replaced by the next one, whose IMU factor
starts at the last keyframe again.

When the window is full, the oldest keyframe is marginalized. Landmarks that
the newest frame no longer sees are eliminated together with it (Schur
complement) and become part of the prior; landmarks that are still tracked stay
in the window and lose only their oldest observation, so no measurement is
counted twice.

Poses and landmarks are estimated together on purpose. Tracking against fixed
map points lets a wrong speed and a wrong map scale confirm each other, which a
short stereo baseline cannot break.

When adding a cost, compare its Jacobian with central differences taken
through the `Plus` of the manifold.

### Several stereo pairs

The rig can carry more than one stereo pair (`CameraRig`). All pairs observe
landmarks of the same window, so views in different directions constrain one
IMU state together. The first pair (`input.*_cam_topic`, `imu.camera_*`,
`tracking.rectification`) defines the published body frame. Further pairs are
listed by name and have their own parameter group:

```yaml
input:
  extra_pairs: ["front_right"]
extra_pairs:
  front_right:
    left_cam_topic: "/..."
    right_cam_topic: "/..."
    camera_rotation: [...]      # left rectified camera in the IMU frame
    camera_translation: [...]
    rectification: {enable: false, left: {rect_size: [...], p: [...]}, right: {...}}
```

All pairs must be triggered together: a set is complete when the stamps agree
within 5 ms.

## Swapping a module

Example: replacing ORB with another feature extractor.

1. Implement `IFeatureExtractor` under `frontend/`
   (e.g. `superpoint_extractor.{hpp,cpp}`) and add the `.cpp` to
   `CMakeLists.txt`. Both images are extracted at the same time, so it must be
   thread-safe.
2. Change the one line in the `RosNode` constructor that creates
   `OrbExtractor`. If it needs config, add its `Params` struct to `NodeParams`
   and load it in `ros/params.cpp`.

The other four interfaces work the same way. Non-binary descriptors also
require revisiting the Hamming-distance thresholds used by the matching stages.

## Threads

Each stage has its own thread, so a frame is extracted while the one before it
is tracked. The stages are connected by queues (`core/worker.hpp`).

- **Main / executor**: only receives. IMU samples and complete image sets (every
  stereo pair with the same stamp) go into queues.
- **Extraction**: image conversion, rectification, ORB on all images at the same
  time, stereo matching along the image rows.
- **Tracking**: waits until the IMU covers the stamp of the frame, then runs the
  VIO and publishes the pose.
- **Local mapping** (`LocalMapping::run()`): takes keyframes from a queue, adds
  them and their landmarks to the `MapStore` and the pose graph, closes loops,
  and publishes debug/dense clouds. Keyframes are never dropped, because each one
  is a link of the VIO chain.
- **Overlays** (debug only): draws the newest frame for RViz and skips the ones
  it cannot keep up with.

The VIO never reads the map. Its own world is never corrected; the published
pose is `map <- VIO world` (updated by the mapping thread) times the VIO pose.

## Tracking (per frame)

1. ORB on both images → left/right descriptor matching → stereo depth.
2. **First frame**: level the world with the mean acceleration, camera looking
   along +x. The remaining tilt error is estimated as gravity.
3. **IMU prediction** from the last keyframe.
4. **Association**: window landmarks are projected with the prediction and
   matched to the features around them (`vio.search_radius_px`). Without a
   consensus: once more with a 4x radius, verified by PnP-RANSAC.
5. **Window optimization**, twice: robust, then without the outliers of the
   first pass.
6. The stage is logged as `Tracking: stage=...`: `vio`, or `imu_only` when
   fewer than `vio.min_inliers` landmarks agree (dark or blank images). The IMU
   then bridges the gap, and the next keyframe with stereo points continues.
7. A frame becomes a **keyframe** when the tracked landmarks thin out, the image
   has moved by `keyframe.min_parallax_px`, or `keyframe.max_interval_s` passed.
   It starts new landmarks in the empty grid cells of the image.

## Parameters

**`config/visual_slam.param.yaml`** exposes, per pipeline stage, the
parameters that decide performance (gates, sigmas, thresholds) plus the
per-dataset knobs. Everything is loaded in one file, `src/ros/params.cpp`:

- **Node/IO**: `debug_mode`, `input.{left_cam_topic,right_cam_topic,gps_fix_topic,imu_topic,extra_pairs}`, `extra_pairs.<name>.*`
- **IMU**: `imu.{gyro_noise,accel_noise,gyro_bias_rw,accel_bias_rw,gravity}`, `imu.{camera_rotation,camera_translation}` (left rectified camera in the IMU frame)
- **VIO**: `vio.{window_size,search_radius_px,max_descriptor_distance,descriptor_ratio,max_landmarks,landmark_cell_px,pixel_sigma,huber_k,outlier_chi2,max_iterations,min_inliers,min_inlier_ratio}`, `vio.init.*`
- **Features/stereo**: `tracking.orb.{n_features,scale_factor,n_levels,fast_threshold}`, `tracking.stereo.{max_vertical_disparity_px,max_descriptor_distance,cross_check,descriptor_ratio,min_depth_m,max_depth_m}`
- **Calibration**: `tracking.rectification.enable`, `tracking.rectification.{left,right}.{rect_size,p}`
- **Keyframe**: `keyframe.{min_tracked_points,min_tracked_ratio,min_parallax_px,max_interval_s,start_interval_s}`
- **Global graph**: `global_graph.{enabled,vio_translation_sigma_m,vio_rotation_sigma_deg,vio_imu_only_sigma_scale,loop_translation_sigma_m,loop_rotation_sigma_deg,loop_huber_k}`
- **Loop closure**: `loop_closure.{enabled,min_keyframe_gap,search_radius_m,max_candidates,max_descriptor_distance,descriptor_ratio,min_matches,pnp_*,max_correction_m,max_correction_deg,cooldown_keyframes}`, `loop_closure.appearance.*`
- **Debug**: `dense_map.enabled`

Solver internals that are never tuned per run (iteration counts, fixed matcher
constants, dense-map density) are C++ defaults in the owning module's `Params`
struct or constants next to the code that uses them.

Output topics are fixed. Debug topics are
published only when `debug_mode` is true, the map and graph topics only when the
mapping thread has no keyframe waiting:

| Topic | Message |
|-------|---------|
| `/visual_slam/submap/map_points` | `sensor_msgs/PointCloud2` — map points of the VIO window |
| `/visual_slam/global_map/map_points` | `sensor_msgs/PointCloud2` — all map points |
| `/visual_slam/submap/keyframe_poses` | `geometry_msgs/PoseArray` — keyframe camera poses |
| `/visual_slam/global_graph/markers` | `visualization_msgs/MarkerArray` — pose-graph nodes, VIO edges (yellow), loop edges (red). Edge "weight" here is a noise sigma, not an overlap count |
| `/visual_slam/global_graph/covisibility` | `visualization_msgs/MarkerArray` — covisibility graph, edge weight = **map points the two keyframes share**. Split across three markers so weight shows as line thickness as well as colour |
| `/visual_slam/global_map/dense_points` | `sensor_msgs/PointCloud2` — accumulated per-keyframe SGBM dense cloud, re-transformed with optimized poses |
| `/visual_slam/tracking/orb_overlay` | `sensor_msgs/Image` — **left \| right** BGR panel with ORB keypoints and the stereo matches used for depth |
| `/visual_slam/tracking/projection_overlay` | `sensor_msgs/Image` — left overlay of detected features vs the projected map points of the VIO window |
| `/visual_slam/global_graph/keyframe_path` | `nav_msgs/Path` — full optimized keyframe trajectory (rewritten by loop closures) |

Always-on (not gated by `debug_mode`):

| Topic | Message |
|-------|---------|
| `/visual_slam/tracking/path` (+ `/visual_slam/tracking/odom`) | `nav_msgs/Path` — online estimated trajectory |
| `/visual_slam/ground_truth/path` | `nav_msgs/Path` — GPS ground truth in the map frame (first fix = origin, initial heading = +x) |

## Loop closing

`PnpLoopDetector` (`backend/`) runs on the LocalMapping thread after each
keyframe: past keyframes at least `loop_closure.min_keyframe_gap` older and
within `loop_closure.search_radius_m` of the current pose are candidates;
each candidate's map points are ORB-matched against the current keyframe and
verified with PnP-RANSAC. Every third keyframe, unless others are waiting in the
queue, also searches the whole map by appearance (`loop_closure.appearance.*`): the strongest features of one stereo pair
vote for the keyframes whose map points they match, and the winners are verified
like the nearby ones. This finds the right place even when drift hides it.

An accepted closure becomes a robust relative-pose edge and the whole pose graph
is solved right away (without a new loop the VIO chain is already optimal, so
nothing is solved). The per-keyframe corrections move the keyframes and the
landmarks they created, and `map <- VIO world` follows the newest keyframe. The
VIO itself is not touched.

`loop_closure.max_correction_m` / `max_correction_deg` must stay above the drift
a run accumulates, or correct closures are discarded (logged as
`Loop rejected (correction gate)`).

Keep `loop_closure.min_keyframe_gap` well above 1: with 1, neighbouring
keyframes close meaningless loops, and the cooldown after each of them can hide
the real one.

There is no relocalization: when vision is lost the IMU carries the pose on, the
VIO edge across the gap is widened (`global_graph.vio_imu_only_sigma_scale`),
and a later loop closure removes the error.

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

Reported ATE is raw — the GPS track is placed in the map frame using the first
fix as origin and the IMU's initial yaw as +x, with no Umeyama fit hiding
drift. A residual global yaw therefore shows up at full magnitude; when the
loop closure lands, that yaw collapses to well under a degree.

`results/` keeps the plots and a per-date log of what each run changed.

## Evaluating on Oxford Spires

`scripts/eval_online.py` plays a sequence of the
[Oxford Spires dataset](https://huggingface.co/datasets/ori-drs/oxford_spires_dataset)
into the node and compares the result with the ground truth. The default is
`2024-03-18-christ-church-02` in `~/data/oxford_spires` (561 s, 642 m,
hand-carried, indoor and outdoor).

```bash
python3 scripts/eval_online.py                                  # all three cameras, as fast as possible
python3 scripts/eval_online.py --bag <sequence>/ros2 --result results/run1
python3 scripts/eval_online.py --pair front_right               # only front + right camera
python3 scripts/eval_online.py --start 250 --duration 25        # a slice
python3 scripts/eval_online.py --rate 1.0 --rviz                # bag speed, with RViz
python3 scripts/eval_online.py --set vio.window_size=10         # parameter override
```

`--bag` is the rosbag2 directory of a sequence. The ground truth and the
calibration are looked up next to it (`<bag>/../gt/gt-tum.txt`,
`<bag>/../../calibration`), or given with `--gt` and `--calib`.

By default the next image pair is sent as soon as the node has answered, so the
run is as fast as the machine allows and no frame is dropped.

The rig has three cameras (front, left, right), none of them parallel. The front
fisheye overlaps each side fisheye by about 34 degrees, so the script warps them
to two virtual rectified pairs along the bisectors and writes the matching camera-IMU extrinsics into the node
configuration (`config/oxford_spires.param.yaml` holds the rest).

Each run writes to `results/<time>_<pair>/` (or `--out`):

| File | Content |
|------|---------|
| `metrics.csv`, `metrics.json` | ATE / RPE per trajectory, SE(3)-aligned |
| `frontend.csv` | per frame: pose, stage, tracked landmarks, velocity, biases, gravity, times |
| `keyframes.csv`, `loops.csv`, `backend.csv` | keyframes, loop closures, mapping thread |
| `slam.tum`, `odom_online.tum`, `keyframes.tum`, `gt.tum` | trajectories in the base frame |
| `config.yaml`, `node.log` | what was run |

`results/summary.csv` gets one row per run. `slam` is the final trajectory (all
frames, after loop closing), `odom_online` is what was published at the time,
`keyframes` is the final pose graph.

Results on `2024-03-18-christ-church-02` (2026-12-28, Ryzen 5 7500F, runs in
`results/`). ATE and RPE are SE(3)-aligned RMSE:

| Run | `slam` ATE | `slam` RPE (1 s) | `odom_online` ATE | Loops |
|-----|-----------|------------------|-------------------|-------|
| front + left, fast, run 1 | 0.60 m | 0.023 m | 3.64 m | 11 |
| front + left, fast, run 2 | 0.74 m | 0.023 m | 3.64 m | 11 |
| front + left, bag speed | 0.68 m | 0.023 m | 3.59 m | 10 |
| front + right, fast | 2.74 m | 0.130 m | 3.42 m | 11 |

- The parameters were tuned on slices of this same sequence, so these numbers
  are not an independent test.
- The virtual baseline is only 7.7 cm. A disparity bias of a few tenths of a
  pixel already shows up as scale error (front + right) and yaw drift, which the
  loops remove afterwards; `odom_online` contains the drift before each loop.
- Speed at bag rate, alone on the machine: 46 ms per frame on average, 131 ms
  at the 95th percentile, 18.4 Hz for 20 Hz input. The peaks come with the
  whole-map loop search.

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
│   ├── so3.hpp                    # Exp/Log, right Jacobians, gravity tangent basis
│   ├── imu.hpp                    # NavState, IMU buffer, preintegration
│   ├── map_store.hpp              # thread-safe keyframe/landmark store
│   ├── matching.hpp               # descriptor matching helpers
│   ├── projection_matcher.hpp     # landmarks -> features around their projection
│   ├── pnp.hpp                    # PnP-RANSAC
│   ├── worker.hpp                 # thread + queue of one pipeline stage
│   └── image_utils.hpp            # ROS image conversion
├── interfaces/                    # swap points
│   ├── feature_extractor.hpp
│   ├── stereo_triangulator.hpp
│   ├── vio_optimizer.hpp          # VioWindow, VioPrior, solve + marginalize
│   ├── pose_graph.hpp
│   └── loop_detector.hpp
├── optimization/                  # the only Ceres users
│   ├── ceres_costs.hpp            # manifolds + hand-written costs
│   ├── ceres_vio_optimizer.hpp
│   └── ceres_pose_graph.hpp
├── frontend/                      # tracking (IMU + image callbacks)
│   ├── stereo_rectifier.hpp
│   ├── orb_extractor.hpp
│   ├── bf_stereo_triangulator.hpp
│   ├── vio_estimator.hpp          # the window: predict, update, keep as keyframe
│   └── tracking_frontend.hpp      # per-frame flow + keyframe selection
├── backend/                       # mapping thread
│   ├── local_mapping.hpp          # the thread and its keyframe queue
│   ├── pnp_loop_detector.hpp
│   └── dense_map.hpp              # SGBM debug clouds (visualization only)
└── ros/                           # ROS boundary
    ├── ros_node.hpp               # composition root
    ├── params.hpp                 # ALL parameters
    ├── conversions.hpp
    ├── output_publisher.hpp
    ├── debug_visualizer.hpp
    └── gps_ground_truth.hpp

config/visual_slam.param.yaml     # KITTI
config/oxford_spires.param.yaml   # Oxford Spires, used by eval_online.py
scripts/eval_online.py            # Oxford Spires evaluation
scripts/trajectory_metrics.py     # ATE / RPE
scripts/evaluate_trajectory.py    # KITTI bags against GPS
launch/visual_slam.launch.xml
```

## License

See `package.xml` (Apache 2.0).
