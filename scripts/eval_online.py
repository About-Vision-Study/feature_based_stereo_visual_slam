#!/usr/bin/env python3
"""Online evaluation of visual_slam on an Oxford Spires sequence (same workflow and output files as hch_slam's eval_online.py).

1. builds a virtual rectified stereo pair on each side: the rig has no parallel cameras, but the front fisheye overlaps
   each side fisheye by ~34 deg, so both images are warped to a pinhole pair looking along the bisector (baseline
   ~7.7 cm) and contrast-enhanced (`--clahe`); the camera-IMU extrinsics are written into the node configuration,
2. starts visual_slam_node and feeds it IMU and images as fast as it answers (or at `--rate` x bag speed): the next pair
   goes out as soon as all but `--max-in-flight - 1` pairs were answered with an odometry message, so no frame is dropped,
3. writes trajectories (base frame, like the ground truth) and frontend / keyframes / loops / backend CSVs to RESULT_DIR,
4. prints SE(3) ATE / RPE, writes metrics.json + metrics.csv and appends one row to <results>/summary.csv.

    ros2 run visual_slam eval_online.py                                  # all three cameras, as fast as possible
    ros2 run visual_slam eval_online.py --bag <sequence>/ros2 --result results/run1
    ros2 run visual_slam eval_online.py --pair front_right --rate 1.0    # only front + right camera, bag speed
    ros2 run visual_slam eval_online.py --duration 60 --set keyframe.min_parallax_px=30 --rviz
"""
import argparse
import array
import bisect
import collections
import concurrent.futures
import csv
import datetime
import json
import os
import re
import signal
import struct
import subprocess
import sys
import time

import cv2
import numpy as np
import yaml

sys.path.insert(0, os.path.dirname(os.path.realpath(__file__)))
import trajectory_metrics as tm  # noqa: E402

DEFAULT_BAG = os.path.expanduser('~/data/oxford_spires/2024-03-18-christ-church-02/ros2')
IMU_TOPIC = '/alphasense_driver_ros/imu'
CAMERA_TOPIC = '/alphasense_driver_ros/{}/debayered/image/compressed'
IMAGE_TOPIC = '/spires/{}/{}/image_rect'  # pair, side
# (left, right) camera of each virtual pair. cam0 looks forward, cam1 to the left, cam2 to the right.
PAIRS = {'front_left': ('cam1', 'cam0'), 'front_right': ('cam0', 'cam2')}
SETUPS = {'all': ('front_left', 'front_right'), 'front_left': ('front_left',), 'front_right': ('front_right',)}
WIDTH, HEIGHT, FOCAL = 380, 1080, 700.0
# calibration/README.md: base frame = LiDAR raised by 0.124 m and turned by 180 deg about z.
T_BASE_LIDAR = np.array([[-1.0, 0, 0, 0], [0, -1.0, 0, 0], [0, 0, 1.0, 0.124], [0, 0, 0, 1.0]])
# optical (x right, y down, z forward) axes expressed in body (x forward, y left, z up) axes
T_BODY_OPTICAL = np.array([[0, 0, 1.0, 0], [-1.0, 0, 0, 0], [0, -1.0, 0, 0], [0, 0, 0, 1.0]])
MAX_STAMP_DIFF_S = 0.005


def package_file(*parts):
    """File of the package in the source tree, or in the share directory when installed."""
    root = os.path.dirname(os.path.dirname(os.path.realpath(__file__)))
    if not os.path.exists(os.path.join(root, 'package.xml')):
        from ament_index_python.packages import get_package_share_directory
        root = get_package_share_directory('visual_slam')
    return os.path.join(root, *parts)


def parse_args():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--bag', default=DEFAULT_BAG, help='rosbag2 directory of an Oxford Spires sequence (default %(default)s)')
    ap.add_argument('--gt', default=None, help='base-frame TUM file (default <bag>/../gt/gt-tum.txt)')
    ap.add_argument('--calib', default=None, help='calibration directory (default <bag>/../../calibration)')
    ap.add_argument('--pair', choices=list(SETUPS), default='all', help='stereo pairs to use (default %(default)s: all three cameras)')
    ap.add_argument('--config', default=None, help='parameter file (default config/oxford_spires.param.yaml)')
    ap.add_argument('--result', '--out', dest='out', default=None, help='result directory (default results/<time>_<pair>)')
    ap.add_argument('--set', action='append', default=[], metavar='KEY=VALUE', help='parameter override (repeatable)')
    ap.add_argument('--rate', type=float, default=0.0, help='playback rate x bag time (0 = as fast as possible)')
    ap.add_argument('--start', type=float, default=0.0, help='skip seconds from bag start')
    ap.add_argument('--duration', type=float, default=0.0, help='bag seconds to play (0 = all)')
    ap.add_argument('--max-in-flight', type=int, default=3, help='open frames: one is tracked, one extracted, one on its way')
    ap.add_argument('--timeout', type=float, default=1.0, help='seconds without an answer before skipping a pair')
    ap.add_argument('--clahe', type=float, default=6.0, help='CLAHE clip limit, needed for the dark interiors (0 = off; default %(default)s)')
    ap.add_argument('--rviz', action='store_true')
    a = ap.parse_args()
    a.bag = os.path.abspath(os.path.expanduser(a.bag))
    sequence_dir = os.path.dirname(a.bag)
    a.sequence = os.path.basename(sequence_dir if os.path.basename(a.bag) == 'ros2' else a.bag)
    a.gt = a.gt or os.path.join(sequence_dir, 'gt', 'gt-tum.txt')
    a.calib = a.calib or os.path.join(os.path.dirname(sequence_dir), 'calibration')
    a.config = a.config or package_file('config', 'oxford_spires.param.yaml')
    if not a.out:
        base = package_file('results') if os.path.isdir(package_file('results')) else os.path.abspath('results')
        a.out = os.path.join(base, f'{datetime.datetime.now():%Y%m%d_%H%M%S}_{a.pair}')
    a.out = os.path.abspath(a.out)
    if not os.path.exists(os.path.join(a.bag, 'metadata.yaml')):
        ap.error(f'not a rosbag2 directory: {a.bag}')
    with open(os.path.join(a.bag, 'metadata.yaml')) as f:
        info = yaml.safe_load(f)['rosbag2_bagfile_information']
    a.storage = info['storage_identifier']
    recorded = {topic['topic_metadata']['name'] for topic in info['topics_with_message_count']}
    missing = {IMU_TOPIC, *(CAMERA_TOPIC.format(name) for pair in SETUPS[a.pair] for name in PAIRS[pair])} - recorded
    if missing:
        ap.error(f'{a.bag} is not an Oxford Spires bag, it lacks: {", ".join(sorted(missing))}')
    for option, path in (('--gt', a.gt), ('--calib', a.calib), ('--config', a.config)):
        if not os.path.exists(path):
            ap.error(f'{path} not found; pass {option}')
    return a


# ----------------------------------------------------------------------------- virtual stereo pair
class VirtualStereo:
    """Warps two fisheye images to one rectified pinhole pair."""

    def __init__(self, calib_dir, pair, clahe):
        self.name, self.clahe = pair, clahe
        with open(os.path.join(calib_dir, 'cam-lidar-imu.yaml')) as f:
            extrinsics = yaml.safe_load(f)
        cameras = []
        for name in PAIRS[pair]:
            with open(os.path.join(calib_dir, f'{name}.yaml')) as f:
                intrinsics = yaml.safe_load(f)
            cameras.append((np.array(intrinsics['camera_matrix']['data']).reshape(3, 3),
                            np.array(intrinsics['distortion_coefficients']['data']),
                            np.array(extrinsics[name]['T_cam_lidar'])))
        centers = [-T[:3, :3].T @ T[:3, 3] for _, _, T in cameras]
        x = centers[1] - centers[0]
        self.baseline = float(np.linalg.norm(x))
        x /= self.baseline
        z = cameras[0][2][2, :3] + cameras[1][2][2, :3]
        z -= x * (z @ x)
        z /= np.linalg.norm(z)
        R_rect_lidar = np.stack([x, np.cross(z, x), z])
        self.K = np.array([[FOCAL, 0, (WIDTH - 1) / 2], [0, FOCAL, (HEIGHT - 1) / 2], [0, 0, 1.0]])
        self.maps = [cv2.fisheye.initUndistortRectifyMap(K, D, R_rect_lidar @ T[:3, :3].T, self.K, (WIDTH, HEIGHT), cv2.CV_16SC2)
                     for K, D, T in cameras]
        T_lidar_rect = np.eye(4)
        T_lidar_rect[:3, :3], T_lidar_rect[:3, 3] = R_rect_lidar.T, centers[0]
        T_cam0_imu = np.eye(4)
        T_cam0_imu[:3, :3] = tm.quat_to_rot(np.array([extrinsics['cam0']['C_q_CI']]))[0]
        T_cam0_imu[:3, 3] = extrinsics['cam0']['C_r_CI']
        self.T_imu_rect = np.linalg.inv(T_cam0_imu) @ np.array(extrinsics['cam0']['T_cam_lidar']) @ T_lidar_rect
        # visual_slam reports the left camera in body axes; the ground truth is the pose of the rig's base frame
        self.T_body_base = T_BODY_OPTICAL @ np.linalg.inv(T_BASE_LIDAR @ T_lidar_rect)

    def params(self):
        left = np.hstack([self.K, np.zeros((3, 1))])
        right = left.copy()
        right[0, 3] = -FOCAL * self.baseline
        return {side: {'rect_size': [float(WIDTH), float(HEIGHT)], 'p': [float(v) for v in P.ravel()]}
                for side, P in (('left', left), ('right', right))}

    def warp(self, side, image):
        image = cv2.remap(image, *self.maps[side], cv2.INTER_LINEAR)
        return cv2.createCLAHE(self.clahe, (4, 11)).apply(image) if self.clahe > 0 else image


# ----------------------------------------------------------------------------- configuration
def write_config(args, pairs):
    with open(args.config) as f:
        cfg = yaml.safe_load(f)
    params = cfg['/**']['ros__parameters']
    params['debug_mode'] = True  # keyframe_path is a debug topic
    topics, extrinsics = zip(*(({f'{side}_cam_topic': IMAGE_TOPIC.format(pair.name, side) for side in ('left', 'right')},
                                {'camera_rotation': [float(v) for v in pair.T_imu_rect[:3, :3].ravel()],
                                 'camera_translation': [float(v) for v in pair.T_imu_rect[:3, 3]]}) for pair in pairs))
    params['input'] = {**topics[0], 'gps_fix_topic': '', 'imu_topic': IMU_TOPIC}
    params['imu'].update(extrinsics[0])
    params['tracking']['rectification'] = {'enable': False, **pairs[0].params()}
    if len(pairs) > 1:
        params['input']['extra_pairs'] = [pair.name for pair in pairs[1:]]
        params['extra_pairs'] = {pair.name: {**topics[i], **extrinsics[i], 'rectification': {'enable': False, **pair.params()}}
                                 for i, pair in enumerate(pairs) if i > 0}
    for item in args.set:
        key, value = item.split('=', 1)
        *groups, leaf = key.split('.')
        node = params
        for group in groups:
            node = node.setdefault(group, {})
        value = yaml.safe_load(value)
        if isinstance(node.get(leaf), float) and isinstance(value, int) and not isinstance(value, bool):
            value = float(value)  # ROS parameters are strictly typed
        node[leaf] = value
    path = os.path.join(args.out, 'config.yaml')
    with open(path, 'w') as f:
        yaml.safe_dump(cfg, f, sort_keys=False, default_flow_style=None)
    return path


# ----------------------------------------------------------------------------- playback
class Player:
    """Paced stereo player (rclpy)."""

    def __init__(self, args, pairs, proc):
        import rclpy
        from nav_msgs.msg import Odometry, Path
        from rclpy.qos import QoSProfile, ReliabilityPolicy
        from sensor_msgs.msg import Image, Imu
        self.rclpy, self.Image = rclpy, Image
        self.args, self.pairs, self.proc = args, pairs, proc
        self.cameras = sorted({name for pair in pairs for name in PAIRS[pair.name]})
        rclpy.init()
        self.node = rclpy.create_node('visual_slam_eval_player')
        qos = QoSProfile(depth=10, reliability=ReliabilityPolicy.RELIABLE)
        self.pubs = [self.node.create_publisher(Image, topic, qos) for topic in (IMAGE_TOPIC.format(pair.name, side) for pair in pairs for side in ('left', 'right'))]
        self.imu_pub = self.node.create_publisher(Imu, IMU_TOPIC, QoSProfile(depth=2000, reliability=ReliabilityPolicy.RELIABLE))
        self.odometry = []  # (stamp_ns, position, quaternion) of the left camera body
        self.keyframe_path = None
        self.last_path_wall = time.monotonic()
        self.node.create_subscription(Odometry, '/visual_slam/tracking/odom', self.on_odometry, 1000)
        self.node.create_subscription(Path, '/visual_slam/global_graph/keyframe_path', self.on_path, qos)

    def on_odometry(self, msg):
        p, q = msg.pose.pose.position, msg.pose.pose.orientation
        self.odometry.append((msg.header.stamp.sec * 10**9 + msg.header.stamp.nanosec, (p.x, p.y, p.z), (q.x, q.y, q.z, q.w)))

    def on_path(self, msg):
        self.keyframe_path = msg
        self.last_path_wall = time.monotonic()

    def spin(self, seconds):
        end = time.monotonic() + seconds
        while time.monotonic() < end:
            self.rclpy.spin_once(self.node, timeout_sec=min(0.02, max(0.0, end - time.monotonic())))

    def check_alive(self):
        if self.proc.poll() is not None:
            raise RuntimeError(f'visual_slam_node exited with code {self.proc.returncode}')

    def sensor_data(self):
        """(bag time [s], stamp_ns, jpeg of every camera, imu) of every synchronous set; imu = serialized messages up to its stamp."""
        import rosbag2_py
        from rclpy.serialization import deserialize_message
        from sensor_msgs.msg import CompressedImage
        reader = rosbag2_py.SequentialReader()
        reader.open(rosbag2_py.StorageOptions(uri=self.args.bag, storage_id=self.args.storage), rosbag2_py.ConverterOptions('cdr', 'cdr'))
        topics = [CAMERA_TOPIC.format(name) for name in self.cameras]
        reader.set_filter(rosbag2_py.StorageFilter(topics=[*topics, IMU_TOPIC]))
        cameras = [collections.deque() for _ in topics]
        frames, imu = collections.deque(), []
        first, imu_stamp = None, 0
        while reader.has_next():
            topic, raw, stamp = reader.read_next()
            first = stamp if first is None else first
            elapsed = (stamp - first) * 1e-9
            if self.args.duration > 0 and elapsed > self.args.start + self.args.duration:
                return
            if topic == IMU_TOPIC:
                if elapsed >= self.args.start - 0.5:
                    imu.append(raw)
                    seconds, nanoseconds = struct.unpack_from('<iI', raw, 4)  # std_msgs/Header comes first
                    imu_stamp = seconds * 10**9 + nanoseconds
            elif elapsed >= self.args.start:
                msg = deserialize_message(raw, CompressedImage)
                cameras[topics.index(topic)].append((msg.header.stamp.sec * 10**9 + msg.header.stamp.nanosec, msg.data))
            while all(cameras):
                stamps = [camera[0][0] for camera in cameras]
                if max(stamps) - min(stamps) <= MAX_STAMP_DIFF_S * 1e9:
                    frames.append((elapsed, stamps[0], [camera.popleft()[1] for camera in cameras]))
                else:
                    cameras[stamps.index(min(stamps))].popleft()
            while frames and frames[0][1] <= imu_stamp:
                yield (*frames.popleft(), imu)
                imu = []

    def warped_data(self):
        """sensor_data() with the images decoded and rectified ahead of time by a thread pool, in order."""
        cv2.setNumThreads(1)  # the pool is the parallelism; leave the other cores to the SLAM node
        with concurrent.futures.ThreadPoolExecutor(4) as pool:
            jobs = collections.deque()
            for elapsed, stamp, jpegs, imu in self.sensor_data():
                jobs.append((elapsed, stamp, [pool.submit(self.warp, name, jpeg) for name, jpeg in zip(self.cameras, jpegs)], imu))
                if len(jobs) >= 12:
                    yield self.finish(*jobs.popleft())
            for job in jobs:
                yield self.finish(*job)

    def warp(self, camera, jpeg):
        """{(pair index, side): image} of everything one camera contributes to."""
        image = cv2.imdecode(np.frombuffer(jpeg, np.uint8), cv2.IMREAD_GRAYSCALE)
        return {(i, side): pair.warp(side, image) for i, pair in enumerate(self.pairs) for side in (0, 1) if PAIRS[pair.name][side] == camera}

    def finish(self, elapsed, stamp, warps, imu):
        images = {key: image for warp in warps for key, image in warp.result().items()}
        return elapsed, stamp, [images[key] for key in sorted(images)], imu

    def publish(self, stamp, images, imu):
        for raw in imu:
            self.imu_pub.publish(raw)
        for publisher, image in zip(self.pubs, images):
            msg = self.Image()
            msg.header.stamp.sec, msg.header.stamp.nanosec = stamp // 10**9, stamp % 10**9
            msg.header.frame_id = 'spires_left'
            msg.height, msg.width = image.shape[:2]
            msg.encoding, msg.step = 'mono8', image.shape[1]
            msg.data = array.array('B', image.tobytes())
            publisher.publish(msg)

    def run(self):
        start = time.monotonic()
        while min(p.get_subscription_count() for p in (*self.pubs, self.imu_pub)) == 0:
            self.spin(0.1)
            self.check_alive()
            if time.monotonic() - start > 30:
                raise RuntimeError('visual_slam_node did not subscribe within 30 s')
        self.spin(1.0)

        pairs = skipped = 0
        play0 = None
        wall0 = last_print = time.monotonic()
        for elapsed, stamp, images, imu in self.warped_data():
            if self.args.rate > 0:
                play0 = play0 or (time.monotonic(), elapsed)
                self.spin(play0[0] + (elapsed - play0[1]) / self.args.rate - time.monotonic())
            skipped += self.wait_for_answers(pairs - skipped, self.args.max_in_flight - 1)
            self.publish(stamp, images, imu)
            pairs += 1
            self.rclpy.spin_once(self.node, timeout_sec=0.0)
            now = time.monotonic()
            if now - last_print > 5.0:
                keyframes = len(self.keyframe_path.poses) if self.keyframe_path else 0
                print(f'[eval] bag {elapsed:6.1f}s | pairs {pairs:5d} | {pairs / (now - wall0):5.1f} Hz | keyframes {keyframes}', flush=True)
                last_print = now
                self.check_alive()
        skipped += self.wait_for_answers(pairs - skipped, 0)
        wall = time.monotonic() - wall0
        print(f'[eval] playback done: {pairs} pairs in {wall:.1f}s ({pairs / wall:.1f} Hz), {len(self.odometry)} answered, {skipped} unanswered')
        # let the mapping thread finish its queue
        drain0 = time.monotonic()
        while time.monotonic() - max(self.last_path_wall, drain0) < 3.0 and time.monotonic() - drain0 < 60.0:
            self.spin(0.1)
        return {'pairs': pairs, 'unanswered': skipped, 'wall_s': wall, 'fps': pairs / wall}

    def wait_for_answers(self, published, allowed):
        """Blocks until at most `allowed` pairs are open; returns how many were given up."""
        # Frames before map initialization are never answered: do not wait the full timeout for them.
        deadline = time.monotonic() + (self.args.timeout if self.odometry else 0.3)
        while published - len(self.odometry) > allowed:
            self.rclpy.spin_once(self.node, timeout_sec=0.005)
            if time.monotonic() > deadline:
                self.check_alive()
                return max(0, published - len(self.odometry) - allowed)
        return 0

    def close(self):
        self.node.destroy_node()
        self.rclpy.try_shutdown()


# ----------------------------------------------------------------------------- result files
def to_matrices(positions, quats):
    T = np.tile(np.eye(4), (len(positions), 1, 1))
    T[:, :3, :3] = tm.quat_to_rot(np.asarray(quats).reshape(-1, 4))
    T[:, :3, 3] = positions
    return T


def to_trajectory(stamps, T):
    return tm.Trajectory(stamps, T[:, :3, 3], tm.rot_to_quat(T[:, :3, :3]))


def write_trajectories(out, player, T_body_base, events):
    """odom_online (as published), keyframes (final graph) and slam (each frame hung on its final keyframe).

    The step from the keyframe to the frame is taken in the VIO world: the published poses jump when a loop closes."""
    stamps = np.array([o[0] for o in player.odometry]) * 1e-9
    online = to_matrices([o[1] for o in player.odometry], [o[2] for o in player.odometry])
    poses = player.keyframe_path.poses if player.keyframe_path else []
    kf_stamps = np.array([p.header.stamp.sec + p.header.stamp.nanosec * 1e-9 for p in poses])
    keyframes = to_matrices([(p.pose.position.x, p.pose.position.y, p.pose.position.z) for p in poses],
                            [(p.pose.orientation.x, p.pose.orientation.y, p.pose.orientation.z, p.pose.orientation.w) for p in poses])

    vio = np.array([event[-7:] for event in events if event[0] == 'tracking'], dtype=float).reshape(-1, 7)
    if len(vio) != len(stamps):
        raise RuntimeError(f'{len(vio)} tracked frames in the log but {len(stamps)} odometry messages')
    vio = to_matrices(vio[:, :3], vio[:, 3:])

    slam = online.copy()
    for i, stamp in enumerate(stamps):
        k = bisect.bisect_right(kf_stamps, stamp + 1e-4) - 1
        while k >= 0:
            j = int(np.argmin(np.abs(stamps - kf_stamps[k])))
            if abs(stamps[j] - kf_stamps[k]) < 1e-3:
                slam[i] = keyframes[k] @ np.linalg.inv(vio[j]) @ vio[i]
                break
            k -= 1
    result = {}
    for name, t, T in (('slam', stamps, slam), ('odom_online', stamps, online), ('keyframes', kf_stamps, keyframes)):
        result[name] = to_trajectory(t, T @ T_body_base)
        tm.save_tum(os.path.join(out, f'{name}.tum'), result[name])
    return result


LOG = {name: re.compile(r'\[(\d+\.\d+)\] \[[\w.]+\]: ' + body) for name, body in {
    'features': r'Features: stamp=(\S+) left=(\d+) right=(\d+) stereo_points=(\d+) extract_ms=([\d.]+)',
    'tracking': r'Tracking: stamp=(\S+) stage=(\w+) tracked=(\d+) landmarks=(\d+) track_ms=([\d.]+) '
                r'v=\[(\S+) (\S+) (\S+)\] bg=\[(\S+) (\S+) (\S+)\] ba=\[(\S+) (\S+) (\S+)\] g=\[(\S+) (\S+) (\S+)\] '
                r'vio=\[(\S+) (\S+) (\S+) (\S+) (\S+) (\S+) (\S+)\]',
    'selected': r'Keyframe selected: id=(\d+) (.*)',
    'keyframe': r'Keyframe added: id=(\d+) (.*)',
    'pgo': r'Pose graph optimized: nodes=(\d+) edges=(\d+) (.*) time_ms=([\d.]+)',
    'loop': r'Loop closure detected: current=(\d+) matched=(\d+) inliers=(\d+) correction=([\d.]+)m ([\d.]+)deg',
    'loop_rejected': r'Loop rejected \(correction gate\): current=(\d+) matched=(\d+) correction=([\d.]+)m ([\d.]+)deg inliers=(\d+)',
    'no_imu': r'(No IMU data for the frame.*|Dropping frames: no IMU data.*)',
}.items()}


def parse_log(path):
    events = []
    with open(path, errors='replace') as f:
        for line in f:
            for name, pattern in LOG.items():
                match = pattern.search(line)
                if match:
                    events.append((name, *match.groups()))
                    break
    return events


def write_csv(path, header, rows):
    with open(path, 'w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(header)
        writer.writerows(rows)


VIO_COLUMNS = [f'{name}{axis}' for name in ('v', 'bg', 'ba', 'g') for axis in 'xyz']


def write_csvs(out, trajectories, events):
    pose = lambda t, i: [f'{v:.6f}' for v in t.positions[i]] + [f'{v:.7f}' for v in t.quats[i]]  # noqa: E731

    # one Tracking line and one odometry message per tracked frame, in the same order
    frames, features, selected = [], {}, None
    for name, wall, *v in events:
        if name == 'features':
            features[v[0]] = v[1:]
        elif name == 'tracking':
            stamp, *v = v
            n_left, n_right, n_stereo, extract_ms = features.pop(stamp)
            frames.append([extract_ms, v[3], f'{float(extract_ms) + float(v[3]):.2f}', n_left, n_right, n_stereo, *v[:3], int(selected is not None), -1 if selected is None else selected, *v[4:-7]])
            selected = None
        elif name == 'selected':  # precedes the Tracking line of its frame
            selected = int(v[0])
    online = trajectories['odom_online']
    write_csv(os.path.join(out, 'frontend.csv'),
              ['frame', 'stamp', 't_extract_ms', 't_track_ms', 't_total_ms', 'n_left', 'n_right', 'n_stereo', 'stage', 'n_tracked',
               'n_landmarks', 'is_keyframe', 'kf_id', *VIO_COLUMNS, 'px', 'py', 'pz', 'qx', 'qy', 'qz', 'qw'],
              [[i, f'{online.stamps[i]:.6f}', *row, *pose(online, i)] for i, row in enumerate(frames)])

    accepted = [int(v[0]) for name, _, *v in events if name == 'keyframe']
    keyframes = trajectories['keyframes']
    kf_stamp = dict(zip(accepted, keyframes.stamps))
    write_csv(os.path.join(out, 'keyframes.csv'), ['kf_id', 'stamp', 'x', 'y', 'z', 'qx', 'qy', 'qz', 'qw'],
              [[kf, f'{keyframes.stamps[i]:.6f}', *pose(keyframes, i)] for i, kf in enumerate(accepted[:len(keyframes)])])

    loops = []
    for name, wall, *v in events:
        if name in ('loop', 'loop_rejected'):
            current, matched = int(v[0]), int(v[1])
            inliers, shift, angle = (v[2], v[3], v[4]) if name == 'loop' else (v[4], v[2], v[3])
            loops.append([wall, current, matched, f'{kf_stamp.get(current, float("nan")):.6f}', f'{kf_stamp.get(matched, float("nan")):.6f}',
                          inliers, shift, angle, int(name == 'loop'), '' if name == 'loop' else 'correction_gate'])
    write_csv(os.path.join(out, 'loops.csv'), ['wall', 'query_id', 'cand_id', 'query_stamp', 'cand_stamp', 'inliers', 'correction_m',
                                               'correction_deg', 'accepted', 'reason'], loops)

    backend = []
    for name, wall, *v in events:
        if name == 'pgo':
            backend.append([wall, name, v[3], v[0], int(v[1]) - int(v[0]) + 1, v[2]])
        elif name in ('keyframe', 'no_imu'):
            duration = re.search(r'time_ms=([\d.]+)', v[-1])
            backend.append([wall, name, duration[1] if duration else '', '', '', ' '.join(v)])
    write_csv(os.path.join(out, 'backend.csv'), ['wall', 'event', 'duration_ms', 'n_nodes', 'n_loop_edges', 'info'], backend)

    count = collections.Counter(name for name, *_ in events)
    imu_only = sum(row[6] == 'imu_only' for row in frames)
    total = np.array([float(row[2]) for row in frames])
    return {'frames': len(frames), 'imu_only_frames': imu_only, 'keyframes': len(accepted),
            'loops_accepted': count['loop'], 'loops_rejected': count['loop_rejected'],
            'frontend_mean_ms': float(total.mean()) if len(total) else float('nan'),
            'frontend_p95_ms': float(np.percentile(total, 95)) if len(total) else float('nan')}


def write_metrics(args, metrics):
    with open(os.path.join(args.out, 'metrics.json'), 'w') as f:
        json.dump(metrics, f, indent=1)
    names = [n for n in ('slam', 'odom_online', 'keyframes') if n in metrics]
    keys = list(dict.fromkeys(k for n in names for k in metrics[n]))
    write_csv(os.path.join(args.out, 'metrics.csv'), ['traj', *keys], [[n, *(metrics[n].get(k, '') for k in keys)] for n in names])

    row = {'run': os.path.basename(args.out), 'time': f'{datetime.datetime.now():%Y-%m-%d %H:%M:%S}', 'sequence': args.sequence,
           'pair': args.pair, 'clahe': args.clahe, 'config': os.path.basename(args.config), 'overrides': ' '.join(args.set), 'rate': args.rate,
           'start_s': args.start, 'duration_s': args.duration}
    for name in ('slam', 'odom_online'):
        for key in ('ate_trans_rmse', 'ate_rot_rmse_deg', 'rpe_trans_rmse', 'rpe_rot_rmse_deg', 'kitti_trans_pct', 'kitti_rot_deg_per_100m'):
            row[f'{name}_{key}'] = metrics.get(name, {}).get(key, '')
    row.update({'length_m': metrics.get('slam', {}).get('length_m', ''), **metrics['runtime']})
    path = os.path.join(os.path.dirname(args.out), 'summary.csv')
    is_new = not os.path.exists(path)
    with open(path, 'a', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(row))
        if is_new:
            writer.writeheader()
        writer.writerow(row)
    return path


def evaluate(args, player, T_body_base, runtime):
    if len(player.odometry) < 10:
        raise RuntimeError('fewer than 10 poses were produced')
    events = parse_log(os.path.join(args.out, 'node.log'))
    trajectories = write_trajectories(args.out, player, T_body_base, events)
    gt = tm.load_tum(args.gt)
    tm.save_tum(os.path.join(args.out, 'gt.tum'), gt)
    metrics = tm.evaluate_dir(args.out, gt, names=('slam', 'odom_online', 'keyframes'))
    metrics['runtime'] = {**runtime, **write_csvs(args.out, trajectories, events)}
    summary = write_metrics(args, metrics)
    print(tm.format_table(metrics))
    print('[eval] ' + ', '.join(f'{k}={v:.1f}' if isinstance(v, float) else f'{k}={v}' for k, v in metrics['runtime'].items()))
    print(f'[eval] summary row appended to {summary}')


def stop(proc, timeout=20):
    if proc and proc.poll() is None:
        proc.send_signal(signal.SIGINT)
        try:
            proc.wait(timeout=timeout)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait()


def main():
    args = parse_args()
    os.makedirs(args.out, exist_ok=True)
    pairs = [VirtualStereo(args.calib, name, args.clahe) for name in SETUPS[args.pair]]
    config = write_config(args, pairs)
    print(f'[eval] bag:        {args.bag} ({", ".join(f"{pair.name} with {pair.baseline * 100:.1f} cm baseline" for pair in pairs)})\n[eval] result dir: {args.out}', flush=True)

    from ament_index_python.packages import get_package_prefix
    binary = os.path.join(get_package_prefix('visual_slam'), 'lib', 'visual_slam', 'visual_slam_node')
    node = rviz = player = None
    log_path = os.path.join(args.out, 'node.log')
    try:
        with open(log_path, 'w') as log:
            node = subprocess.Popen([binary, '--ros-args', '--params-file', config], stdout=log, stderr=subprocess.STDOUT)
        if args.rviz:
            rviz = subprocess.Popen(['rviz2', '-d', package_file('rviz', 'visual_slam.rviz')], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        player = Player(args, pairs, node)
        runtime = player.run()
        stop(node)
        evaluate(args, player, pairs[0].T_body_base, runtime)
    except KeyboardInterrupt:
        print('[eval] interrupted')
    except RuntimeError as error:
        with open(log_path, errors='replace') as f:
            print(f'[eval] error: {error}\n[eval] node.log (last lines):\n' + ''.join(f.readlines()[-20:]))
        sys.exit(1)
    finally:
        if player:
            player.close()
        stop(node)
        stop(rviz)


if __name__ == '__main__':
    main()
