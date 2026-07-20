#!/usr/bin/env python3
"""Offline ATE evaluation of the SLAM trajectory against GPS ground truth.

Reads the estimated trajectory (nav_msgs/Odometry, and optionally the last
optimized keyframe nav_msgs/Path) from a recorded result bag and the GPS fix
(sensor_msgs/NavSatFix) from the original KITTI bag. The GPS track is
converted exactly like visual_slam::GpsGroundTruth: the first fix becomes the
origin and the initial driving direction is rotated onto +x, so both
trajectories live in the same frame and the reported error is the raw ATE
(no Umeyama fitting hiding drift).

Usage:
  evaluate_trajectory.py --result-bag /path/to/recorded_result \
      --kitti-bag ~/data/kitti/2011_09_30/2011_09_30_drive_0027_sync_bag \
      [--odom-topic /visual_slam/tracking/odom] \
      [--keyframe-path-topic /visual_slam/global_graph/keyframe_path] \
      [--plot out.png]
"""

import argparse
import math
import sys

import numpy as np
from rclpy.serialization import deserialize_message
from rosbag2_py import ConverterOptions, SequentialReader, StorageOptions
from rosidl_runtime_py.utilities import get_message

EARTH_RADIUS_M = 6378137.0


def read_messages(bag_path, topics):
    reader = SequentialReader()
    reader.open(
        StorageOptions(uri=str(bag_path), storage_id=""),
        ConverterOptions(
            input_serialization_format="cdr", output_serialization_format="cdr"
        ),
    )
    type_by_topic = {
        t.name: t.type for t in reader.get_all_topics_and_types() if t.name in topics
    }
    missing = set(topics) - set(type_by_topic)
    for topic in missing:
        print(f"warning: topic {topic} not found in {bag_path}", file=sys.stderr)
    messages = {t: [] for t in topics}
    while reader.has_next():
        topic, data, _ = reader.read_next()
        if topic in type_by_topic:
            msg = deserialize_message(data, get_message(type_by_topic[topic]))
            messages[topic].append(msg)
    return messages


def stamp_sec(header):
    return header.stamp.sec + header.stamp.nanosec * 1e-9


def imu_initial_yaw(imu_msgs):
    """Yaw (rad, ENU) of the first valid absolute-orientation IMU sample."""
    for msg in imu_msgs:
        q = msg.orientation
        norm_sq = q.w * q.w + q.x * q.x + q.y * q.y + q.z * q.z
        if math.isfinite(norm_sq) and norm_sq > 1e-9:
            return math.atan2(
                2.0 * (q.w * q.z + q.x * q.y),
                1.0 - 2.0 * (q.y * q.y + q.z * q.z),
            )
    return None


def gps_to_map_frame(fixes, heading=None, min_heading_distance_m=1.5):
    """(N,4) array [t, x, y, z] in the SLAM map frame convention.

    `heading` (rad, ENU) is the initial vehicle heading — from the IMU when
    available (exact), otherwise estimated from the first GPS displacement.
    """
    origin = None
    enu = []
    for msg in fixes:
        if not all(map(math.isfinite, (msg.latitude, msg.longitude, msg.altitude))):
            continue
        if origin is None:
            origin = (msg.latitude, msg.longitude, msg.altitude)
        lat0 = math.radians(origin[0])
        east = math.radians(msg.longitude - origin[1]) * EARTH_RADIUS_M * math.cos(lat0)
        north = math.radians(msg.latitude - origin[0]) * EARTH_RADIUS_M
        up = msg.altitude - origin[2]
        enu.append((stamp_sec(msg.header), east, north, up))
    enu = np.asarray(enu)
    if len(enu) == 0:
        raise SystemExit("no usable GPS fixes")

    if heading is None:
        for _, east, north, _ in enu:
            if math.hypot(east, north) >= min_heading_distance_m:
                heading = math.atan2(north, east)
                break
    if heading is None:
        raise SystemExit("vehicle never moved far enough to define a heading")
    c, s = math.cos(-heading), math.sin(-heading)
    out = enu.copy()
    out[:, 1] = c * enu[:, 1] - s * enu[:, 2]
    out[:, 2] = s * enu[:, 1] + c * enu[:, 2]
    return out


def associate(est, gt, max_dt=0.1):
    """Nearest-stamp association; returns (est_xyz, gt_xyz) matched arrays."""
    gt_times = gt[:, 0]
    est_matched, gt_matched = [], []
    for row in est:
        i = np.searchsorted(gt_times, row[0])
        candidates = [j for j in (i - 1, i) if 0 <= j < len(gt_times)]
        j = min(candidates, key=lambda j: abs(gt_times[j] - row[0]))
        if abs(gt_times[j] - row[0]) <= max_dt:
            est_matched.append(row[1:4])
            gt_matched.append(gt[j, 1:4])
    return np.asarray(est_matched), np.asarray(gt_matched)


def report(name, est, gt):
    if len(est) == 0:
        print(f"{name}: no associated pose pairs")
        return None
    err = np.linalg.norm(est - gt, axis=1)
    err2d = np.linalg.norm(est[:, :2] - gt[:, :2], axis=1)
    print(
        f"{name}: pairs={len(err)} "
        f"ATE rmse={np.sqrt(np.mean(err ** 2)):.3f}m mean={np.mean(err):.3f}m "
        f"median={np.median(err):.3f}m max={np.max(err):.3f}m | "
        f"2D rmse={np.sqrt(np.mean(err2d ** 2)):.3f}m"
    )
    return err


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--result-bag", required=True)
    parser.add_argument("--kitti-bag", required=True)
    parser.add_argument("--odom-topic", default="/visual_slam/tracking/odom")
    parser.add_argument(
        "--keyframe-path-topic", default="/visual_slam/global_graph/keyframe_path"
    )
    parser.add_argument("--gps-topic", default="/kitti/oxts/gps/fix")
    parser.add_argument("--imu-topic", default="/kitti/oxts/imu")
    parser.add_argument("--max-dt", type=float, default=0.1)
    parser.add_argument("--plot", default="")
    args = parser.parse_args()

    kitti = read_messages(args.kitti_bag, [args.gps_topic, args.imu_topic])
    heading = imu_initial_yaw(kitti[args.imu_topic])
    if heading is not None:
        print(f"initial heading from IMU: {math.degrees(heading):.2f} deg (ENU)")
    gt = gps_to_map_frame(kitti[args.gps_topic], heading=heading)

    result = read_messages(
        args.result_bag, [args.odom_topic, args.keyframe_path_topic]
    )
    odom = np.asarray(
        [
            (
                stamp_sec(m.header),
                m.pose.pose.position.x,
                m.pose.pose.position.y,
                m.pose.pose.position.z,
            )
            for m in result[args.odom_topic]
        ]
    )
    if len(odom) == 0:
        raise SystemExit(f"no odometry on {args.odom_topic}")

    est_xyz, gt_xyz = associate(odom, gt, args.max_dt)
    report("online odometry", est_xyz, gt_xyz)

    kf_xyz = kf_gt_xyz = None
    paths = result[args.keyframe_path_topic]
    if paths:
        kf = np.asarray(
            [
                (
                    stamp_sec(p.header),
                    p.pose.position.x,
                    p.pose.position.y,
                    p.pose.position.z,
                )
                for p in paths[-1].poses
            ]
        )
        kf_xyz, kf_gt_xyz = associate(kf, gt, args.max_dt)
        report("optimized keyframes", kf_xyz, kf_gt_xyz)

    if args.plot:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        fig, ax = plt.subplots(figsize=(9, 9))
        ax.plot(gt[:, 1], gt[:, 2], "k-", lw=1.5, label="GPS ground truth")
        ax.plot(odom[:, 1], odom[:, 2], "b-", lw=1.0, label="online odometry")
        if kf_xyz is not None and len(kf_xyz):
            ax.plot(kf_xyz[:, 0], kf_xyz[:, 1], "r--", lw=1.0, label="optimized keyframes")
        ax.set_aspect("equal")
        ax.grid(True, alpha=0.3)
        ax.set_xlabel("x [m]")
        ax.set_ylabel("y [m]")
        ax.legend()
        fig.savefig(args.plot, dpi=130, bbox_inches="tight")
        print(f"plot saved to {args.plot}")


if __name__ == "__main__":
    main()
