#!/usr/bin/env python3

import os
from pathlib import Path

import numpy as np
import rclpy
from rclpy.node import Node
from sensor_msgs.msg import PointCloud2, PointField
from sensor_msgs_py import point_cloud2
from std_msgs.msg import Header


class BinPointCloudPublisher(Node):
    def __init__(self):
        super().__init__("bin_pointcloud_publisher")

        self.declare_parameter("bin_path", "/home/chanho/data/kitti/data_odometry_velodyne/dataset/sequences/00/velodyne/000000.bin")
        self.declare_parameter("bin_dir", "/home/chanho/data/kitti/data_odometry_velodyne/dataset/sequences/00/velodyne/")
        self.declare_parameter("topic", "/points_raw")
        self.declare_parameter("frame_id", "map")
        self.declare_parameter("rate_hz", 10.0)
        self.declare_parameter("loop", True)
        self.declare_parameter("transform_mode", "kitti_velodyne_to_visual_slam_map")
        self.declare_parameter("kitti_calib_path", "/home/chanho/data/kitti/data_odometry_calib/dataset/sequences/00/calib.txt")
        self.declare_parameter("transform_matrix", [])

        bin_path = self.get_parameter("bin_path").get_parameter_value().string_value
        bin_dir = self.get_parameter("bin_dir").get_parameter_value().string_value
        topic = self.get_parameter("topic").get_parameter_value().string_value
        self.frame_id = self.get_parameter("frame_id").get_parameter_value().string_value
        rate_hz = self.get_parameter("rate_hz").get_parameter_value().double_value
        self.loop = self.get_parameter("loop").get_parameter_value().bool_value
        self.transform_mode = self.get_parameter("transform_mode").get_parameter_value().string_value
        kitti_calib_path = self.get_parameter("kitti_calib_path").get_parameter_value().string_value
        transform_matrix = self.get_parameter("transform_matrix").get_parameter_value().double_array_value

        self.bin_files = self._collect_bin_files(bin_path, bin_dir)
        self.file_index = 0
        self.transform = self._load_transform(kitti_calib_path, transform_matrix)

        self.publisher = self.create_publisher(PointCloud2, topic, 10)
        period_sec = 1.0 / max(rate_hz, 0.1)
        self.timer = self.create_timer(period_sec, self.publish_next_cloud)

        self.get_logger().info(
            f"Publishing {len(self.bin_files)} .bin point cloud file(s) on {topic} "
            f"with frame_id={self.frame_id}, rate_hz={rate_hz:.2f}, transform_mode={self.transform_mode}"
        )

    def _collect_bin_files(self, bin_path: str, bin_dir: str):
        if bin_path:
            path = Path(os.path.expanduser(bin_path))
            if not path.is_file():
                raise FileNotFoundError(f"bin_path does not exist: {path}")
            return [path]

        if bin_dir:
            directory = Path(os.path.expanduser(bin_dir))
            if not directory.is_dir():
                raise NotADirectoryError(f"bin_dir does not exist: {directory}")
            files = sorted(directory.glob("*.bin"))
            if not files:
                raise FileNotFoundError(f"no .bin files found in: {directory}")
            return files

        raise ValueError("Set either bin_path or bin_dir parameter.")

    def publish_next_cloud(self):
        if self.file_index >= len(self.bin_files):
            if not self.loop:
                return
            self.file_index = 0

        path = self.bin_files[self.file_index]
        try:
            cloud = self._read_kitti_bin(path)
            cloud = self._transform_cloud(cloud)
        except Exception as exc:
            self.get_logger().error(f"Failed to read {path}: {exc}")
            self.file_index += 1
            return

        msg = self._to_pointcloud2(cloud)
        self.publisher.publish(msg)
        self.get_logger().debug(f"Published {path.name}: points={cloud.shape[0]}")

        self.file_index += 1

    def _read_kitti_bin(self, path: Path):
        cloud = np.fromfile(str(path), dtype=np.float32)
        if cloud.size % 4 != 0:
            raise ValueError(f"expected float32 x/y/z/intensity tuples, got {cloud.size} floats")
        return cloud.reshape((-1, 4))

    def _load_transform(self, kitti_calib_path: str, transform_matrix):
        if self.transform_mode == "none":
            return np.eye(4, dtype=np.float64)

        if transform_matrix:
            values = np.asarray(transform_matrix, dtype=np.float64)
            if values.size != 16:
                raise ValueError("transform_matrix must contain 16 row-major values")
            return values.reshape((4, 4))

        if self.transform_mode.startswith("kitti") and kitti_calib_path:
            path = Path(os.path.expanduser(kitti_calib_path))
            return self._read_kitti_tr(path)

        raise ValueError(
            "transform_mode requires either transform_matrix or kitti_calib_path "
            "(use transform_mode:=none to publish raw .bin coordinates)"
        )

    def _read_kitti_tr(self, path: Path):
        if not path.is_file():
            raise FileNotFoundError(f"kitti_calib_path does not exist: {path}")

        with path.open("r", encoding="utf-8") as calib_file:
            for line in calib_file:
                if not line.startswith("Tr:"):
                    continue
                values = np.asarray([float(v) for v in line.split()[1:]], dtype=np.float64)
                if values.size != 12:
                    raise ValueError(f"invalid KITTI Tr line in {path}")
                transform = np.eye(4, dtype=np.float64)
                transform[:3, :] = values.reshape((3, 4))
                return transform

        raise ValueError(f"KITTI calib file has no Tr line: {path}")

    def _transform_cloud(self, cloud: np.ndarray):
        if self.transform_mode == "none":
            return cloud

        xyz_h = np.ones((cloud.shape[0], 4), dtype=np.float64)
        xyz_h[:, :3] = cloud[:, :3]
        transformed_xyz = (self.transform @ xyz_h.T).T[:, :3]

        if self.transform_mode == "kitti_velodyne_to_visual_slam_map":
            optical = transformed_xyz
            transformed_xyz = np.column_stack((optical[:, 2], -optical[:, 0], -optical[:, 1]))

        transformed = cloud.copy()
        transformed[:, :3] = transformed_xyz.astype(np.float32)
        return transformed

    def _to_pointcloud2(self, cloud: np.ndarray):
        header = Header()
        header.stamp = self.get_clock().now().to_msg()
        header.frame_id = self.frame_id

        fields = [
            PointField(name="x", offset=0, datatype=PointField.FLOAT32, count=1),
            PointField(name="y", offset=4, datatype=PointField.FLOAT32, count=1),
            PointField(name="z", offset=8, datatype=PointField.FLOAT32, count=1),
            PointField(name="intensity", offset=12, datatype=PointField.FLOAT32, count=1),
        ]
        return point_cloud2.create_cloud(header, fields, cloud)


def main(args=None):
    rclpy.init(args=args)
    node = None
    try:
        node = BinPointCloudPublisher()
        rclpy.spin(node)
    except Exception as exc:
        if node is not None:
            node.get_logger().error(str(exc))
        else:
            print(exc)
    finally:
        if node is not None:
            node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
