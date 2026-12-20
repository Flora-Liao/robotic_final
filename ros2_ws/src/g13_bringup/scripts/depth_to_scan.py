#!/usr/bin/env python3
"""Depth IMAGE -> virtual LaserScan for Nav2 obstacle layers / collision monitor.

Uses the colour-aligned depth image (+ colour camera_info, scaled to the depth resolution) instead of the
camera point cloud: one less heavy stream from the camera, and it shares the data the detector already uses.

For each bearing (in base_link) keep the NEAREST point whose height above the floor is within
[min_height, max_height]; bearings with no obstacle are +inf, so the ObstacleLayer (inf_is_valid) clears them.

Sub: /camera/depth/image_raw, /camera/color/camera_info     Pub: /depth_scan (frame base_link)
"""
import math

import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import CameraInfo, Image, LaserScan
import tf2_ros


class DepthToScan(Node):
    def __init__(self):
        super().__init__('depth_to_scan')
        p = self.declare_parameter
        self.base_height = p('base_link_height', 0.178).value   # base_link above floor
        self.min_h = p('min_height', 0.06).value                # above floor
        self.max_h = p('max_height', 1.20).value
        self.range_max = p('range_max', 3.0).value
        self.range_min = p('range_min', 0.15).value
        self.fov = math.radians(p('fov_deg', 100.0).value)
        self.inc = math.radians(p('angle_increment_deg', 0.5).value)
        self.stride = int(p('pixel_stride', 2).value)          # use every n-th pixel
        self.n = int(round(self.fov / self.inc)) + 1
        self.buf = tf2_ros.Buffer()
        self.tfl = tf2_ros.TransformListener(self.buf, self)
        self.pub = self.create_publisher(LaserScan, 'depth_scan', qos_profile_sensor_data)
        self.K = None
        self.Kwh = None
        self.create_subscription(CameraInfo, 'camera/color/camera_info', self.on_info, qos_profile_sensor_data)
        self.create_subscription(Image, 'camera/depth/image_raw', self.cb, qos_profile_sensor_data)
        self.cache = None
        self.rays = None
        self.count = 0

    def on_info(self, m):
        self.K = np.array(m.k).reshape(3, 3)
        self.Kwh = (m.width, m.height)

    def tf_mat(self, frame):
        if self.cache and self.cache[0] == frame:
            return self.cache[1], self.cache[2]
        t = self.buf.lookup_transform('base_link', frame, rclpy.time.Time())
        q, T = t.transform.rotation, t.transform.translation
        x, y, z, w = q.x, q.y, q.z, q.w
        R = np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                      [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                      [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])
        self.cache = (frame, R, np.array([T.x, T.y, T.z]))   # static camera mount -> cache
        return R, self.cache[2]

    def unit_rays(self, h, w):
        """Pixel rays (z=1) in the optical frame for the strided grid, from colour intrinsics scaled to depth size."""
        key = (h, w, self.stride)
        if self.rays is not None and self.rays[0] == key:
            return self.rays[1], self.rays[2], self.rays[3]
        sx, sy = w / self.Kwh[0], h / self.Kwh[1]
        fx, fy, cx, cy = self.K[0, 0] * sx, self.K[1, 1] * sy, self.K[0, 2] * sx, self.K[1, 2] * sy
        vs, us = np.mgrid[0:h:self.stride, 0:w:self.stride]
        rx = ((us - cx) / fx).ravel()
        ry = ((vs - cy) / fy).ravel()
        self.rays = (key, rx, ry, (vs.ravel(), us.ravel()))
        return rx, ry, (vs.ravel(), us.ravel())

    def cb(self, m):
        if self.K is None:
            return
        try:
            R, T = self.tf_mat(m.header.frame_id)
        except Exception as e:
            self.get_logger().warn(f'waiting for TF base_link<-{m.header.frame_id}: {e}', throttle_duration_sec=5.0)
            return
        d = np.frombuffer(m.data, np.uint16).reshape(m.height, m.width)
        rx, ry, (vv, uu) = self.unit_rays(m.height, m.width)
        z = d[vv, uu].astype(np.float32) / 1000.0
        if not (z > 0).any():
            # Gemini 2 laser off (LDP: something very close to the lens) or depth stream broken.
            # Lidar still protects the robot; depth obstacles are simply unavailable.
            self.get_logger().warn('depth image is ALL ZERO - laser off (LDP: object/person right in front of '
                                   'the camera?) or depth stream broken', throttle_duration_sec=5.0)
        ok = (z > 0.1) & (z < self.range_max + 0.5)
        pts = np.c_[rx[ok] * z[ok], ry[ok] * z[ok], z[ok]]            # optical frame
        ranges = np.full(self.n, np.inf, dtype=np.float32)
        if len(pts):
            b = pts @ R.T + T
            h = b[:, 2] + self.base_height
            b = b[(h >= self.min_h) & (h <= self.max_h)]
            if len(b):
                r = np.hypot(b[:, 0], b[:, 1])
                ang = np.arctan2(b[:, 1], b[:, 0])
                sel = (r >= self.range_min) & (r <= self.range_max) & (np.abs(ang) <= self.fov / 2)
                idx = np.round((ang[sel] + self.fov / 2) / self.inc).astype(int)
                np.minimum.at(ranges, idx, r[sel].astype(np.float32))
        s = LaserScan()
        s.header.stamp = m.header.stamp
        s.header.frame_id = 'base_link'
        s.angle_min = -self.fov / 2
        s.angle_max = -self.fov / 2 + (self.n - 1) * self.inc
        s.angle_increment = self.inc
        s.range_min = self.range_min
        s.range_max = self.range_max
        s.ranges = ranges.tolist()
        self.pub.publish(s)
        self.count += 1
        if self.count == 20:
            self.get_logger().info(f'depth_scan OK ({m.width}x{m.height} depth): '
                                   f'{int(np.isfinite(ranges).sum())}/{self.n} bearings see an obstacle')


def main():
    rclpy.init()
    node = DepthToScan()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, rclpy.executors.ExternalShutdownException):
        pass
    finally:
        rclpy.try_shutdown()


if __name__ == '__main__':
    main()
