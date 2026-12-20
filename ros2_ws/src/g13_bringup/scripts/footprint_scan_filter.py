#!/usr/bin/env python3
"""Drop lidar returns that fall inside the robot footprint (self-hits on frame/columns).

Sub: /scan_raw (urg_node2)   Pub: /scan (used by slam_toolbox, Nav2 costmaps, collision monitor)
Params: laser_x/y/yaw (laser pose in base_link), half_length/half_width (footprint box), margin.
"""
import math

import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import LaserScan


class FootprintScanFilter(Node):
    def __init__(self):
        super().__init__('footprint_scan_filter')
        p = self.declare_parameter
        self.lx = p('laser_x', 0.0).value
        self.ly = p('laser_y', 0.0).value
        self.lyaw = p('laser_yaw', 0.0).value
        self.hl = p('half_length', 0.375).value
        self.hw = p('half_width', 0.335).value
        self.margin = p('margin', 0.02).value
        self.speckle = p('speckle_filter', True).value   # drop single-beam returns that match neither neighbour
        self.cache = None
        self.pub = self.create_publisher(LaserScan, 'scan', qos_profile_sensor_data)
        self.create_subscription(LaserScan, 'scan_raw', self.cb, qos_profile_sensor_data)
        self.n_msgs = 0
        self.get_logger().info(
            f'laser @ ({self.lx:.3f},{self.ly:.3f},{math.degrees(self.lyaw):.0f}deg), '
            f'dropping returns inside {2*self.hl:.2f} x {2*self.hw:.2f} m footprint (+{self.margin} m)')

    def cb(self, m):
        r = np.asarray(m.ranges, dtype=np.float32)
        key = (len(r), m.angle_min, m.angle_increment)
        if self.cache is None or self.cache[0] != key:
            a = m.angle_min + np.arange(len(r)) * m.angle_increment + self.lyaw
            self.cache = (key, np.cos(a), np.sin(a))
        _, c, s = self.cache
        xb = self.lx + r * c
        yb = self.ly + r * s
        inside = (np.abs(xb) <= self.hl + self.margin) & (np.abs(yb) <= self.hw + self.margin)
        r = r.copy()
        r[inside] = np.inf
        if self.speckle and len(r) > 2:
            # URG mixed-pixel / noise: an isolated return disagrees with BOTH neighbours.
            # Thin real objects (chair legs) hit >= 2 adjacent beams and survive.
            tol = 0.05 + 0.03 * np.where(np.isfinite(r), r, 0.0)
            prev = np.r_[np.inf, r[:-1]]
            nxt = np.r_[r[1:], np.inf]
            iso = np.isfinite(r) & ~(np.abs(r - prev) <= tol) & ~(np.abs(r - nxt) <= tol)
            r[iso] = np.inf
            inside = inside | iso
        m.ranges = r.tolist()
        if m.intensities:
            i = np.asarray(m.intensities, dtype=np.float32)
            i[inside] = 0.0
            m.intensities = i.tolist()
        self.pub.publish(m)
        self.n_msgs += 1
        if self.n_msgs == 50:
            self.get_logger().info(f'filtering OK; last scan dropped {int(inside.sum())} self-hit beams')


def main():
    rclpy.init()
    try:
        rclpy.spin(FootprintScanFilter())
    except (KeyboardInterrupt, rclpy.executors.ExternalShutdownException):
        pass
    finally:
        rclpy.try_shutdown()


if __name__ == '__main__':
    main()
