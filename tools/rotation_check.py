#!/usr/bin/env python3
"""Compare odometry yaw vs lidar scan-matching yaw during an in-place rotation.

Run (ROS env sourced, robot + urg running), then slowly rotate the robot in place ~45-90 deg:
  /usr/bin/python3 ~/robotic_final/tools/rotation_check.py --secs 15

Reports odom yaw change vs ICP yaw change (first vs last scan, chained through intermediate scans).
  ratio ~ +1.0  -> odom and lidar agree (good)
  ratio  < 0    -> lidar mirrored / yaw sign wrong (laser upside down or wrong frame)
  ratio != 1    -> odom yaw scale wrong (skid-steer slip) -> SLAM must rely on scan matching
"""
import argparse
import math
import os
import sys
import time

import numpy as np
import rclpy
from nav_msgs.msg import Odometry
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from scipy.spatial import cKDTree
from sensor_msgs.msg import LaserScan

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from lidar_live import icp, voxel_down  # noqa: E402


def yaw_of(q):
    return math.atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y * q.y + q.z * q.z))


def scan_xy(m):
    r = np.asarray(m.ranges, dtype=float)
    a = m.angle_min + np.arange(len(r)) * m.angle_increment
    ok = np.isfinite(r) & (r > max(m.range_min, 0.05)) & (r < min(m.range_max, 5.0))
    return np.c_[r[ok] * np.cos(a[ok]), r[ok] * np.sin(a[ok])]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--secs", type=float, default=15.0)
    a = ap.parse_args()
    rclpy.init()
    n = Node("rotation_check")
    scans, odoms = [], []
    n.create_subscription(LaserScan, "/scan", lambda m: scans.append(scan_xy(m)), qos_profile_sensor_data)
    n.create_subscription(Odometry, "/odom", lambda m: odoms.append(yaw_of(m.pose.pose.orientation)), 10)
    print(f"Recording {a.secs:.0f}s - rotate the robot slowly in place now...", flush=True)
    t0 = time.time()
    while time.time() - t0 < a.secs:
        rclpy.spin_once(n, timeout_sec=0.05)
    if len(scans) < 5 or len(odoms) < 5:
        print(f"not enough data: scans={len(scans)} odom={len(odoms)}")
        return 1

    odom_yaw = float(np.sum(np.diff(np.unwrap(odoms))))

    # chain ICP between consecutive (sub-sampled) scans
    step = max(1, len(scans) // 40)
    seq = scans[::step]
    total, bad = 0.0, 0
    for s0, s1 in zip(seq[:-1], seq[1:]):
        dst = voxel_down(s0, 0.03)
        src = voxel_down(s1, 0.03)
        best = None
        for g in (0.0, 0.15, -0.15):  # small multi-start in yaw
            pose, ratio = icp(src, cKDTree(dst), dst, np.array([0.0, 0.0, g]))
            if best is None or ratio > best[1]:
                best = (pose, ratio)
        if best[1] < 0.5:
            bad += 1
        total += best[0][2]

    print(f"scans={len(scans)} odom msgs={len(odoms)} icp pairs={len(seq)-1} weak matches={bad}")
    print(f"odom  yaw change: {math.degrees(odom_yaw):+7.1f} deg")
    print(f"lidar yaw change: {math.degrees(total):+7.1f} deg")
    if abs(total) > math.radians(5):
        print(f"ratio odom/lidar: {odom_yaw/total:+.2f}")
    else:
        print("rotate more (>20 deg) for a meaningful ratio")
    return 0


if __name__ == "__main__":
    sys.exit(main())
