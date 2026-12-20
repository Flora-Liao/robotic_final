#!/usr/bin/env python3
"""Record an exploration run as a time-lapse: every `period` seconds render
SLAM map + global costmap + robot pose + planned path + explore frontiers + live lidar/depth hits,
save PNG frames, and on Ctrl+C (or SIGTERM) assemble an animated GIF.

  /usr/bin/python3 ~/robotic_final/tools/explore_recorder.py [out_dir] [period_s]
"""
import math
import os
import signal
import sys
import threading
import time

import numpy as np
import rclpy
from nav_msgs.msg import OccupancyGrid, Path
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy, qos_profile_sensor_data
from sensor_msgs.msg import LaserScan
from std_msgs.msg import String
from visualization_msgs.msg import MarkerArray
import tf2_ros

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
from PIL import Image  # noqa: E402

LATCH = QoSProfile(depth=1, reliability=ReliabilityPolicy.RELIABLE, durability=DurabilityPolicy.TRANSIENT_LOCAL)


class Recorder(Node):
    def __init__(self, out, period):
        super().__init__('explore_recorder')
        self.out, self.period = out, period
        os.makedirs(out, exist_ok=True)
        self.buf = tf2_ros.Buffer()
        self.tfl = tf2_ros.TransformListener(self.buf, self)
        self.d = {}
        self.traj = []
        self.state = ''
        self.create_subscription(OccupancyGrid, '/map', lambda m: self.d.__setitem__('map', m), LATCH)
        self.create_subscription(OccupancyGrid, '/global_costmap/costmap', lambda m: self.d.__setitem__('gc', m), LATCH)
        self.create_subscription(Path, '/plan', lambda m: self.d.__setitem__('plan', m), 10)
        self.create_subscription(MarkerArray, '/explore/frontiers', lambda m: self.d.__setitem__('fr', m), 10)
        self.create_subscription(LaserScan, '/scan', lambda m: self.d.__setitem__('scan', m), qos_profile_sensor_data)
        self.create_subscription(LaserScan, '/depth_scan', lambda m: self.d.__setitem__('dscan', m), qos_profile_sensor_data)
        self.create_subscription(String, '/explore_supervisor/state', lambda m: setattr(self, 'state', m.data), LATCH)
        self.frames = []
        self.t0 = time.time()
        self.create_timer(period, self.snap)

    def tf2d(self, frame):
        t = self.buf.lookup_transform('map', frame, rclpy.time.Time())
        q = t.transform.rotation
        return t.transform.translation.x, t.transform.translation.y, 2 * math.atan2(q.z, q.w)

    @staticmethod
    def grid(m):
        I = m.info
        g = np.array(m.data, dtype=np.int16).reshape(I.height, I.width)
        ext = [I.origin.position.x, I.origin.position.x + I.width * I.resolution,
               I.origin.position.y, I.origin.position.y + I.height * I.resolution]
        return g, ext

    def scan_xy(self, m):
        x0, y0, th = self.tf2d(m.header.frame_id)
        r = np.array(m.ranges)
        a = m.angle_min + np.arange(len(r)) * m.angle_increment
        ok = np.isfinite(r)
        return x0 + r[ok] * np.cos(a[ok] + th), y0 + r[ok] * np.sin(a[ok] + th)

    def snap(self):
        if 'map' not in self.d:
            return
        try:
            rx, ry, ryaw = self.tf2d('base_link')
        except Exception:
            return
        self.traj.append((rx, ry))
        fig, ax = plt.subplots(1, 2, figsize=(14, 7))
        g, ext = self.grid(self.d['map'])
        img = np.full(g.shape + (3,), 0.75)
        img[g == 0] = 1.0
        img[g > 50] = 0.0
        ax[0].imshow(img, origin='lower', extent=ext)
        ax[0].set_title('SLAM /map (lidar)')
        if 'gc' in self.d:
            c, cext = self.grid(self.d['gc'])
            ci = np.full(c.shape + (3,), 0.75)
            ci[c == 0] = 1.0
            ci[(c > 0) & (c < 99)] = (1, .85, .4)
            ci[c == 99] = (.35, .55, 1)
            ci[c == 100] = 0.0
            ax[1].imshow(ci, origin='lower', extent=cext)
        ax[1].set_title('global costmap (black lethal / blue robot cannot fit / orange costly)')
        for a in ax:
            tr = np.array(self.traj)
            a.plot(tr[:, 0], tr[:, 1], '-', c='tab:green', lw=1.5)
            a.plot(rx, ry, 'r^', ms=11)
            a.arrow(rx, ry, 0.5 * math.cos(ryaw), 0.5 * math.sin(ryaw), color='r', width=0.03)
            if 'plan' in self.d and self.d['plan'].poses:
                p = np.array([[q.pose.position.x, q.pose.position.y] for q in self.d['plan'].poses])
                a.plot(p[:, 0], p[:, 1], '-', c='lime', lw=2.5)
            if 'fr' in self.d:
                for mk in self.d['fr'].markers:
                    if mk.points:
                        pts = np.array([[p.x, p.y] for p in mk.points])
                        a.scatter(pts[:, 0], pts[:, 1], s=4, c='tab:purple')
                    elif mk.type == 2:   # sphere = frontier goal candidate
                        a.plot(mk.pose.position.x, mk.pose.position.y, 'o', c='m', ms=6)
            a.set_xlim(rx - 5, rx + 5)
            a.set_ylim(ry - 5, ry + 5)
            a.set_aspect('equal')
            a.grid(alpha=.25)
        for key, col in (('scan', 'm'), ('dscan', 'c')):
            if key in self.d:
                try:
                    x, y = self.scan_xy(self.d[key])
                    ax[1].scatter(x, y, s=3, c=col)
                except Exception:
                    pass
        fig.suptitle(f't={time.time() - self.t0:5.0f}s  robot=({rx:+.2f},{ry:+.2f})  {self.state[:90]}', fontsize=11)
        f = os.path.join(self.out, f'frame_{len(self.frames):04d}.png')
        fig.savefig(f, dpi=60, bbox_inches='tight')
        plt.close(fig)
        self.frames.append(f)

    def make_gif(self):
        if not self.frames:
            print('no frames recorded')
            return
        imgs = [Image.open(f).convert('P', palette=Image.ADAPTIVE) for f in self.frames]
        gif = os.path.join(self.out, 'explore.gif')
        imgs[0].save(gif, save_all=True, append_images=imgs[1:], duration=400, loop=0)
        print(f'{len(self.frames)} frames -> {gif}')


def main():
    out = os.path.expanduser(sys.argv[1] if len(sys.argv) > 1 else
                             f'~/robotic_final/recordings/{time.strftime("%Y%m%d_%H%M%S")}')
    period = float(sys.argv[2]) if len(sys.argv) > 2 else 2.0
    rclpy.init()
    node = Recorder(out, period)
    stop = threading.Event()
    signal.signal(signal.SIGTERM, lambda *_: stop.set())
    try:
        while rclpy.ok() and not stop.is_set():
            rclpy.spin_once(node, timeout_sec=0.2)
    except KeyboardInterrupt:
        pass
    node.make_gif()
    rclpy.try_shutdown()


if __name__ == '__main__':
    main()
