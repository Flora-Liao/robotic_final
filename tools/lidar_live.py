#!/usr/bin/env python3
"""Live viewer + handheld scan-matching map for Hokuyo URG-04LX-UG01 (no ROS needed).

Left:  current scan (sensor frame, x = forward).
Right: map built by ICP scan-to-map matching as you walk.

Keys (focus the plot window):  s = save map   r = reset map   q = quit (also saves)
Tips: hold the LiDAR level, walk slowly, turn slowly. Fast spins break tracking.
"""
import argparse
import os
import sys
import threading
import time

import matplotlib.pyplot as plt
import numpy as np
import serial
from scipy.spatial import cKDTree

STEP_FIRST, STEP_LAST, STEP_FRONT = 44, 725, 384
RAD_PER_STEP = 2 * np.pi / 1024
ANGLES = (np.arange(STEP_FIRST, STEP_LAST + 1) - STEP_FRONT) * RAD_PER_STEP


# ---------------------------------------------------------------- sensor
class URG:
    """Hokuyo SCIP2.0 client. Survives USB drop-outs: scan() returns None while reconnecting."""

    def __init__(self, port):
        self.port = port
        self.p = None
        self.reconnects = 0
        self._open()

    def _open(self):
        self.p = serial.Serial(self.port, 115200, timeout=1)
        self._cmd("QT")
        lines = self._cmd("BM").split("\n")
        if len(lines) < 2 or not lines[1].startswith(("00", "02")):
            raise RuntimeError("URG did not accept BM (laser on)")

    def _reconnect(self):
        try:
            self.p.close()
        except Exception:
            pass
        self.reconnects += 1
        print(f"[URG] connection lost, reconnecting ({self.reconnects})...", flush=True)
        while True:
            time.sleep(1.0)
            try:
                self._open()
                print("[URG] reconnected", flush=True)
                return
            except Exception as e:  # device not back yet
                print(f"[URG] waiting for device: {e}", flush=True)

    def _cmd(self, c):
        self.p.reset_input_buffer()
        self.p.write((c + "\n").encode())
        return self.p.read_until(b"\n\n").decode(errors="replace")

    def scan(self):
        """Return ranges in metres (np.nan for invalid), aligned with ANGLES."""
        try:
            lines = self._cmd(f"GD{STEP_FIRST:04d}{STEP_LAST:04d}01").split("\n")
        except (serial.SerialException, OSError):
            self._reconnect()
            return None
        if len(lines) < 4 or not lines[1].startswith("00"):
            return None
        data = "".join(l[:-1] for l in lines[3:] if l)
        b = np.frombuffer(data.encode(), dtype=np.uint8).astype(np.int32) - 0x30
        n = len(b) // 3
        if n != len(ANGLES):
            return None
        b = b[: n * 3].reshape(n, 3)
        mm = (b[:, 0] << 12) | (b[:, 1] << 6) | b[:, 2]
        r = mm / 1000.0
        r[(mm < 20) | (r > 5.6)] = np.nan  # <20 are error codes
        return r

    def close(self):
        try:
            self._cmd("QT")
            self.p.close()
        except Exception:
            pass


# ---------------------------------------------------------------- geometry
def to_xy(r):
    m = np.isfinite(r)
    return np.c_[r[m] * np.cos(ANGLES[m]), r[m] * np.sin(ANGLES[m])]


def transform(pts, pose):
    x, y, th = pose
    c, s = np.cos(th), np.sin(th)
    return pts @ np.array([[c, s], [-s, c]]) + (x, y)


def voxel_down(pts, res):
    if len(pts) == 0:
        return pts
    keys = np.floor(pts / res).astype(np.int64)
    _, idx = np.unique(keys, axis=0, return_index=True)
    return pts[idx]


def icp(src, tree, dst, pose, iters=30):
    """Point-to-point ICP aligning src (sensor frame) to dst (map). Returns pose, inlier ratio."""
    pose = np.array(pose, dtype=float)
    ratio = 0.0
    for i in range(iters):
        max_d = 0.5 if i < 10 else (0.25 if i < 20 else 0.12)
        p = transform(src, pose)
        d, idx = tree.query(p, distance_upper_bound=max_d)
        m = np.isfinite(d)
        ratio = m.mean()
        if m.sum() < 30:
            break
        A, B = p[m], dst[idx[m]]
        ca, cb = A.mean(0), B.mean(0)
        U, _, Vt = np.linalg.svd((A - ca).T @ (B - cb))
        R = (U @ Vt).T
        if np.linalg.det(R) < 0:
            Vt[1] *= -1
            R = (U @ Vt).T
        dth = np.arctan2(R[1, 0], R[0, 0])
        t = cb - R @ ca
        # compose: new = delta ∘ pose
        nx, ny = R @ pose[:2] + t
        step = np.hypot(nx - pose[0], ny - pose[1])
        pose = np.array([nx, ny, pose[2] + dth])
        if abs(dth) < 1e-4 and step < 1e-4:
            break
    return pose, ratio


# ---------------------------------------------------------------- mapper
class Mapper:
    def __init__(self):
        self.reset()

    def reset(self):
        self.pose = np.zeros(3)
        self.prev_pose = np.zeros(3)
        self.key_pose = None
        self.map = np.empty((0, 2))
        self.tree = None
        self.traj = [self.pose[:2].copy()]
        self.quality = 1.0

    def update(self, scan_xy):
        src = voxel_down(scan_xy, 0.03)
        if len(src) < 40:
            return
        if self.tree is None:
            self._add(src)
            self.key_pose = self.pose.copy()
            return
        guess = self.pose + 0.5 * (self.pose - self.prev_pose)  # damped constant velocity
        new, ratio = icp(src, self.tree, self.map, guess)
        self.quality = ratio
        if ratio < 0.35:  # tracking lost-ish: keep old pose, don't pollute map
            return
        self.prev_pose, self.pose = self.pose, new
        self.traj.append(new[:2].copy())
        dk = self.pose - self.key_pose
        if np.hypot(dk[0], dk[1]) > 0.08 or abs(dk[2]) > np.radians(4):
            self._add(src)
            self.key_pose = self.pose.copy()

    def _add(self, src):
        self.map = voxel_down(np.vstack([self.map, transform(src, self.pose)]), 0.04)
        self.tree = cKDTree(self.map)


# ---------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", default="/dev/hokuyo")
    ap.add_argument("--out", default=os.path.expanduser("~/robotic_final/maps_raw"))
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    urg = URG(args.port)
    mapper = Mapper()
    latest = {"r": None, "n": 0}
    stop = threading.Event()

    def reader():
        while not stop.is_set():
            r = urg.scan()
            if r is not None:
                latest["r"] = r
                latest["n"] += 1

    threading.Thread(target=reader, daemon=True).start()

    plt.rcParams["toolbar"] = "None"
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(14, 7))
    fig.canvas.manager.set_window_title("URG-04LX live  |  s=save  r=reset  q=quit")
    for a in (a1, a2):
        a.set_aspect("equal")
        a.grid(alpha=0.3)
    a1.set_xlim(-4.5, 4.5)
    a1.set_ylim(-4.5, 4.5)
    a1.set_title("Current scan (x = forward)")
    a1.plot(0, 0, "r^", ms=10)
    scan_pts = a1.scatter([], [], s=3, c="tab:blue")
    a1.plot([0, 5.6 * np.cos(ANGLES[0])], [0, 5.6 * np.sin(ANGLES[0])], "k:", lw=0.6)
    a1.plot([0, 5.6 * np.cos(ANGLES[-1])], [0, 5.6 * np.sin(ANGLES[-1])], "k:", lw=0.6)
    map_pts = a2.scatter([], [], s=1, c="k")
    traj_ln, = a2.plot([], [], "-", c="tab:orange", lw=1)
    me, = a2.plot([], [], "r^", ms=10)
    status = fig.text(0.5, 0.01, "", ha="center", family="monospace")

    def save():
        ts = time.strftime("%Y%m%d_%H%M%S")
        base = os.path.join(args.out, f"lidar_map_{ts}")
        np.save(base + "_points.npy", mapper.map)
        np.save(base + "_traj.npy", np.array(mapper.traj))
        extent = a2.get_window_extent().transformed(fig.dpi_scale_trans.inverted())
        fig.savefig(base + ".png", bbox_inches=extent.expanded(1.1, 1.1), dpi=150)
        print("saved", base + ".png")
        status.set_text(f"saved {base}.png")

    def on_key(e):
        if e.key == "s":
            save()
        elif e.key == "r":
            mapper.reset()
        elif e.key == "q":
            stop.set()

    fig.canvas.mpl_connect("key_press_event", on_key)
    fig.canvas.mpl_connect("close_event", lambda e: stop.set())

    last_n, t0, frames = 0, time.time(), 0
    try:
        while not stop.is_set():
            if latest["n"] == last_n:
                plt.pause(0.01)
                continue
            last_n = latest["n"]
            xy = to_xy(latest["r"])
            mapper.update(xy)
            frames += 1
            hz = frames / (time.time() - t0)

            scan_pts.set_offsets(xy if len(xy) else np.empty((0, 2)))
            if len(mapper.map):
                map_pts.set_offsets(mapper.map)
                tr = np.array(mapper.traj)
                traj_ln.set_data(tr[:, 0], tr[:, 1])
                me.set_data([mapper.pose[0]], [mapper.pose[1]])
                me.set_marker((3, 0, np.degrees(mapper.pose[2]) - 90))
                lo = np.minimum(mapper.map.min(0), mapper.pose[:2]) - 0.5
                hi = np.maximum(mapper.map.max(0), mapper.pose[:2]) + 0.5
                c, half = (lo + hi) / 2, max(hi - lo) / 2
                a2.set_xlim(c[0] - half, c[0] + half)
                a2.set_ylim(c[1] - half, c[1] + half)
            q = mapper.quality
            warn = "  << TRACKING WEAK: slow down / go back" if q < 0.5 else ""
            a2.set_title(f"Map  ({len(mapper.map)} pts, match {q:.0%}){warn}",
                         color="red" if warn else "black")
            status.set_text(f"{hz:4.1f} Hz | pose x={mapper.pose[0]:+.2f} m  "
                            f"y={mapper.pose[1]:+.2f} m  th={np.degrees(mapper.pose[2]):+.0f} deg")
            plt.pause(0.001)
    except KeyboardInterrupt:
        pass
    finally:
        stop.set()
        if len(mapper.map):
            save()
        time.sleep(0.2)
        urg.close()


if __name__ == "__main__":
    sys.exit(main())
