#!/home/aup/robotic_final/venv_det/bin/python
"""Open-vocabulary detection (YOLOE-26 seg) + depth back-projection -> object observations in the map frame.

Sub:  /camera/color/image_raw, /camera/color/camera_info, /camera/depth/image_raw (aligned to colour:
      run the camera with depth_registration:=true)
Pub:  /semantic/observations  std_msgs/String (JSON list, one entry per detection with a valid 3D position)
      /semantic/debug_image/compressed  sensor_msgs/CompressedImage (annotated, low rate, small)

Each observation: {"cls": canonical class, "label": prompt that fired, "conf", "x","y","z" (map, object centroid),
                   "cx","cy" (camera position in map), "n_px", "stamp",
                   "cells": [[i,j],...] footprint = map cells (CELL m) covered by the object's depth points,
                   "size": [major, minor, height] m (PCA extent of the visible part),
                   "hist": appearance = normalised HSV colour histogram (12 hue x 4 sat + 4 value bins) of the mask}

Runs in ~/robotic_final/venv_det (ROCm PyTorch + ultralytics). Vocabulary: ~/robotic_final/ros2_ws/src/g13_bringup/config/semantic_vocab.yaml
"""
import json
import math
import os
import threading
import time

import cv2
import numpy as np
import rclpy
import yaml
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import CameraInfo, CompressedImage, Image
from std_msgs.msg import String
import tf2_ros

os.environ.setdefault('MIOPEN_FIND_MODE', '2')   # reuse compiled GPU kernels between runs


CELL = 0.10      # footprint grid (m) - must match semantic_map.py


def appearance(img_bgr, mask):
    """Colour signature of the masked pixels: 12x4 hue/saturation + 4 value bins, L2-normalised."""
    if mask.sum() < 30:
        return None
    hsv = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2HSV)
    m = mask.astype(np.uint8)
    hs = cv2.calcHist([hsv], [0, 1], m, [12, 4], [0, 180, 0, 256]).ravel()
    v = cv2.calcHist([hsv], [2], m, [4], [0, 256]).ravel()
    h = np.r_[hs / max(hs.sum(), 1), 0.5 * v / max(v.sum(), 1)]
    return h / (np.linalg.norm(h) + 1e-9)


def quat_to_R(q):
    x, y, z, w = q.x, q.y, q.z, q.w
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


class SemanticDetector(Node):
    def __init__(self):
        super().__init__('semantic_detector')
        p = self.declare_parameter
        self.model_name = p('model', 'yoloe-26s-seg.pt').value
        self.vocab_file = p('vocab', os.path.expanduser(
            '~/robotic_final/ros2_ws/src/g13_bringup/config/semantic_vocab.yaml')).value
        self.rate = p('rate_hz', 4.0).value
        self.imgsz = int(p('imgsz', 640).value)
        self.min_depth = p('min_depth', 0.3).value
        self.max_depth = p('max_depth', 4.5).value
        self.min_px = int(p('min_mask_px', 60).value)   # in depth pixels
        self.device = p('device', '0').value          # '0' = ROCm GPU, 'cpu' fallback
        self.dbg_every = int(p('debug_every_n', 1).value)     # publish annotated image every n-th frame
        self.dbg_w = int(p('debug_width', 640).value)

        vocab = yaml.safe_load(open(self.vocab_file))
        self.prompt2cls, self.thresh = {}, {}
        for cls, spec in vocab['classes'].items():
            for prompt in spec['prompts']:
                self.prompt2cls[prompt] = cls
            self.thresh[cls] = spec.get('conf', vocab.get('default_conf', 0.3))
        self.prompts = list(self.prompt2cls.keys())

        # weights + MobileCLIP text encoder (mobileclip2_b.ts) live here; ultralytics looks in the CWD,
        # so without this it would re-download ~250 MB on every start (and need network)
        os.chdir(os.path.expanduser(p('models_dir', '~/robotic_final/models').value))
        import torch
        if self.device != 'cpu':
            # ROCm on this APU: amdsmi reports 0 GPUs before CUDA init, so ultralytics would reject device=0.
            # Initialising first makes torch use the HIP runtime count (1).
            torch.cuda.init()
        from ultralytics import YOLOE   # heavy import after ROS setup
        t = time.time()
        self.model = YOLOE(self.model_name)
        self.model.set_classes(self.prompts)
        dummy = np.zeros((480, 640, 3), np.uint8)
        for _ in range(2):   # warm-up: GPU kernel compilation happens here (can take tens of seconds once)
            self.model.predict(dummy, imgsz=self.imgsz, device=self.device, verbose=False)
        self.get_logger().info(f'{self.model_name} ready on device {self.device} with {len(self.prompts)} prompts '
                               f'({len(vocab["classes"])} classes) in {time.time() - t:.1f}s')

        self.tf_buf = tf2_ros.Buffer()
        self.tf_l = tf2_ros.TransformListener(self.tf_buf, self)
        self.K = None
        self.color = None
        self.depth = None
        self.lock = threading.Lock()
        self.create_subscription(CameraInfo, 'camera/color/camera_info', self.on_info, 10)
        self.create_subscription(Image, 'camera/color/image_raw', self.on_color, qos_profile_sensor_data)
        self.create_subscription(Image, 'camera/depth/image_raw', self.on_depth, qos_profile_sensor_data)
        self.pub = self.create_publisher(String, 'semantic/observations', 10)
        self.dbg = self.create_publisher(CompressedImage, 'semantic/debug_image/compressed', 2)
        self.create_timer(1.0 / self.rate, self.step)
        self.n = 0
        self.t_last_log = time.time()
        self.lat = []

    def on_info(self, m):
        self.K = np.array(m.k).reshape(3, 3)
        self.color_frame = m.header.frame_id

    def on_color(self, m):
        with self.lock:
            self.color = m

    def on_depth(self, m):
        with self.lock:
            self.depth = m

    def step(self):
        with self.lock:
            cm, dm = self.color, self.depth
        if cm is None or dm is None or self.K is None:
            return
        img = np.frombuffer(cm.data, np.uint8).reshape(cm.height, cm.width, -1)[..., :3]
        if cm.encoding.lower().startswith('rgb'):
            img = img[..., ::-1]                    # ultralytics expects BGR
        depth = np.frombuffer(dm.data, np.uint16).reshape(dm.height, dm.width)
        if dm.header.frame_id != cm.header.frame_id:
            self.get_logger().warn(f'depth frame {dm.header.frame_id} != colour frame {cm.header.frame_id}: '
                                   'start the camera with depth_registration:=true', throttle_duration_sec=10)
            return
        # aligned depth may be decimated (e.g. 320x240 for 640x480 colour): same view, scale intrinsics
        sx, sy = depth.shape[1] / img.shape[1], depth.shape[0] / img.shape[0]
        if abs(sx - sy) > 0.02:
            self.get_logger().warn(f'depth {depth.shape} / colour {img.shape[:2]} aspect mismatch', throttle_duration_sec=10)
            return
        try:
            tr = self.tf_buf.lookup_transform('map', cm.header.frame_id, rclpy.time.Time.from_msg(cm.header.stamp),
                                              timeout=rclpy.duration.Duration(seconds=0.1))
        except Exception:
            try:
                tr = self.tf_buf.lookup_transform('map', cm.header.frame_id, rclpy.time.Time())
            except Exception as e:
                self.get_logger().warn(f'no TF map<-{cm.header.frame_id}: {e}', throttle_duration_sec=10)
                return
        R = quat_to_R(tr.transform.rotation)
        T = np.array([tr.transform.translation.x, tr.transform.translation.y, tr.transform.translation.z])

        t0 = time.time()
        res = self.model.predict(img, imgsz=self.imgsz, device=self.device, conf=min(self.thresh.values()),
                                 verbose=False, retina_masks=True)[0]
        self.lat.append(time.time() - t0)

        obs = []
        fx, fy, cx, cy = self.K[0, 0] * sx, self.K[1, 1] * sy, self.K[0, 2] * sx, self.K[1, 2] * sy
        if res.boxes is not None and len(res.boxes) and res.masks is not None:
            masks = res.masks.data.cpu().numpy() > 0.5
            for i, b in enumerate(res.boxes):
                label = self.prompts[int(b.cls)]
                cls = self.prompt2cls[label]
                conf = float(b.conf)
                if conf < self.thresh[cls]:
                    continue
                mk = masks[i]
                mk_col = mk if mk.shape == img.shape[:2] else cv2.resize(
                    mk.astype(np.uint8), (img.shape[1], img.shape[0]), interpolation=cv2.INTER_NEAREST) > 0
                if mk.shape != depth.shape:
                    mk = cv2.resize(mk.astype(np.uint8), (depth.shape[1], depth.shape[0]),
                                    interpolation=cv2.INTER_NEAREST) > 0
                k = max(3, int(7 * sx) | 1)
                mk = cv2.erode(mk.astype(np.uint8), np.ones((k, k), np.uint8)) > 0   # drop edge/background px
                d = depth[mk].astype(np.float32) / 1000.0
                ok = (d > self.min_depth) & (d < self.max_depth)
                if ok.sum() < self.min_px:
                    continue
                med = float(np.median(d[ok]))
                vs, us = np.nonzero(mk)
                sel = ok & (np.abs(d - med) < 0.25)                       # keep the object's own surface
                z = d[sel]
                xc = (us[sel] - cx) * z / fx
                yc = (vs[sel] - cy) * z / fy
                pc = np.c_[xc, yc, z].mean(axis=0)                       # centroid in camera optical frame
                pm = R @ pc + T
                # footprint + size from a wider depth band (large objects: table, sofa), minus floor points
                wide = ok & (np.abs(d - med) < 0.5)
                zw = d[wide]
                P = (R @ np.c_[(us[wide] - cx) * zw / fx, (vs[wide] - cy) * zw / fy, zw].T).T + T
                P = P[P[:, 2] > 0.04]
                if len(P) < 10:
                    P = (R @ np.c_[xc, yc, z].T).T + T
                cells = np.unique(np.floor(P[:, :2] / CELL).astype(int), axis=0)
                xy = P[:, :2] - P[:, :2].mean(0)
                ev = np.sort(np.linalg.eigvalsh(np.cov(xy.T) + 1e-6 * np.eye(2)))[::-1]
                size = [round(float(4 * math.sqrt(e)), 2) for e in ev] + \
                       [round(float(np.percentile(P[:, 2], 95) - np.percentile(P[:, 2], 5)), 2)]
                hist = appearance(img, cv2.erode(mk_col.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0)
                obs.append({'cls': cls, 'label': label, 'conf': round(conf, 3),
                            'cells': cells[:400].tolist(), 'size': size,
                            'hist': None if hist is None else [round(float(v), 4) for v in hist],
                            'x': round(float(pm[0]), 3), 'y': round(float(pm[1]), 3), 'z': round(float(pm[2]), 3),
                            'cx': round(float(T[0]), 3), 'cy': round(float(T[1]), 3),
                            'dist': round(med, 2), 'n_px': int(sel.sum()),
                            'stamp': cm.header.stamp.sec + cm.header.stamp.nanosec * 1e-9})
        if obs:
            self.pub.publish(String(data=json.dumps(obs)))
        self.n += 1
        if self.n % self.dbg_every == 0:   # annotated preview as JPEG (~50 KB): fine over the VS Code tunnel
            vis = res.plot(boxes=True, masks=True, labels=True, conf=True)
            used = ', '.join(f"{o['cls']} {o['conf']:.2f} @{o['dist']}m" for o in obs) or 'no object mapped'
            cv2.putText(vis, used, (8, vis.shape[0] - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 255), 2)
            if vis.shape[1] != self.dbg_w:
                vis = cv2.resize(vis, (self.dbg_w, int(vis.shape[0] * self.dbg_w / vis.shape[1])))
            ok, jpg = cv2.imencode('.jpg', vis, [cv2.IMWRITE_JPEG_QUALITY, 70])
            if ok:
                msg = CompressedImage()
                msg.header = cm.header
                msg.format = 'jpeg'
                msg.data = jpg.tobytes()
                self.dbg.publish(msg)
        if time.time() - self.t_last_log > 10:
            self.t_last_log = time.time()
            self.get_logger().info(f'inference {1000 * np.mean(self.lat):.0f} ms avg; last frame: '
                                   + (', '.join(f"{o['cls']}({o['conf']:.2f},{o['dist']}m)" for o in obs) or 'nothing'))
            self.lat = []


def main():
    rclpy.init()
    node = SemanticDetector()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, rclpy.executors.ExternalShutdownException):
        pass
    finally:
        rclpy.try_shutdown()


if __name__ == '__main__':
    main()
