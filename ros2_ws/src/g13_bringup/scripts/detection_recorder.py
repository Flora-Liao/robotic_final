#!/home/aup/robotic_final/venv_det/bin/python
"""Record the object-detection view to an MP4 on the robot computer (no streaming over SSH needed).

Started automatically by go_to.py (param record:=true), stops when go_to exits.  Manual:  ros2 run g13_bringup detection_recorder.py
Frame (1280x720, 10 fps, real-time paced so it lines up with a screen recording):
  left  960x720  /semantic/debug_image/compressed (YOLOE boxes + labels), wall clock + REC
  right 320x720  latest go_to log lines (/go_to/status) and what the robot says (/tts/say)
Output: ~/robotic_final/videos/demo_<time>.mp4 (H.264 via the ffmpeg bundled in imageio-ffmpeg)
"""
import os
import re
import signal
import subprocess
import sys
import threading
import time
from collections import deque

import cv2
import numpy as np
import rclpy
from PIL import Image, ImageDraw, ImageFont
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import CompressedImage
from std_msgs.msg import String

W, H, VW, FPS = 1280, 720, 960, 10
FONT = '/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc'
NON_BMP = re.compile('[\U00010000-\U0010FFFF☀-➿️]')     # emoji: not in the CJK font


def font(size):
    try:
        return ImageFont.truetype(FONT, size, index=3)     # index 3 = Traditional Chinese face
    except OSError:
        return ImageFont.load_default()


class Recorder(Node):
    def __init__(self, out):
        super().__init__('detection_recorder')
        self.frame = None
        self.frame_t = 0.0
        self.log = deque(maxlen=16)
        self.speech, self.speech_t = '', 0.0
        self.lock = threading.Lock()
        self.create_subscription(CompressedImage, 'semantic/debug_image/compressed', self.on_img, qos_profile_sensor_data)
        self.create_subscription(String, 'go_to/status', self.on_status, 50)
        self.create_subscription(String, 'tts/say', self.on_say, 10)
        self.f_small, self.f_mid, self.f_big = font(17), font(22), font(28)
        import imageio_ffmpeg
        self.out = out
        self.ff = subprocess.Popen(
            [imageio_ffmpeg.get_ffmpeg_exe(), '-loglevel', 'error', '-y', '-f', 'rawvideo', '-pix_fmt', 'bgr24',
             '-s', f'{W}x{H}', '-r', str(FPS), '-i', '-', '-c:v', 'libx264', '-preset', 'veryfast', '-crf', '23',
             '-pix_fmt', 'yuv420p', '-movflags', '+faststart', out], stdin=subprocess.PIPE)
        self.n = 0
        self.get_logger().info(f'recording detection view -> {out}')

    def on_img(self, m):
        img = cv2.imdecode(np.frombuffer(m.data, np.uint8), cv2.IMREAD_COLOR)
        if img is not None:
            with self.lock:
                self.frame, self.frame_t = img, time.time()

    def on_status(self, m):
        with self.lock:
            self.log.append((time.strftime('%H:%M:%S'), NON_BMP.sub('', m.data).strip()))

    def on_say(self, m):
        with self.lock:
            self.speech, self.speech_t = NON_BMP.sub('', m.data).strip(), time.time()

    def wrap(self, draw, text, f, width):
        lines, cur = [], ''
        for ch in text:
            if draw.textlength(cur + ch, font=f) > width:
                lines.append(cur)
                cur = ch
            else:
                cur += ch
        return lines + [cur] if cur else lines

    def compose(self):
        canvas = np.zeros((H, W, 3), np.uint8)
        with self.lock:
            frame, ft = self.frame, self.frame_t
            log, speech, st = list(self.log), self.speech, self.speech_t
        if frame is not None:
            h, w = frame.shape[:2]
            s = min(VW / w, H / h)
            fr = cv2.resize(frame, (int(w * s), int(h * s)), interpolation=cv2.INTER_LINEAR)
            y0, x0 = (H - fr.shape[0]) // 2, (VW - fr.shape[1]) // 2
            canvas[y0:y0 + fr.shape[0], x0:x0 + fr.shape[1]] = fr
        canvas[:, VW:] = (32, 32, 32)
        pil = Image.fromarray(cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB))
        d = ImageDraw.Draw(pil)
        if frame is None or time.time() - ft > 3.0:
            d.text((VW // 2 - 150, H // 2 - 20), 'waiting for detector image ...', font=self.f_mid, fill=(200, 200, 200))
        # clock + REC
        d.rectangle([8, 8, 250, 44], fill=(0, 0, 0))
        if int(time.time() * 2) % 2:
            d.ellipse([16, 17, 34, 35], fill=(230, 40, 40))
        d.text((42, 10), time.strftime('%H:%M:%S'), font=self.f_big, fill=(255, 255, 255))
        # right panel: go_to log
        x, y = VW + 12, 12
        d.text((x, y), 'go_to', font=self.f_mid, fill=(120, 200, 255))
        y += 34
        lines = []
        for ts, txt in log:
            for i, ln in enumerate(self.wrap(d, txt, self.f_small, W - x - 12)):
                lines.append(((ts + ' ') if i == 0 else '', ln))
        # newest lines must always be visible: keep as many of the LAST lines as fit, bottom-aligned
        rows, h_used, room = [], 0, H - 150 - y
        for ts, ln in reversed(lines):
            need = 21 + (20 if ts else 0)
            if h_used + need > room:
                break
            rows.append((ts, ln))
            h_used += need
        for ts, ln in reversed(rows):
            if ts:
                d.text((x, y), ts[:-1], font=self.f_small, fill=(140, 140, 140))
                y += 20
            d.text((x, y), ln, font=self.f_small, fill=(235, 235, 235))
            y += 21
        # speech subtitle (bottom of the video area), shown for 8 s
        if speech and time.time() - st < 8.0:
            sl = self.wrap(d, speech, self.f_big, VW - 80)
            top = H - 24 - 40 * len(sl)
            d.rectangle([20, top - 10, VW - 20, H - 14], fill=(0, 0, 0))
            for i, ln in enumerate(sl):
                d.text((40, top + 40 * i), ln, font=self.f_big, fill=(255, 230, 120))
        return cv2.cvtColor(np.array(pil), cv2.COLOR_RGB2BGR)

    def write_loop(self, stop):
        t0 = time.time()
        while not stop.is_set():
            self.ff.stdin.write(self.compose().tobytes())
            self.n += 1
            delay = t0 + self.n / FPS - time.time()
            if delay > 0:
                time.sleep(delay)
            elif delay < -1.0:                 # fell behind: duplicate frames keep the video real-time
                while t0 + self.n / FPS < time.time():
                    self.ff.stdin.write(self.compose().tobytes())
                    self.n += 1

    def close(self):
        try:
            self.ff.stdin.close()
            self.ff.wait(timeout=30)
        except Exception:
            self.ff.kill()
        print(f'[detection_recorder] saved {self.out} ({self.n / FPS:.0f} s)', flush=True)


def main():
    out_dir = os.path.expanduser('~/robotic_final/videos')
    os.makedirs(out_dir, exist_ok=True)
    out = os.path.join(out_dir, f'demo_{time.strftime("%Y%m%d_%H%M%S")}.mp4')
    parent = os.getppid()
    rclpy.init()
    node = Recorder(out)
    stop = threading.Event()
    signal.signal(signal.SIGTERM, lambda *a: stop.set())
    signal.signal(signal.SIGINT, lambda *a: stop.set())
    threading.Thread(target=lambda: rclpy.spin(node), daemon=True).start()
    w = threading.Thread(target=node.write_loop, args=(stop,), daemon=True)
    w.start()
    while not stop.is_set():
        if os.getppid() != parent:       # go_to died without telling us -> finish the file anyway
            break
        time.sleep(0.5)
    stop.set()
    w.join(3.0)
    node.close()
    os._exit(0)          # file is finalised; skip rclpy teardown (spin thread still running)


if __name__ == '__main__':
    main()
