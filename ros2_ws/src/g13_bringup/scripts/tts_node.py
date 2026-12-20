#!/home/aup/robotic_final/venv_det/bin/python
"""Text-to-speech node: says whatever arrives on /tts/say.

Sub: /tts/say  std_msgs/String (plain text)
1. Edge-TTS (online, natural Taiwanese Mandarin voice zh-TW-HsiaoChenNeural), 8 s timeout
2. fallback Piper (offline, ~/robotic_final/models/piper/zh_CN-huayan-medium.onnx)
Plays through PipeWire (pw-play). If only PipeWire's "Dummy Output" exists (no speaker plugged into the robot
computer) it warns once and keeps the audio file in ~/robotic_final/tts/ so nothing is lost.
"""
import os
import queue
import subprocess
import threading
import time

import rclpy
from rclpy.node import Node
from std_msgs.msg import String

VENV = '/home/aup/robotic_final/venv_det/bin'
PIPER_MODEL = os.path.expanduser('~/robotic_final/models/piper/zh_CN-huayan-medium.onnx')
OUT = os.path.expanduser('~/robotic_final/tts')
ENV = dict(os.environ, XDG_RUNTIME_DIR=f'/run/user/{os.getuid()}')


class TTS(Node):
    def __init__(self):
        super().__init__('tts')
        self.voice = self.declare_parameter('voice', 'zh-TW-HsiaoChenNeural').value
        self.engine = self.declare_parameter('engine', 'auto').value      # auto | edge | piper
        os.makedirs(OUT, exist_ok=True)
        self.q = queue.Queue()
        self.create_subscription(String, 'tts/say', lambda m: self.q.put(m.data), 10)
        threading.Thread(target=self.worker, daemon=True).start()
        self.speaker_ok = self.check_speaker(log=True)

    def check_speaker(self, log=False):
        try:
            st = subprocess.run(['wpctl', 'status'], capture_output=True, text=True, env=ENV, timeout=5).stdout
            sinks = st.split('Sinks:')[1].split('Sources:')[0] if 'Sinks:' in st else ''
            real = [l for l in sinks.splitlines() if '.' in l and 'Dummy Output' not in l]
            if log:
                if real:
                    self.get_logger().info('speaker found: ' + real[0].strip(' │*'))
                else:
                    self.get_logger().warn('NO SPEAKER: only "Dummy Output" - plug a USB/3.5 mm/Bluetooth speaker into '
                                           'the robot computer. Speech is still synthesised and saved to ' + OUT)
            return bool(real)
        except Exception as e:
            if log:
                self.get_logger().warn(f'cannot query PipeWire ({e})')
            return False

    def synth(self, text, base):
        if self.engine in ('auto', 'edge'):
            mp3 = base + '.mp3'
            try:
                subprocess.run([f'{VENV}/edge-tts', '--voice', self.voice, '--text', text, '--write-media', mp3],
                               check=True, timeout=8, capture_output=True)
                if os.path.getsize(mp3) > 1000:
                    return mp3, 'edge'
            except Exception as e:
                self.get_logger().warn(f'Edge-TTS failed ({type(e).__name__}) - using offline Piper')
        wav = base + '.wav'
        subprocess.run([f'{VENV}/piper', '-m', PIPER_MODEL, '-f', wav], input=text, text=True,
                       check=True, timeout=30, capture_output=True)
        return wav, 'piper'

    def worker(self):
        while True:
            text = self.q.get()
            if not text.strip():
                continue
            t = time.time()
            base = os.path.join(OUT, time.strftime('%Y%m%d_%H%M%S'))
            try:
                f, eng = self.synth(text, base)
            except Exception as e:
                self.get_logger().error(f'TTS failed: {e}')
                continue
            self.get_logger().info(f'🗣️  "{text}" ({eng}, {time.time() - t:.1f}s) -> {f}')
            if not self.speaker_ok:
                self.speaker_ok = self.check_speaker()        # speaker may have been plugged in meanwhile
            subprocess.run(['pw-play', f], env=ENV, timeout=60, capture_output=True)


def main():
    rclpy.init()
    node = TTS()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, rclpy.executors.ExternalShutdownException):
        pass
    finally:
        rclpy.try_shutdown()


if __name__ == '__main__':
    main()
