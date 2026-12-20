#!/home/aup/robotic_final/venv_det/bin/python
"""LLM intent parser as a ROS node (Qwen3.5-4B by default, chosen by llm/bench_intent.py: 95% on 60 zh/en queries).

Sub: /intent/request  std_msgs/String  JSON {"id": int, "text": "我好累想休息"}
Pub: /intent/result   std_msgs/String  JSON {"id", "intent", "affordance", "candidates": [...], "reply_arrive",
                                              "latency_s", "model"}
Loads and warms up once at start (first GPU call compiles kernels ~1 min), then ~2 s per request.
"""
import json
import os
import sys
import time

import rclpy
from rclpy.node import Node
from std_msgs.msg import String

sys.path.insert(0, os.path.expanduser('~/robotic_final/llm'))
os.environ.setdefault('MIOPEN_FIND_MODE', '2')
os.environ.setdefault('HF_HUB_OFFLINE', '1')         # models are cached locally; never wait on the network
os.environ.setdefault('TRANSFORMERS_OFFLINE', '1')


class IntentLLM(Node):
    def __init__(self):
        super().__init__('intent_llm')
        self.model_id = self.declare_parameter('model', 'Qwen/Qwen3.5-4B').value
        from intent_parser import LLMIntentParser
        t = time.time()
        self.parser = LLMIntentParser(self.model_id)
        self.get_logger().info(f'{self.model_id} loaded in {self.parser.load_s:.0f}s, warming up (GPU kernel compile)...')
        self.parser.parse('我想休息')
        self.get_logger().info(f'intent LLM ready ({time.time() - t:.0f}s total)')
        self.pub = self.create_publisher(String, 'intent/result', 10)
        self.create_subscription(String, 'intent/request', self.on_req, 10)
        self.ready_pub = self.create_publisher(String, 'intent/ready', 1)
        self.create_timer(2.0, lambda: self.ready_pub.publish(String(data=self.model_id)))

    def on_req(self, msg):
        try:
            req = json.loads(msg.data)
        except json.JSONDecodeError:
            req = {'id': -1, 'text': msg.data}
        d, raw, dt = self.parser.parse(req.get('text', ''))
        if d is None:
            d = {'intent': 'none', 'affordance': '', 'candidates': [], 'reply_arrive': '', 'error': 'invalid output'}
        d.update({'id': req.get('id', -1), 'latency_s': round(dt, 2), 'model': self.model_id})
        self.get_logger().info(f"'{req.get('text', '')}' -> {d['candidates']} ({dt:.1f}s)")
        self.pub.publish(String(data=json.dumps(d, ensure_ascii=False)))


def main():
    rclpy.init()
    node = IntentLLM()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, rclpy.executors.ExternalShutdownException):
        pass
    finally:
        rclpy.try_shutdown()
        os._exit(0)          # skip slow torch/ROCm teardown so Ctrl+C returns immediately


if __name__ == '__main__':
    main()
