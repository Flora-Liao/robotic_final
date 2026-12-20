#!/usr/bin/env python3
"""Exploration supervisor: run explore_lite, decide when exploration is finished, drive home, save the map.

Finished when ANY of:
  * explore_lite reports EXPLORATION_COMPLETE (no frontiers left / all tried)
  * known map area grew less than `stagnation_min_gain_m2` during the last `stagnation_window_s`
  * exploring longer than `max_explore_s`
  * user command "home"

Then: pause explore_lite -> NavigateToPose(start pose) with retries (clearing costmaps between tries)
      -> save map (pgm/yaml via map_saver_cli + slam_toolbox pose graph) -> DONE.

Commands (std_msgs/String on /explore_supervisor/cmd):
  home   stop exploring now and return to start
  pause  pause exploration (robot stops after current goal is cancelled)
  resume resume exploration
  save   save the map now
State is published on /explore_supervisor/state (latched).

Keyboard (when run in a terminal, e.g. `ros2 run g13_bringup explore_supervisor.py --ros-args -p spawn_explore:=true`
or ~/robotic_final/explore.sh):  q = stop exploring + go home + save,  p = pause/resume,  s = save map now.
With spawn_explore:=true the supervisor also starts/stops explore_lite itself (one terminal for everything).
"""
import math
import os
import select
import subprocess
import sys
import termios
import tty
import threading
import time

import rclpy
from action_msgs.msg import GoalStatus
from explore_lite_msgs.msg import ExploreStatus
from geometry_msgs.msg import PoseStamped
from nav2_msgs.action import NavigateToPose, Spin
from nav2_msgs.srv import ClearEntireCostmap
from nav_msgs.msg import OccupancyGrid
from rclpy.action import ActionClient
from rclpy.callback_groups import ReentrantCallbackGroup
from rclpy.executors import MultiThreadedExecutor
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy
from slam_toolbox.srv import SerializePoseGraph
from std_msgs.msg import Bool, String
import tf2_ros

LATCHED = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL,
                     reliability=ReliabilityPolicy.RELIABLE)


class ExploreSupervisor(Node):
    def __init__(self):
        super().__init__('explore_supervisor')
        p = self.declare_parameter
        self.start_delay = p('start_delay_s', 5.0).value
        self.win = p('stagnation_window_s', 90.0).value
        self.min_gain = p('stagnation_min_gain_m2', 0.5).value
        self.max_explore = p('max_explore_s', 300.0).value
        self.home_retries = int(p('home_retries', 3).value)
        self.auto_save = p('auto_save', True).value
        self.map_dir = os.path.expanduser(p('map_dir', '~/robotic_final/maps').value)
        self.map_prefix = p('map_prefix', 'auto').value
        self.grace = p('startup_grace_s', 30.0).value      # ignore 'no frontiers' this long after start
        self.min_area = p('min_start_area_m2', 1.0).value   # wait for this much known map before starting
        self.need_retry = False
        self.last_retry = 0.0

        cb = ReentrantCallbackGroup()
        self.tf_buf = tf2_ros.Buffer()
        self.tf_listener = tf2_ros.TransformListener(self.tf_buf, self)
        self.resume_pub = self.create_publisher(Bool, 'explore/resume', 10)
        self.state_pub = self.create_publisher(String, 'explore_supervisor/state', LATCHED)
        self.create_subscription(ExploreStatus, 'explore/status', self.on_explore_status, LATCHED,
                                 callback_group=cb)
        self.create_subscription(OccupancyGrid, 'map', self.on_map, LATCHED, callback_group=cb)
        self.create_subscription(String, 'explore_supervisor/cmd', self.on_cmd, 10, callback_group=cb)
        self.nav = ActionClient(self, NavigateToPose, 'navigate_to_pose', callback_group=cb)
        self.spin_ac = ActionClient(self, Spin, 'spin', callback_group=cb)
        self.spin_state = 'done'      # (spin disabled) todo -> running -> done : 360 deg spin first so the map covers the robot
        self.clear_g = self.create_client(ClearEntireCostmap,
                                          'global_costmap/clear_entirely_global_costmap', callback_group=cb)
        self.clear_l = self.create_client(ClearEntireCostmap,
                                          'local_costmap/clear_entirely_local_costmap', callback_group=cb)
        self.serialize = self.create_client(SerializePoseGraph, 'slam_toolbox/serialize_map', callback_group=cb)

        self.state = 'WAIT_READY'
        self.home = None              # (x, y, yaw) in map
        self.area_hist = []           # (t, known_area_m2)
        self.t_explore = None
        self.finish_reason = None
        self.lock = threading.Lock()
        self.t0 = time.time()
        self.create_timer(1.0, self.tick, callback_group=cb)
        self.set_state('WAIT_READY', 'waiting for TF map->base_link, Nav2 and /map')

    # ---------------------------------------------------------------- helpers
    def set_state(self, s, why=''):
        self.state = s
        msg = f'{s}' + (f': {why}' if why else '')
        self.state_pub.publish(String(data=msg))
        self.get_logger().info(f'[state] {msg}')

    def robot_pose(self):
        try:
            t = self.tf_buf.lookup_transform('map', 'base_link', rclpy.time.Time())
        except Exception:
            return None
        q = t.transform.rotation
        yaw = math.atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y * q.y + q.z * q.z))
        return t.transform.translation.x, t.transform.translation.y, yaw

    def explore(self, on):
        self.resume_pub.publish(Bool(data=on))

    # ---------------------------------------------------------------- callbacks
    def on_map(self, m):
        known = sum(1 for v in m.data if v >= 0)
        area = known * m.info.resolution ** 2
        with self.lock:
            self.area_hist.append((time.time(), area))
            self.area_hist = [(t, a) for t, a in self.area_hist if t > time.time() - 3 * self.win]

    def on_explore_status(self, msg):
        self.get_logger().info(f'explore_lite status: {msg.status}')
        if msg.status == ExploreStatus.EXPLORATION_COMPLETE and self.state == 'EXPLORING':
            pose = self.robot_pose()
            moved = math.hypot(pose[0] - self.home[0], pose[1] - self.home[1]) if (pose and self.home) else 0.0
            self.max_moved = max(getattr(self, 'max_moved', 0.0), moved)
            if (self.t_explore and time.time() - self.t_explore < self.grace) or self.max_moved < 0.5:
                self.get_logger().warn('explore_lite stopped early (map still tiny / robot outside it) - will retry')
                self.need_retry = True
            else:
                self.finish('explore_lite: no frontiers left')

    def on_cmd(self, msg):
        c = msg.data.strip().lower()
        self.get_logger().info(f'command: {c}')
        if c == 'home':
            if self.state in ('EXPLORING', 'PAUSED', 'WAIT_READY', 'DONE', 'FAILED'):
                self.finish('user command')
        elif c == 'pause' and self.state == 'EXPLORING':
            self.explore(False)
            self.set_state('PAUSED', 'user command')
        elif c == 'resume' and self.state == 'PAUSED':
            self.explore(True)
            self.set_state('EXPLORING', 'resumed by user')
        elif c == 'save':
            threading.Thread(target=self.save_map, args=('manual',), daemon=True).start()
        else:
            self.get_logger().warn(f'ignored command "{c}" in state {self.state}')

    # ---------------------------------------------------------------- main loop
    def tick(self):
        if self.state == 'WAIT_READY':
            pose = self.robot_pose()
            if pose is not None and self.home is None:   # record start pose as early as possible
                self.home = pose
                self.get_logger().info(
                    f'home = x {pose[0]:+.2f} y {pose[1]:+.2f} yaw {math.degrees(pose[2]):+.0f} deg')
            if pose is None or not self.area_hist or not self.nav.server_is_ready():
                return
            if self.area_hist[-1][1] < self.min_area:
                return
            if self.spin_state == 'todo' and self.spin_ac.server_is_ready():
                self.spin_state = 'running'
                self.set_state('WAIT_READY', 'initial 360 deg spin to map the surroundings')
                g = Spin.Goal()
                g.target_yaw = 2 * math.pi
                g.time_allowance.sec = 60
                def on_goal(fut):
                    gh = fut.result()
                    if not gh.accepted:
                        self.spin_state = 'done'
                        return
                    gh.get_result_async().add_done_callback(lambda f: setattr(self, 'spin_state', 'done'))
                self.spin_ac.send_goal_async(g).add_done_callback(on_goal)
                return
            if self.spin_state == 'running':
                return
            if time.time() - self.t0 < self.start_delay:
                return
            self.explore(True)
            self.t_explore = time.time()
            self.set_state('EXPLORING', 'explore_lite resumed')
        elif self.state == 'EXPLORING':
            now = time.time()
            if self.need_retry and now - self.last_retry > 4.0:
                self.need_retry = False
                self.last_retry = now
                self.get_logger().info('re-starting explore_lite')
                self.explore(True)
            if now - self.t_explore > self.max_explore:
                self.finish(f'time limit {self.max_explore:.0f}s')
                return
            with self.lock:
                hist = list(self.area_hist)
            if now - self.t_explore > self.win and hist:
                old = [a for t, a in hist if t <= now - self.win]
                if old:
                    gain = hist[-1][1] - old[-1]
                    if gain < self.min_gain:
                        self.finish(f'map stopped growing (+{gain:.2f} m2 in {self.win:.0f}s)')
                        return
            if int(now - self.t_explore) % 30 == 0 and hist:
                self.get_logger().info(f'exploring {now - self.t_explore:.0f}s, known area {hist[-1][1]:.1f} m2')

    # ---------------------------------------------------------------- finish / go home
    def finish(self, reason):
        if self.state in ('RETURNING', 'SAVING'):
            return
        self.finish_reason = reason
        self.set_state('RETURNING', reason)
        threading.Thread(target=self.go_home, daemon=True).start()

    def clear_costmaps(self):
        for cli in (self.clear_g, self.clear_l):
            if cli.wait_for_service(timeout_sec=1.0):
                cli.call_async(ClearEntireCostmap.Request())

    def go_home(self):
        self.explore(False)          # explore_lite cancels its goals on pause
        time.sleep(2.0)
        if self.home is None:
            pose = self.robot_pose()
            self.home = pose if pose else (0.0, 0.0, 0.0)
        hx, hy, hyaw = self.home
        pose = self.robot_pose()
        if pose and math.hypot(pose[0] - hx, pose[1] - hy) < 0.3:
            self.set_state('HOME', f'already at start; reason: {self.finish_reason}')
            if self.auto_save:
                self.save_map(self.map_prefix)
            self.set_state('DONE', f'exploration finished ({self.finish_reason}); map saved')
            return
        for attempt in range(1, self.home_retries + 1):
            if not self.nav.wait_for_server(timeout_sec=5.0):
                self.get_logger().error('navigate_to_pose server not available')
                continue
            goal = NavigateToPose.Goal()
            ps = PoseStamped()
            ps.header.frame_id = 'map'
            ps.header.stamp = self.get_clock().now().to_msg()
            ps.pose.position.x, ps.pose.position.y = hx, hy
            ps.pose.orientation.z, ps.pose.orientation.w = math.sin(hyaw / 2), math.cos(hyaw / 2)
            goal.pose = ps
            self.get_logger().info(f'going home (attempt {attempt}/{self.home_retries}) -> ({hx:+.2f}, {hy:+.2f})')
            done = threading.Event()
            result = {}

            def on_goal(fut):
                gh = fut.result()
                if not gh.accepted:
                    result['status'] = GoalStatus.STATUS_ABORTED
                    done.set()
                    return
                gh.get_result_async().add_done_callback(
                    lambda f: (result.__setitem__('status', f.result().status), done.set()))

            self.nav.send_goal_async(goal).add_done_callback(on_goal)
            done.wait(timeout=600.0)
            if result.get('status') == GoalStatus.STATUS_SUCCEEDED:
                pose = self.robot_pose()
                d = math.hypot(pose[0] - hx, pose[1] - hy) if pose else float('nan')
                self.set_state('HOME', f'reached start ({d:.2f} m off); reason: {self.finish_reason}')
                break
            self.get_logger().warn(f'go home attempt {attempt} failed (status {result.get("status")}); '
                                   'clearing costmaps and retrying')
            self.clear_costmaps()
            time.sleep(2.0)
        else:
            self.set_state('FAILED', 'could not reach start; drive back manually (map still saved)')
        if self.auto_save:
            self.save_map(self.map_prefix)
        if self.state != 'FAILED':
            self.set_state('DONE', f'exploration finished ({self.finish_reason}); map saved')

    # ---------------------------------------------------------------- save
    def save_map(self, prefix):
        prev = self.state
        self.set_state('SAVING', prefix)
        os.makedirs(self.map_dir, exist_ok=True)
        base = os.path.join(self.map_dir, f'{prefix}_{time.strftime("%Y%m%d_%H%M%S")}')
        try:
            r = subprocess.run(['ros2', 'run', 'nav2_map_server', 'map_saver_cli', '-f', base,
                                '--ros-args', '-p', 'save_map_timeout:=10.0'],
                               capture_output=True, text=True, timeout=60)
            ok = os.path.exists(base + '.yaml')
            self.get_logger().info(f'map_saver_cli -> {base}.yaml/.pgm ({"ok" if ok else "FAILED"})')
            if not ok:
                self.get_logger().warn(r.stdout[-500:] + r.stderr[-500:])
        except Exception as e:
            self.get_logger().error(f'map_saver_cli failed: {e}')
        if self.serialize.wait_for_service(timeout_sec=2.0):
            req = SerializePoseGraph.Request()
            req.filename = base
            fut = self.serialize.call_async(req)
            t = time.time()
            while not fut.done() and time.time() - t < 15:
                time.sleep(0.1)
            self.get_logger().info(f'slam_toolbox pose graph -> {base}.posegraph/.data '
                                   f'({"ok" if fut.done() else "timeout"})')
        self.set_state(prev if prev != 'SAVING' else 'DONE', f'saved {base}')


def keyboard_loop(node, stop_evt):
    """Single-key commands from the terminal: q = home, p = pause/resume, s = save."""
    fd = sys.stdin.fileno()
    old = termios.tcgetattr(fd)
    tty.setcbreak(fd)
    print('\n=== keys:  q = stop exploring & return home   p = pause/resume   s = save map  (Ctrl+C = quit) ===\n',
          flush=True)
    try:
        while not stop_evt.is_set():
            r, _, _ = select.select([sys.stdin], [], [], 0.2)
            if not r:
                continue
            c = sys.stdin.read(1).lower()
            if c == 'q':
                node.get_logger().info('key q -> return home')
                node.on_cmd(String(data='home'))
            elif c == 'p':
                node.on_cmd(String(data='resume' if node.state == 'PAUSED' else 'pause'))
            elif c == 's':
                node.on_cmd(String(data='save'))
    finally:
        termios.tcsetattr(fd, termios.TCSADRAIN, old)


def main():
    rclpy.init()
    node = ExploreSupervisor()
    spawn = node.declare_parameter('spawn_explore', False).value
    child = None
    if spawn:
        from ament_index_python.packages import get_package_share_directory
        cfg = os.path.join(get_package_share_directory('g13_bringup'), 'config', 'explore.yaml')
        child = subprocess.Popen(['ros2', 'run', 'explore_lite', 'explore', '--ros-args',
                                  '-r', '__node:=explore_node', '--params-file', cfg,
                                  '--log-level', 'warn'],
                                 stdin=subprocess.DEVNULL)
        node.get_logger().info(f'started explore_lite (pid {child.pid})')
    ex = MultiThreadedExecutor(num_threads=4)
    ex.add_node(node)
    stop_evt = threading.Event()
    if sys.stdin.isatty():
        threading.Thread(target=keyboard_loop, args=(node, stop_evt), daemon=True).start()
    try:
        ex.spin()
    except KeyboardInterrupt:
        pass
    finally:
        stop_evt.set()
        try:
            node.explore(False)   # leave explore_lite paused if we are stopped
        except Exception:
            pass
        if child and child.poll() is None:
            child.send_signal(2)
            try:
                child.wait(timeout=5)
            except Exception:
                child.kill()
        rclpy.try_shutdown()


if __name__ == '__main__':
    main()
