#!/usr/bin/env python3
""""go to <object>" with semantic memory + active search.

  ros2 run g13_bringup go_to.py            # interactive:  > go to chair   > 沙發   > list   > quit
  ros2 run g13_bringup go_to.py chair      # one shot

1. If the semantic map has a CONFIRMED object of that class: first go to a check point `check_dist` (1.6 m) in front
   of it and look for `verify_s` s (a sighting on the way counts). Seen -> drive in (bumper ~0.3 m away). Success only if
   the front of the robot ends within `max_arrive_dist` (0.5 m) of the object, otherwise try the next one.
   Not seen -> forget it and try the next one / search.
2. (other confirmed instances are tried nearest-first)
3. SEARCH: sample viewpoints every `vp_spacing` m on the free part of the SLAM map (>= `vp_clearance` m from
   obstacles/unknown), visit them nearest-first, spin 360 deg at each while the detector runs. As soon as the class is
   confirmed (by semantic_map) the search stops and step 1 runs. Everything else seen on the way is remembered too.
Ctrl+C while driving/searching cancels (robot stops). Needs: auto_map (camera:=true) + semantic.launch.py running.
"""
import json
import math
import re
import sys
import threading
import time

import numpy as np
import rclpy
from action_msgs.msg import GoalStatus
from geometry_msgs.msg import PoseStamped
from nav2_msgs.action import BackUp, NavigateToPose, Spin
from nav_msgs.msg import OccupancyGrid
from rclpy.action import ActionClient
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy
from scipy.ndimage import distance_transform_edt
from std_msgs.msg import String
import tf2_ros

LATCHED = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL, reliability=ReliabilityPolicy.RELIABLE)
# "去 17 號" / "#17" / "go to 17" / "id 17" / "17號"
ID_RE = re.compile(r'#\s*(\d+)|(\d+)\s*號|\bid\s*(\d+)|^\s*(?:go\s+to\s+|去\s*)(\d+)\s*$', re.I)
# "換一個 / 換一張 / 其他的 / 別的 / 另一個 / 下一個 / 不是這個 / another / other one / next one / not this"
ANOTHER_RE = re.compile(r'換一|換個|換張|換別|其他|別的|另一|另外一|下一個|下一張|不是這|不要這|再一個|'
                        r'\banother\b|\bother\b|\bnext one\b|\bnot this\b|\bdifferent\b', re.I)
ALIASES = {  # spoken word -> canonical class (see config/semantic_vocab.yaml)
    'chair': 'chair', 'chairs': 'chair', 'seat': 'chair', '椅子': 'chair', '椅': 'chair',
    'sofa': 'sofa', 'couch': 'sofa', '沙發': 'sofa', '沙发': 'sofa',
    'bed': 'bed', '床': 'bed',
    'table': 'table', 'desk': 'table', '桌子': 'table', '桌': 'table',
    'bench': 'bench', '長椅': 'bench',
    'water dispenser': 'water_dispenser', 'water cooler': 'water_dispenser', 'water': 'water_dispenser',
    'dispenser': 'water_dispenser', '飲水機': 'water_dispenser', '饮水机': 'water_dispenser',
    'kettle': 'kettle', '水壺': 'kettle', 'bottle': 'bottle', '水瓶': 'bottle', 'cup': 'cup', '杯子': 'cup',
    'fridge': 'refrigerator', 'refrigerator': 'refrigerator', '冰箱': 'refrigerator',
    'cabinet': 'cabinet', 'locker': 'cabinet', 'cupboard': 'cabinet', '櫃子': 'cabinet', '櫃': 'cabinet',
}


class Cancelled(Exception):
    pass


class GoTo(Node):
    def __init__(self):
        super().__init__('go_to')
        p = self.declare_parameter
        self.front = p('front_offset', 0.306).value        # base_link -> front bumper (footprint 0.612 long)
        self.max_arrive = p('max_arrive_dist', 0.5).value   # success only if bumper is this close to the object
        self.standoff = p('standoff', self.front + 0.30).value   # parking: bumper ~0.30 m from the object
        self.skip_ids = set()                               # objects found unreachable during this command
        self.visited = []          # ids already shown to the user for the current request ("換一個" skips them)
        self.last_cands, self.last_reply = [], ''
        self.arrived_id = None
        self.face_tol = math.radians(p('face_tolerance_deg', 4.0).value)
        self.verify_s = p('verify_s', 6.0).value
        self.check_dist = p('check_dist', 1.6).value   # verify from here: up close the camera sees only part of it
        self.vp_spacing = p('vp_spacing', 1.5).value
        self.vp_clearance = p('vp_clearance', 0.5).value
        self.objs = []
        self.costmap = None
        self.slam_map = None
        self.announced = None          # ids already reported as confirmed
        self.recent = []               # (t, cls, x, y) raw detections, for arrival verification
        self.create_subscription(String, 'semantic/observations', self.on_obs, 10)
        self.create_subscription(String, 'semantic_map/objects', self.on_objects, LATCHED)
        self.aliases = {}
        self.create_subscription(String, 'semantic_map/aliases',
                                 lambda m: setattr(self, 'aliases', {int(k): v for k, v in json.loads(m.data).items()}),
                                 LATCHED)
        self.create_subscription(OccupancyGrid, 'global_costmap/costmap', lambda m: setattr(self, 'costmap', m), LATCHED)
        self.create_subscription(OccupancyGrid, 'map', lambda m: setattr(self, 'slam_map', m), LATCHED)
        self.sm_cmd = self.create_publisher(String, 'semantic_map/cmd', 10)
        self.intent_pub = self.create_publisher(String, 'intent/request', 10)
        self.tts_pub = self.create_publisher(String, 'tts/say', 10)
        self.status_pub = self.create_publisher(String, 'go_to/status', 50)
        self.record = p('record', True).value          # record the detection view to ~/robotic_final/videos
        self.create_subscription(String, 'intent/result', self.on_intent, 10)
        self.create_subscription(String, 'intent/ready', lambda m: setattr(self, 'intent_seen', time.time()), 10)
        self.intent_seen = 0.0
        self.intent_id = 0
        self.intent_evt = threading.Event()
        self.intent_result = None
        self.tf_buf = tf2_ros.Buffer()
        self.tf_l = tf2_ros.TransformListener(self.tf_buf, self)
        self.nav = ActionClient(self, NavigateToPose, 'navigate_to_pose')
        self.spin_ac = ActionClient(self, Spin, 'spin')
        self.backup_ac = ActionClient(self, BackUp, 'backup')
        self.active = None            # current goal handle
        self.cancel_evt = threading.Event()

    def on_obs(self, m):
        now = time.time()
        self.recent = [r for r in self.recent if now - r[0] < 20.0]
        self.recent += [(now, o['cls'], o['x'], o['y']) for o in json.loads(m.data)]

    def seen_near(self, classes, x, y, since, radius=1.0):
        return any(t > since and c in classes and math.hypot(ox - x, oy - y) < radius
                   for t, c, ox, oy in list(self.recent))

    def on_objects(self, m):
        self.objs = json.loads(m.data)
        conf = {o['id']: o for o in self.objs if o.get('confirmed')}
        if self.announced is None:            # first message: whatever is already known
            self.announced = set(conf)
            return
        for oid, o in conf.items():
            if oid not in self.announced:
                self.announced.add(oid)
                print(f"\r  📌 marked: {'/'.join(o.get('classes', [o['cls']]))} #{oid} at ({o['x']:+.2f},{o['y']:+.2f})"
                      + ' ' * 20, flush=True)

    # ------------------------------------------------------------ helpers
    def say(self, s):
        print(f'  {s}', flush=True)
        self.status_pub.publish(String(data=s))       # shown in the recorded demo video

    def robot_pose(self):
        t = self.tf_buf.lookup_transform('map', 'base_link', rclpy.time.Time())
        q = t.transform.rotation
        return (t.transform.translation.x, t.transform.translation.y,
                math.atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y * q.y + q.z * q.z)))

    def face(self, names, o, rounds=3):
        """Turn in place (Nav2 Spin, through the collision monitor) until the robot points at the object.
        Aims at the newest live detection of it (camera bearing - robust to wheel slip / heading drift),
        falling back to the remembered position. Re-measures after every turn."""
        err, src = 0.0, 'memory'
        for _ in range(rounds + 1):
            time.sleep(0.8)                       # let detections / localization catch up after moving
            rx, ry, yaw = self.robot_pose()
            tx, ty, src = o['x'], o['y'], 'memory'
            live = [(t, x, y) for t, c, x, y in list(self.recent)
                    if c in names and time.time() - t < 1.5 and math.hypot(x - o['x'], y - o['y']) < 1.2]
            if live:
                _, tx, ty = max(live)
                src = 'camera'
            err = math.remainder(math.atan2(ty - ry, tx - rx) - yaw, 2 * math.pi)
            if abs(err) < self.face_tol or self.cancel_evt.is_set():
                break
            g = Spin.Goal()
            g.target_yaw = err
            g.time_allowance.sec = 10
            self._run_action(self.spin_ac, g)
        self.say(f"🎯 facing {'/'.join(names)}: {math.degrees(err):+.0f}° off (aimed with {src})")

    def robot_xy(self):
        t = self.tf_buf.lookup_transform('map', 'base_link', rclpy.time.Time())
        return t.transform.translation.x, t.transform.translation.y

    def confirmed(self, cls):
        # an object counts as `cls` if that class holds a real share of its votes (sofa/bed, chair/bench ...)
        return [o for o in self.objs if o.get('confirmed') and cls in o.get('classes', [o['cls']])]

    def cost(self, x, y):
        m = self.costmap
        if m is None:
            return 0
        i = int((x - m.info.origin.position.x) / m.info.resolution)
        j = int((y - m.info.origin.position.y) / m.info.resolution)
        if not (0 <= i < m.info.width and 0 <= j < m.info.height):
            return 255
        v = m.data[j * m.info.width + i]
        return 255 if v < 0 else v

    def approach_pose(self, o, rx, ry, standoff=None):
        ox, oy = o['x'], o['y']
        standoff = standoff or self.standoff
        base = math.atan2(ry - oy, rx - ox)          # object -> robot direction
        best = None
        if standoff == self.standoff:      # parking: stay within max_arrive_dist of the object
            radii = [r for r in (standoff, standoff + 0.08, standoff + 0.16, standoff - 0.05)
                     if r - self.front <= self.max_arrive - 0.02]
        else:
            radii = (standoff, standoff + 0.15, standoff - 0.1, standoff + 0.3)
        for r in radii:
            for k in range(24):    # base, +15, -15, +30, -30, ... degrees
                a = base + ((k + 1) // 2) * (math.pi / 12) * (1 if k % 2 else -1)
                gx, gy = ox + r * math.cos(a), oy + r * math.sin(a)
                c = self.cost(gx, gy)
                if c >= 40:            # clear of the inflation zone, so the controller can actually finish there
                    continue
                score = c + 20 * abs(math.remainder(a - base, 2 * math.pi)) + 5 * abs(r - standoff)
                if best is None or score < best[0]:
                    best = (score, gx, gy)
            if best:
                break
        if best is None:
            return None
        _, gx, gy = best
        return gx, gy, math.atan2(oy - gy, ox - gx)

    def parse(self, text):
        t = text.strip().lower()
        for pre in ('go to the ', 'go to a ', 'go to ', 'goto ', 'find a ', 'find the ', 'find ',
                    'take me to the ', 'take me to ', '帶我去', '去找', '去', '到', '找'):
            if t.startswith(pre):
                t = t[len(pre):]
        t = t.strip(' .!?。！')
        if t in ALIASES:
            return ALIASES[t]
        for k, v in ALIASES.items():
            if k in t:
                return v
        return t.replace(' ', '_')

    # ------------------------------------------------------------ low-level motion (cancellable)
    def _run_action(self, client, goal, feedback=None, stop_when=None):
        """Send an action goal; return status. stop_when() -> True cancels early (returns 'stopped')."""
        if not client.wait_for_server(timeout_sec=5.0):
            self.say('action server not available')
            return GoalStatus.STATUS_ABORTED
        done, res = threading.Event(), {}

        def on_goal(fut):
            self.active = fut.result()
            if not self.active.accepted:
                res['s'] = GoalStatus.STATUS_ABORTED
                done.set()
                return
            self.active.get_result_async().add_done_callback(
                lambda f: (res.__setitem__('s', f.result().status), done.set()))

        client.send_goal_async(goal, feedback_callback=feedback).add_done_callback(on_goal)
        while not done.wait(0.2):
            if self.cancel_evt.is_set() or (stop_when and stop_when()):
                if self.active:
                    self.active.cancel_goal_async()
                done.wait(3.0)
                self.active = None
                if self.cancel_evt.is_set():
                    raise Cancelled()
                return 'stopped'
        self.active = None
        return res.get('s')

    def navigate(self, x, y, yaw, stop_when=None, show=True):
        g = NavigateToPose.Goal()
        ps = PoseStamped()
        ps.header.frame_id = 'map'
        ps.header.stamp = self.get_clock().now().to_msg()
        ps.pose.position.x, ps.pose.position.y = x, y
        ps.pose.orientation.z, ps.pose.orientation.w = math.sin(yaw / 2), math.cos(yaw / 2)
        g.pose = ps
        fb = (lambda f: print(f'\r  distance remaining {f.feedback.distance_remaining:4.1f} m   ', end='', flush=True)) \
            if show else None
        s = self._run_action(self.nav, g, fb, stop_when)
        if show:
            print()
        return s

    def spin(self, stop_when=None):
        g = Spin.Goal()
        g.target_yaw = 2 * math.pi
        g.time_allowance.sec = 60
        return self._run_action(self.spin_ac, g, None, stop_when)

    def backup(self, dist=0.3, speed=0.10):
        g = BackUp.Goal()
        g.target.x = -abs(dist)
        g.speed = speed
        g.time_allowance.sec = 15
        return self._run_action(self.backup_ac, g)

    def look_around(self, stop_when):
        """360 deg scan; if the spin is refused (parked too close to something), back up a bit and retry once."""
        s = self.spin(stop_when=stop_when)
        if s in ('stopped', GoalStatus.STATUS_SUCCEEDED) or stop_when():
            return s
        self.say('cannot turn here (too close to something) - backing up 0.3 m slowly and retrying')
        self.backup()
        return self.spin(stop_when=stop_when)

    # ------------------------------------------------------------ high level
    def go_known(self, cls, only_id=None):
        """Nearest untried confirmed instance (re-evaluated from the latest memory after every attempt), then verify.
        only_id: go to exactly that object ("去 17 號")."""
        tried = set(self.skip_ids)
        while True:
            rx, ry = self.robot_xy()
            pool = [o for o in self.objs if o['id'] == only_id] if only_id is not None else self.confirmed(cls)
            cands = [o for o in pool if o['id'] not in tried]
            if not cands:
                return False
            o = dict(min(cands, key=lambda o: math.hypot(o['x'] - rx, o['y'] - ry)))   # own copy: fixed target
            tried.add(o['id'])
            self.say(f"🎯 target fixed: {cls} #{o['id']} at ({o['x']:+.2f},{o['y']:+.2f})")
            self.sm_cmd.publish(String(data=f"lock {o['id']}"))   # target survives merges while we drive there
            try:
                if self.visit(cls, o, rx, ry):
                    return True
            finally:
                self.sm_cmd.publish(String(data='unlock'))

    def current(self, o):
        """Latest version of object o from memory (following merges old id -> new id); None if it was removed."""
        oid = self.aliases.get(o['id'], o['id'])
        return next((x for x in self.objs if x['id'] == oid), None)

    def visit(self, cls, o, rx, ry):
        """Check object o from a distance, then park in front of it. True = arrived."""
        names = o.get('classes', [cls])                 # a table/cabinet object verifies with either name
        pose = self.approach_pose(o, rx, ry)
        if pose is None:
            self.say(f"{cls} #{o['id']}: no free parking spot within {self.max_arrive:.1f} m of it, trying another")
            self.skip_ids.add(o['id'])
            return False
        t0 = time.time()
        # 1) verify from a distance (whole object in view), unless it is already seen on the way there
        if abs(math.hypot(rx - o['x'], ry - o['y']) - self.check_dist) > 0.3:   # also backs off if too close
            cp = self.approach_pose(o, rx, ry, standoff=self.check_dist)
            if cp:
                self.say(f"{cls} #{o['id']} at ({o['x']:+.2f},{o['y']:+.2f}): first checking it from "
                         f"{self.check_dist:.1f} m at ({cp[0]:+.2f},{cp[1]:+.2f})")
                self.navigate(*cp, stop_when=lambda: self.seen_near(names, o['x'], o['y'], t0 + 1.0))
        if not self.verify(names, o, t0):
            self.say(f"❌ no {'/'.join(names)} seen within 1 m of #{o['id']} - forgetting it")
            self.sm_cmd.publish(String(data=f"forget {o['id']}"))
            time.sleep(1.0)
            return False
        # 2) confirmed -> drive in to the parking spot. The target stays exactly where it was chosen
        #    (locked + frozen in the semantic map; we keep our own copy of its position too).
        rx, ry = self.robot_xy()
        pose = self.approach_pose(o, rx, ry) or pose
        gx, gy, gyaw = pose
        self.say(f"✅ {cls} #{o['id']} confirmed - parking at ({gx:+.2f},{gy:+.2f}), "
                 f"{math.hypot(gx - rx, gy - ry):.1f} m")
        s = self.navigate(gx, gy, gyaw)
        px, py = self.robot_xy()
        gap = math.hypot(px - o['x'], py - o['y']) - self.front     # front bumper -> object
        if gap <= self.max_arrive:
            self.face(names, o)
            self.say(f'🏁 arrived at {cls} #{o["id"]}: front of the robot {max(gap, 0):.2f} m from it. Done.')
            self.arrived_id = o['id']
            return True
        self.say(f"front of the robot is {gap:.2f} m from {cls} #{o['id']} (> {self.max_arrive:.1f} m, "
                 f"nav status {s}) - trying another one")
        self.skip_ids.add(o['id'])
        return False

    def verify(self, names, o, since):
        """Seen (raw detection of cls within 1 m of o) since `since`, or within verify_s seconds from now."""
        if self.seen_near(names, o['x'], o['y'], since + 1.0):
            return True
        self.say(f"looking at the {'/'.join(names)} to make sure it is really there ...")
        t = time.time()
        while time.time() - t < self.verify_s:
            if self.seen_near(names, o['x'], o['y'], since + 1.0):
                return True
            time.sleep(0.3)
        return False

    def viewpoints(self):
        m = self.slam_map
        if m is None:
            return []
        I = m.info
        g = np.array(m.data, dtype=np.int16).reshape(I.height, I.width)
        free = g == 0
        clear_m = distance_transform_edt(free) * I.resolution      # distance to nearest non-free cell
        step = max(1, int(self.vp_spacing / I.resolution))
        pts = []
        for j in range(step // 2, I.height, step):
            for i in range(step // 2, I.width, step):
                # best cell in this block = most clearance
                blk = clear_m[j - step // 2:j + step // 2, i - step // 2:i + step // 2]
                if blk.size == 0 or blk.max() < self.vp_clearance:
                    continue
                bj, bi = np.unravel_index(np.argmax(blk), blk.shape)
                x = I.origin.position.x + (i - step // 2 + bi + 0.5) * I.resolution
                y = I.origin.position.y + (j - step // 2 + bj + 0.5) * I.resolution
                if self.cost(x, y) < 70:
                    pts.append((x, y))
        return pts

    def search(self, classes, max_minutes=8.0):
        if isinstance(classes, str):
            classes = [classes]
        cls = '/'.join(classes)
        vps = self.viewpoints()
        if not vps:
            self.say('no viewpoints (is /map available?)')
            return False
        found = lambda: any(o['id'] not in self.skip_ids for c in classes for o in self.confirmed(c))   # noqa: E731
        t0 = time.time()
        self.say(f'searching for {cls}: {len(vps)} viewpoints over the walkable area')
        # first look around where we are
        self.say('looking around here first ...')
        if self.look_around(found) == 'stopped' or found():
            self.say(f'👀 {cls} spotted!')
            return True
        rx, ry = self.robot_xy()
        todo = list(vps)
        n = 0
        while todo and time.time() - t0 < max_minutes * 60:
            todo.sort(key=lambda p: math.hypot(p[0] - rx, p[1] - ry))
            x, y = todo.pop(0)
            if math.hypot(x - rx, y - ry) < 0.6:
                continue
            n += 1
            self.say(f'viewpoint {n}/{len(vps)} at ({x:+.2f},{y:+.2f})')
            s = self.navigate(x, y, math.atan2(y - ry, x - rx), stop_when=found, show=False)
            if s == 'stopped' or found():
                self.say(f'👀 {cls} spotted on the way!')
                return True
            if s == GoalStatus.STATUS_SUCCEEDED:
                if self.look_around(found) == 'stopped' or found():
                    self.say(f'👀 {cls} spotted!')
                    return True
            rx, ry = self.robot_xy()
            # drop viewpoints we already passed close to
            todo = [p for p in todo if math.hypot(p[0] - rx, p[1] - ry) > 0.6]
        self.say(f'searched {n} viewpoints in {(time.time() - t0) / 60:.1f} min - no {cls} found')
        return False

    def go(self, classes, reply='', exclude=()):
        """classes: preference-ordered candidates (e.g. from the LLM). Known ones first, otherwise search for any.
        exclude: object ids not to use (already visited - "換一個")."""
        if isinstance(classes, str):
            classes = [classes]
        self.cancel_evt.clear()
        self.skip_ids = set(exclude)
        self.arrived_id = None
        try:
            for c in classes:                          # 1) remembered objects, in preference order
                if self.confirmed(c) and self.go_known(c):
                    return self.arrived(reply)
            if not self.search(classes):               # 2) explore until any candidate is confirmed
                return False
            time.sleep(0.5)
            for c in classes:
                if self.confirmed(c) and self.go_known(c):
                    return self.arrived(reply)
            return False
        except Cancelled:
            self.say('cancelled - robot stopped')
            return False

    def speak(self, text):
        if text:
            self.say(f'🗣️  {text}')
            self.tts_pub.publish(String(data=text))

    def go_id(self, oid, reply=''):
        """Go to one specific object by id (from `list`)."""
        oid = self.aliases.get(oid, oid)
        o = next((o for o in self.objs if o['id'] == oid), None)
        if o is None:
            self.say(f'no object #{oid} in memory (type "list")')
            return False
        self.cancel_evt.clear()
        self.skip_ids = set()
        self.arrived_id = None
        self.say(f"going to #{oid} ({o['cls']}) at ({o['x']:+.2f},{o['y']:+.2f})")
        try:
            return self.go_known(o['cls'], only_id=oid) and self.arrived(reply)
        except Cancelled:
            self.say('cancelled - robot stopped')
            return False

    def arrived(self, reply):
        self.speak(reply or '到了。')
        return True

    # ------------------------------------------------------------ intent (LLM node with keyword fallback)
    def on_intent(self, m):
        try:
            d = json.loads(m.data)
        except json.JSONDecodeError:
            return
        if d.get('id') == self.intent_id:
            self.intent_result = d
            self.intent_evt.set()

    def understand(self, text, timeout=20.0):
        """-> (candidates, reply, source). LLM if the intent node is up, else keyword aliases."""
        if time.time() - self.intent_seen >= 5.0 and 'intent_llm' in self.get_node_names():
            self.say('(intent LLM is still loading - waiting up to 90 s ...)')
            t = time.time()
            while time.time() - self.intent_seen >= 5.0 and time.time() - t < 90:
                time.sleep(0.5)
        if time.time() - self.intent_seen < 5.0:
            self.intent_id += 1
            self.intent_evt.clear()
            self.intent_pub.publish(String(data=json.dumps({'id': self.intent_id, 'text': text}, ensure_ascii=False)))
            if self.intent_evt.wait(timeout):
                d = self.intent_result
                return d.get('candidates', []), d.get('reply_arrive', ''), f"LLM {d.get('latency_s', '?')}s"
            self.say(f'(LLM did not answer in {timeout:.0f}s - using keywords)')
        cls = self.parse(text)
        known = set(ALIASES.values())
        return ([cls] if cls in known else []), '', 'keywords'

    def list_objects(self):
        conf = [o for o in self.objs if o.get('confirmed')]
        self.say(f'--- semantic memory: {len(conf)} confirmed object(s) ---')
        if not self.objs:
            self.say('(semantic memory is empty)')
        try:
            rx, ry = self.robot_xy()
        except Exception:
            rx = ry = 0.0
        for o in sorted(conf, key=lambda o: math.hypot(o['x'] - rx, o['y'] - ry)):
            sh = o.get('shares', {o['cls']: 1.0})
            names = ' '.join(f"{c} {int(100 * x)}%" for c, x in sorted(sh.items(), key=lambda kv: -kv[1]) if x >= 0.1)
            self.say(f"#{o['id']:<3d} at ({o['x']:+.2f},{o['y']:+.2f})  {math.hypot(o['x'] - rx, o['y'] - ry):4.1f} m  "
                     f"seen {o['n']:>3d}x   {names}")
        unc = len(self.objs) - len(conf)
        if unc:
            self.say(f'(+{unc} unconfirmed candidate(s) seen fewer than 3 times)')


def main():
    rclpy.init()
    node = GoTo()
    ex = rclpy.executors.MultiThreadedExecutor(3)
    ex.add_node(node)
    threading.Thread(target=ex.spin, daemon=True).start()
    rec = None
    if node.record:
        import os
        import subprocess
        here = os.path.dirname(os.path.abspath(__file__))
        # own session: Ctrl+C in this terminal (= stop the robot) must not stop the recording
        rec = subprocess.Popen([os.path.join(here, 'detection_recorder.py')], start_new_session=True)
    time.sleep(3.0)       # receive latched objects / maps / intent-node heartbeat
    node.list_objects()
    args = ' '.join(sys.argv[1:]).split('--ros-args')[0].strip()

    def run_worker(target, args):
        worker = threading.Thread(target=target, args=args, daemon=True)
        worker.start()
        try:
            while worker.is_alive():
                worker.join(0.2)
        except KeyboardInterrupt:
            node.cancel_evt.set()
            worker.join(5.0)

    def remember_visit():
        if node.arrived_id is not None and node.arrived_id not in node.visited:
            node.visited.append(node.arrived_id)

    def run_id(oid):
        node.speak('好的，請跟我來。')
        run_worker(node.go_id, (oid, '到了。'))
        remember_visit()

    def run_another(line):
        if not node.last_cands:
            node.say('🤔 "another one" - but there is no previous request yet')
            node.speak('請先告訴我你想找什麼。')
            return
        cands = node.last_cands
        # "換一張椅子" / "另一個冰箱": a class named in the sentence overrides the previous one
        named = [c for c in set(ALIASES.values()) if c.replace('_', ' ') in line.lower()] + \
                [ALIASES[k] for k in ALIASES if not k.isascii() and k in line]
        if named:
            cands = list(dict.fromkeys(named))
        node.say(f'🔁 another one: {" > ".join(cands)}, skipping already visited ' +
                 (', '.join(f'#{i}' for i in node.visited) or '(none)'))
        node.speak('好的，我帶你去另一個。')
        run_worker(node.go, (cands, node.last_reply, tuple(node.visited)))
        remember_visit()

    def run(line):
        m = ID_RE.search(line)
        if m:
            return run_id(int(next(g for g in m.groups() if g)))
        if ANOTHER_RE.search(line):
            return run_another(line)
        cands, reply, src = node.understand(line)
        if not cands:
            node.say(f'🤔 [{src}] no matching object')
            node.speak(reply or '抱歉，我找不到可以幫你的東西。')
            return
        node.speak('好的，請跟我來。')
        node.say(f'🧠 [{src}] targets: {" > ".join(cands)}' + (f'   (will say: {reply})' if reply else ''))
        node.visited, node.last_cands, node.last_reply = [], cands, reply      # a new request starts fresh
        run_worker(node.go, (cands, reply))
        remember_visit()

    def run_home():
        def _home():
            node.cancel_evt.clear()
            try:
                node.say('going home (map origin) ...')
                st = node.navigate(0.0, 0.0, 0.0)
                node.say('🏠 home.' if st == GoalStatus.STATUS_SUCCEEDED else f'could not reach home (status {st})')
            except Cancelled:
                node.say('cancelled - robot stopped')
        worker = threading.Thread(target=_home, daemon=True)
        worker.start()
        try:
            while worker.is_alive():
                worker.join(0.2)
        except KeyboardInterrupt:
            node.cancel_evt.set()
            worker.join(5.0)

    try:
        if args:
            run_home() if args.lower() in ('home', '回家') else run(args)
        else:
            mode = 'LLM (Qwen) + keyword fallback' if time.time() - node.intent_seen < 5 else 'keywords only (intent node not running)'
            print(f'say anything: "我好累想休息" / "我想裝水" / "go to chair" ... | "換一個" (another one) | "去 17 號" / "#17" | '
                  f'"list" / "home" / "quit"  [{mode}]  (Ctrl+C = stop)')
            while True:
                try:
                    line = input('> ').strip()
                except EOFError:
                    break
                if not line:
                    continue
                node.status_pub.publish(String(data=f'> {line}'))
                if line.lower() in ('q', 'quit', 'exit'):
                    break
                if line.lower() in ('list', 'ls', '?'):
                    node.list_objects()
                    continue
                if line.lower() in ('home', 'go home', 'back', '回家', '回原點'):
                    run_home()
                    continue
                run(line)
                node.list_objects()
    except KeyboardInterrupt:
        pass
    if rec is not None:
        import signal
        rec.send_signal(signal.SIGINT)
        print('  finishing the detection video ...', flush=True)
        try:
            rec.wait(timeout=40)
        except Exception:
            rec.kill()
    rclpy.try_shutdown()


if __name__ == '__main__':
    main()
