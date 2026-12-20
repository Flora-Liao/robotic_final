#!/usr/bin/env python3
"""Semantic object map: fuses /semantic/observations into persistent objects in the map frame.

- Association (per frame, one-to-one, greedy on score) between a detection and an object of the same class or a
  confusable class (merge_groups). They are the SAME object if
    footprints overlap (detection's 10 cm map cells vs the object's cells, >= `overlap_min`), or
    centroids are close (< `assoc_dist`) AND the colour appearance is similar (>= `app_min`) AND the 3D size is
    compatible (height ratio >= `size_min`),
  and never if they look clearly different (appearance < `app_reject`) without footprint overlap.
  Each object keeps class votes, e.g. a sofa seen as 'bed' from some angles is one object {sofa: 60%, bed: 40%};
  'cls' = top vote, 'classes' = every class with >= `class_share` of the votes.
- Merge pass every 3 s: duplicates (overlapping footprints, or close + alike) are merged into the older/larger
  object; the removed id is kept in 'aliases' {old: new} so go_to can follow its target.
- Lock: "lock <id>" (go_to's current target) - a locked object is FROZEN: its position, class and footprint do not
  change and it always survives merges (duplicates are absorbed into it) until "unlock".
- An object is CONFIRMED after `min_obs` observations (frames); only confirmed objects are used for navigation.
- Pub: /semantic_map/objects (std_msgs/String JSON, latched)   /semantic_map/markers (MarkerArray, for Foxglove)
- Cmd: /semantic_map/cmd std_msgs/String: "save [path]" | "load [path]" | "clear" | "forget <id>" | "lock <id>" | "unlock"
- Autosave every 30 s to ~/robotic_final/maps/semantic_objects_latest.json; param load_file to start from a file.
"""
import json
import math
import os
import time

import numpy as np

import rclpy
from geometry_msgs.msg import Point
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy
from std_msgs.msg import ColorRGBA, String
from visualization_msgs.msg import Marker, MarkerArray

LATCHED = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL, reliability=ReliabilityPolicy.RELIABLE)
CELL = 0.10      # footprint grid (m) - same as semantic_detector.py
COLORS = {'chair': (0.1, 0.6, 1.0), 'sofa': (0.6, 0.3, 0.9), 'bed': (0.9, 0.5, 0.1), 'table': (0.5, 0.35, 0.2),
          'bench': (0.3, 0.7, 0.3), 'water_dispenser': (0.0, 0.8, 0.8), 'kettle': (0.9, 0.2, 0.2),
          'bottle': (0.2, 0.9, 0.5), 'cup': (0.95, 0.85, 0.1), 'refrigerator': (0.7, 0.7, 0.7)}


class SemanticMap(Node):
    def __init__(self):
        super().__init__('semantic_map')
        p = self.declare_parameter
        self.assoc = p('assoc_dist', 0.7).value
        self.min_obs = int(p('min_obs', 3).value)
        self.merge = p('merge_dist', 0.4).value
        self.share = p('class_share', 0.3).value
        # only classes the detector confuses with each other may be merged across class (cup on a table stays separate)
        self.groups = [set(g.split(',')) for g in p('merge_groups', ['chair,sofa,bed,bench', 'cabinet,refrigerator',
                                                                      'table,cabinet', 'water_dispenser,refrigerator']).value]
        self.overlap_min = p('overlap_min', 0.3).value
        self.app_min = p('app_min', 0.6).value
        self.app_reject = p('app_reject', 0.35).value
        self.size_min = p('size_min', 0.5).value
        self.search = p('search_dist', 1.5).value
        self.aliases = {}       # removed id -> surviving id
        self.locked = None
        self.autosave = os.path.expanduser(p('autosave_file', '~/robotic_final/maps/semantic_objects_latest.json').value)
        load = p('load_file', '').value
        self.objs = []          # dicts: id, cls, x, y, z, w, n, conf, labels, first, last
        self.next_id = 0
        if load:
            self.load(os.path.expanduser(load))
        self.create_subscription(String, 'semantic/observations', self.on_obs, 10)
        self.create_subscription(String, 'semantic_map/cmd', self.on_cmd, 10)
        self.pub_objs = self.create_publisher(String, 'semantic_map/objects', LATCHED)
        self.pub_mk = self.create_publisher(MarkerArray, 'semantic_map/markers', LATCHED)
        self.pub_alias = self.create_publisher(String, 'semantic_map/aliases', LATCHED)
        self.create_timer(1.0, self.publish)
        self.create_timer(30.0, lambda: self.save(self.autosave, quiet=True))
        self.create_timer(3.0, self.merge_pass)
        self.get_logger().info(f'semantic map ready ({len(self.objs)} objects loaded)')

    # ------------------------------------------------------------ fusion
    # ------------------------------------------------------------ similarity
    def compatible(self, cls, votes):
        return cls in votes or any(cls in g and any(c in g for c in votes) for g in self.groups)

    @staticmethod
    def cellset(o):
        """Object footprint: cells seen at least twice once the object has a few observations (drops depth noise)."""
        cc = o.get('cellcount')
        if not cc:
            return set()
        k = 2 if o['n'] >= 4 else 1
        return {tuple(map(int, c.split(','))) for c, n in cc.items() if n >= k}

    @staticmethod
    def dilate(cells):
        return {(i + a, j + b) for i, j in cells for a in (-1, 0, 1) for b in (-1, 0, 1)}

    @staticmethod
    def app_sim(h1, h2):
        if h1 is None or h2 is None:
            return None
        return float(np.dot(h1, h2) / (np.linalg.norm(h1) * np.linalg.norm(h2) + 1e-9))

    @staticmethod
    def size_sim(s1, s2):
        if not s1 or not s2:
            return None
        h1, h2 = s1[2], s2[2]          # height is the part of the size that does not depend on the viewpoint
        return min(h1, h2) / max(h1, h2, 1e-3)

    def score(self, o, ob, ocells):
        """-> (score, why) if detection o can be object ob, else None."""
        d = math.hypot(ob['x'] - o['x'], ob['y'] - o['y'])
        if d > self.search or not self.compatible(o['cls'], ob.get('votes', {ob['cls']: 1})):
            return None
        obc = self.cellset(ob)
        ov = len(ocells & self.dilate(obc)) / len(ocells) if ocells and obc else 0.0
        app = self.app_sim(o.get('hist'), ob.get('hist'))
        siz = self.size_sim(o.get('size'), ob.get('size'))
        same_cls = o['cls'] in ob.get('votes', {ob['cls']: 1})
        if app is not None and app < self.app_reject and ov < 0.5:
            return None                                   # clearly looks different
        if ov >= self.overlap_min:
            return 2.0 + ov + (app or 0.5), f'overlap {ov:.2f}'
        lim = self.assoc if same_cls else self.merge
        if d < lim and (app is None or app >= self.app_min) and (siz is None or siz >= self.size_min):
            return 1.0 - d / lim + (app or 0.5), f'dist {d:.2f} app {app if app is None else round(app, 2)}'
        return None

    # ------------------------------------------------------------ fusion
    def on_obs(self, msg):
        obs = [o for o in json.loads(msg.data) if not o['cls'].startswith('_')]
        cells = [{tuple(c) for c in o.get('cells', [])} for o in obs]
        pairs = []
        for i, o in enumerate(obs):
            for ob in self.objs:
                sc = self.score(o, ob, cells[i])
                if sc:
                    pairs.append((sc[0], i, ob['id']))
        used_o, used_ob, match = set(), set(), {}
        for sc, i, oid in sorted(pairs, reverse=True):     # one-to-one: two chairs in one frame stay two chairs
            if i in used_o or oid in used_ob:
                continue
            used_o.add(i)
            used_ob.add(oid)
            match[i] = oid
        byid = {ob['id']: ob for ob in self.objs}
        for i, o in enumerate(obs):
            if i in match:
                self.update(byid[match[i]], o, cells[i])
            else:
                ob = {'id': self.next_id, 'cls': o['cls'], 'x': o['x'], 'y': o['y'], 'z': o['z'], 'w': 0.0, 'n': 0,
                      'conf': o['conf'], 'labels': [], 'votes': {}, 'classes': [o['cls']],
                      'first': time.time(), 'last': time.time(), 'cellcount': {}, 'hist': None, 'size': None}
                self.objs.append(ob)
                self.next_id += 1
                self.update(ob, o, cells[i])

    def update(self, best, o, cells):
        w = max(o['conf'], 0.05)
        if best['id'] == self.locked:          # navigation target: frozen (position, class, footprint) until unlock
            best['n'] += 1
            best['last'] = time.time()
            return
        W = best['w'] + w
        for k in ('x', 'y', 'z'):
            best[k] = (best[k] * best['w'] + o[k] * w) / W
        if o.get('hist') is not None:
            h = np.array(o['hist'])
            best['hist'] = (h if best.get('hist') is None else
                            (np.array(best['hist']) * best['w'] + h * w) / W).round(4).tolist()
        if o.get('size'):
            best['size'] = o['size'] if not best.get('size') else \
                [round(max(a, b) if k < 2 else (a * best['w'] + b * w) / W, 2)     # extent grows, height averages
                 for k, (a, b) in enumerate(zip(best['size'], o['size']))]
        cc = best.setdefault('cellcount', {})
        for c in cells:
            key = f'{c[0]},{c[1]}'
            cc[key] = cc.get(key, 0) + 1
        best['w'] = W
        best['n'] += 1
        best['conf'] = max(best['conf'], o['conf'])
        best['last'] = time.time()
        if o['label'] not in best['labels']:
            best['labels'].append(o['label'])
        v = best.setdefault('votes', {})
        v[o['cls']] = v.get(o['cls'], 0.0) + w
        self.revote(best)
        if best['n'] == self.min_obs:
            self.get_logger().info(f"confirmed {'/'.join(best['classes'])} #{best['id']} "
                                   f"at ({best['x']:.2f}, {best['y']:.2f})")

    def revote(self, ob):
        v = ob['votes']
        tot = sum(v.values()) or 1.0
        ob['cls'] = max(v, key=v.get)
        ob['classes'] = [c for c, x in sorted(v.items(), key=lambda kv: -kv[1]) if x / tot >= self.share]

    # ------------------------------------------------------------ duplicate clean-up
    def merge_pass(self):
        changed = True
        while changed:
            changed = False
            objs = sorted(self.objs, key=lambda o: (-o['n'], o['id']))
            for a_i, a in enumerate(objs):
                for b in objs[a_i + 1:]:
                    if not self.compatible(b['cls'], a.get('votes', {a['cls']: 1})):
                        continue
                    d = math.hypot(a['x'] - b['x'], a['y'] - b['y'])
                    if d > self.search:
                        continue
                    ca, cb = self.cellset(a), self.cellset(b)
                    iou = len(self.dilate(ca) & cb) / max(1, min(len(ca), len(cb))) if ca and cb else 0.0
                    app = self.app_sim(a.get('hist'), b.get('hist'))
                    siz = self.size_sim(a.get('size'), b.get('size'))
                    dup = iou >= self.overlap_min or (d < self.merge and (app is None or app >= self.app_min + 0.1)
                                         and (siz is None or siz >= self.size_min))
                    if app is not None and app < self.app_reject and iou < 0.5:
                        dup = False
                    if dup:
                        keep, drop = (b, a) if self.locked == b['id'] else (a, b)
                        self.absorb(keep, drop, f'iou {iou:.2f} dist {d:.2f} app {app if app is None else round(app, 2)}')
                        changed = True
                        break
                if changed:
                    break

    def absorb(self, keep, drop, why):
        if keep['id'] == self.locked:          # frozen target: just swallow the duplicate, change nothing
            keep['n'] += drop['n']
            self.objs = [o for o in self.objs if o['id'] != drop['id']]
            self.aliases[drop['id']] = keep['id']
            for k, v in list(self.aliases.items()):
                if v == drop['id']:
                    self.aliases[k] = keep['id']
            self.get_logger().info(f"merged duplicate #{drop['id']} into locked target #{keep['id']} ({why})")
            return
        W = keep['w'] + drop['w']
        for k in ('x', 'y', 'z'):
            keep[k] = (keep[k] * keep['w'] + drop[k] * drop['w']) / W
        if keep.get('hist') is not None and drop.get('hist') is not None:
            keep['hist'] = ((np.array(keep['hist']) * keep['w'] + np.array(drop['hist']) * drop['w']) / W).round(4).tolist()
        keep['w'] = W
        keep['n'] += drop['n']
        keep['conf'] = max(keep['conf'], drop['conf'])
        keep['first'] = min(keep['first'], drop['first'])
        keep['last'] = max(keep['last'], drop['last'])
        for c, n in drop.get('cellcount', {}).items():
            keep.setdefault('cellcount', {})[c] = keep['cellcount'].get(c, 0) + n
        for c, x in drop.get('votes', {}).items():
            keep['votes'][c] = keep['votes'].get(c, 0.0) + x
        keep['labels'] = list(dict.fromkeys(keep['labels'] + drop['labels']))
        self.revote(keep)
        self.objs = [o for o in self.objs if o['id'] != drop['id']]
        self.aliases[drop['id']] = keep['id']
        for k, v in list(self.aliases.items()):
            if v == drop['id']:
                self.aliases[k] = keep['id']
        self.get_logger().info(f"merged duplicate #{drop['id']} into #{keep['id']} "
                               f"({'/'.join(keep['classes'])}, {why})")

    def confirmed(self):
        return [o for o in self.objs if o['n'] >= self.min_obs]

    # ------------------------------------------------------------ output
    def publish(self):
        out = []
        for o in self.objs:
            d = {k: (round(v, 3) if isinstance(v, float) else v) for k, v in o.items()
                 if k not in ('w', 'votes', 'cellcount', 'hist')}
            d['locked'] = o['id'] == self.locked
            v = o.get('votes', {o['cls']: 1.0})
            tot = sum(v.values()) or 1.0
            d['shares'] = {c: round(x / tot, 2) for c, x in v.items()}
            d.setdefault('classes', [o['cls']])
            d['confirmed'] = o['n'] >= self.min_obs
            out.append(d)
        self.pub_objs.publish(String(data=json.dumps(out)))
        self.pub_alias.publish(String(data=json.dumps({str(k): v for k, v in self.aliases.items()})))
        ma = MarkerArray()
        clear = Marker()
        clear.action = Marker.DELETEALL
        ma.markers.append(clear)
        for o in self.objs:
            conf = o['n'] >= self.min_obs
            r, g, b = COLORS.get(o['cls'], (1.0, 1.0, 1.0))
            m = Marker()
            m.header.frame_id = 'map'
            m.ns, m.id, m.type = 'objects', o['id'], Marker.CYLINDER
            m.pose.position.x, m.pose.position.y, m.pose.position.z = o['x'], o['y'], 0.25
            m.pose.orientation.w = 1.0
            m.scale.x = m.scale.y = 0.35
            m.scale.z = 0.5
            m.color = ColorRGBA(r=r, g=g, b=b, a=0.85 if conf else 0.25)
            ma.markers.append(m)
            t = Marker()
            t.header.frame_id = 'map'
            t.ns, t.id, t.type = 'labels', o['id'], Marker.TEXT_VIEW_FACING
            t.pose.position.x, t.pose.position.y, t.pose.position.z = o['x'], o['y'], 0.75
            t.pose.orientation.w = 1.0
            t.scale.z = 0.22
            t.color = ColorRGBA(r=1.0, g=1.0, b=1.0, a=1.0 if conf else 0.4)
            t.text = f"{'/'.join(o.get('classes', [o['cls']]))} #{o['id']} ({o['n']})" + ('' if conf else ' ?')
            ma.markers.append(t)
        self.pub_mk.publish(ma)

    # ------------------------------------------------------------ persistence / commands
    def save(self, path, quiet=False):
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, 'w') as f:
            json.dump({'frame': 'map', 'saved': time.strftime('%Y-%m-%d %H:%M:%S'), 'objects': self.objs,
                       'aliases': self.aliases}, f)
        if not quiet:
            self.get_logger().info(f'saved {len(self.objs)} objects ({len(self.confirmed())} confirmed) -> {path}')

    def load(self, path):
        d = json.load(open(path))
        self.objs = d['objects']
        for o in self.objs:                       # files from before footprint/appearance association
            o.setdefault('votes', {o['cls']: o.get('w', 1.0)})
            o.setdefault('cellcount', {})
            o.setdefault('hist', None)
            o.setdefault('size', None)
        self.aliases = {int(k): v for k, v in d.get('aliases', {}).items()}
        self.next_id = max([o['id'] for o in self.objs], default=-1) + 1
        self.get_logger().info(f'loaded {len(self.objs)} objects from {path}')

    def on_cmd(self, msg):
        parts = msg.data.strip().split(maxsplit=1)
        if not parts:
            return
        c, arg = parts[0].lower(), (os.path.expanduser(parts[1]) if len(parts) > 1 else None)
        if c == 'save':
            self.save(arg or os.path.expanduser(f'~/robotic_final/maps/semantic_{time.strftime("%Y%m%d_%H%M%S")}.json'))
        elif c == 'load':
            self.load(arg or self.autosave)
        elif c == 'lock' and arg is not None:
            try:
                oid = int(parts[1])
            except ValueError:
                return
            self.locked = self.aliases.get(oid, oid)
            self.get_logger().info(f'locked #{self.locked} (navigation target)')
        elif c == 'unlock':
            self.locked = None
        elif c == 'clear':
            self.objs, self.next_id, self.aliases, self.locked = [], 0, {}, None
            self.get_logger().info('cleared')
        elif c == 'forget' and arg is not None:      # "forget <id>": object was not there any more
            try:
                oid = int(parts[1])
            except ValueError:
                return
            before = len(self.objs)
            oid = self.aliases.get(oid, oid)
            self.objs = [o for o in self.objs if o['id'] != oid]
            if self.locked == oid:
                self.locked = None
            if len(self.objs) < before:
                self.get_logger().info(f'forgot object #{oid}')


def main():
    rclpy.init()
    node = SemanticMap()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, rclpy.executors.ExternalShutdownException):
        pass
    finally:
        try:
            node.save(node.autosave)
        except Exception:
            pass
        rclpy.try_shutdown()


if __name__ == '__main__':
    main()
