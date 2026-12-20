#!/usr/bin/env python3
"""Browser version of lidar_live.py: open http://localhost:8765 (VS Code Remote auto-forwards the port).

Same handheld ICP mapping; drawing happens in the browser, so it works over SSH with no display.
"""
import argparse
import json
import os
import signal
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlparse

import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from lidar_live import URG, Mapper, to_xy  # noqa: E402

PAGE = r"""<!doctype html><html><head><meta charset="utf-8"><title>URG live map</title>
<meta name="viewport" content="width=device-width,initial-scale=1">
<style>
 body{margin:0;font:14px system-ui,sans-serif;background:#111;color:#ddd}
 header{display:flex;gap:12px;align-items:center;padding:8px 12px;flex-wrap:wrap}
 button{background:#333;color:#eee;border:1px solid #555;border-radius:6px;padding:6px 12px;cursor:pointer}
 button:hover{background:#444} #st{font-family:monospace} .bad{color:#f66;font-weight:600}
 main{display:flex;gap:8px;padding:0 8px 8px;flex-wrap:wrap}
 .pane{flex:1 1 420px;min-width:0} .pane h3{margin:4px 0;font-weight:500}
 canvas{width:100%;aspect-ratio:1;background:#000;border:1px solid #333;border-radius:6px;display:block}
</style></head><body>
<header><b>URG-04LX live</b>
 <button onclick="act('save')">Save map (s)</button>
 <button onclick="act('reset')">Reset (r)</button>
 <label><input type="checkbox" id="follow" checked> follow</label>
 <span id="st"></span></header>
<main>
 <div class="pane"><h3>Current scan (up = forward)</h3><canvas id="c1"></canvas></div>
 <div class="pane"><h3 id="mt">Map</h3><canvas id="c2"></canvas></div>
</main>
<script>
let map=[], mapver=-1, d=null;
const c1=document.getElementById('c1'), c2=document.getElementById('c2');
function fit(c){const r=c.getBoundingClientRect(),k=devicePixelRatio;c.width=r.width*k;c.height=r.width*k;}
function act(a){fetch('/'+a,{method:'POST'}).then(r=>r.text()).then(t=>{document.getElementById('st').textContent=t});}
addEventListener('keydown',e=>{if(e.key=='s')act('save');if(e.key=='r')act('reset');});
function tri(g,x,y,th,s){g.save();g.translate(x,y);g.rotate(-th);g.beginPath();g.moveTo(s,0);g.lineTo(-s*.6,s*.6);g.lineTo(-s*.6,-s*.6);g.closePath();g.fillStyle='#f33';g.fill();g.restore();}
function grid(g,W,cx,cy,sc,step){g.strokeStyle='#222';g.lineWidth=1;g.beginPath();
 const x0=Math.floor((cx-W/2/sc)/step)*step,x1=cx+W/2/sc;for(let x=x0;x<=x1;x+=step){const p=W/2+(x-cx)*sc;g.moveTo(p,0);g.lineTo(p,W);}
 const y0=Math.floor((cy-W/2/sc)/step)*step,y1=cy+W/2/sc;for(let y=y0;y<=y1;y+=step){const p=W/2-(y-cy)*sc;g.moveTo(0,p);g.lineTo(W,p);}g.stroke();}
function draw(){
 if(!d)return; fit(c1); fit(c2);
 // scan view: sensor x(forward) -> screen up
 let g=c1.getContext('2d'),W=c1.width,sc=W/9; g.clearRect(0,0,W,W);
 g.strokeStyle='#222';g.beginPath();for(let r=1;r<=4;r++){g.moveTo(W/2+r*sc,W/2);g.arc(W/2,W/2,r*sc,0,7);}g.stroke();
 g.fillStyle='#4af'; const ps=Math.max(2,devicePixelRatio*2);
 for(const [x,y] of d.scan) g.fillRect(W/2-y*sc-ps/2, W/2-x*sc-ps/2, ps, ps);
 tri(g,W/2,W/2,Math.PI/2,10*devicePixelRatio);
 // map view
 g=c2.getContext('2d');W=c2.width;g.clearRect(0,0,W,W);
 let xs=map.map(p=>p[0]).concat([d.pose[0]]), ys=map.map(p=>p[1]).concat([d.pose[1]]);
 let lo=[Math.min(...xs)-.5,Math.min(...ys)-.5], hi=[Math.max(...xs)+.5,Math.max(...ys)+.5];
 let cx=(lo[0]+hi[0])/2, cy=(lo[1]+hi[1])/2, span=Math.max(hi[0]-lo[0],hi[1]-lo[1],3);
 if(document.getElementById('follow').checked){cx=d.pose[0];cy=d.pose[1];span=Math.max(span,8);}
 sc=W/span; grid(g,W,cx,cy,sc,1);
 const X=x=>W/2+(x-cx)*sc, Y=y=>W/2-(y-cy)*sc;
 g.fillStyle='#eee'; const pm=Math.max(1.5,devicePixelRatio*1.5);
 for(const [x,y] of map) g.fillRect(X(x)-pm/2,Y(y)-pm/2,pm,pm);
 g.strokeStyle='#f90';g.lineWidth=2;g.beginPath();d.traj.forEach(([x,y],i)=>i?g.lineTo(X(x),Y(y)):g.moveTo(X(x),Y(y)));g.stroke();
 tri(g,X(d.pose[0]),Y(d.pose[1]),d.pose[2],10*devicePixelRatio);
 const bad=d.quality<0.5, mt=document.getElementById('mt');
 mt.innerHTML=`Map (${map.length} pts, match ${(d.quality*100).toFixed(0)}%)`+(bad?' <span class="bad">TRACKING WEAK: slow down / go back</span>':'');
 document.getElementById('st').textContent=`${d.hz.toFixed(1)} Hz | x=${d.pose[0].toFixed(2)} y=${d.pose[1].toFixed(2)} th=${(d.pose[2]*180/Math.PI).toFixed(0)}°`;
}
async function loop(){
 try{const r=await fetch('/data?mapver='+mapver); d=await r.json();
  if(d.map){map=d.map;mapver=d.mapver;} draw();}catch(e){document.getElementById('st').textContent='disconnected';}
 setTimeout(loop,100);}
addEventListener('resize',draw); loop();
</script></body></html>"""


class State:
    def __init__(self, port, outdir):
        self.urg = URG(port)
        self.mapper = Mapper()
        self.outdir = outdir
        self.lock = threading.Lock()
        self.scan = np.empty((0, 2))
        self.mapver = 0
        self.hz = 0.0
        self.stop = threading.Event()

    def run(self):
        n, t0 = 0, time.time()
        while not self.stop.is_set():
            r = self.urg.scan()
            if r is None:
                continue
            xy = to_xy(r)
            with self.lock:
                before = len(self.mapper.map)
                self.mapper.update(xy)
                if len(self.mapper.map) != before:
                    self.mapver += 1
                self.scan = xy
            n += 1
            if n % 20 == 0:
                self.hz, n, t0 = 20 / (time.time() - t0), 0, time.time()

    def snapshot(self, client_ver):
        with self.lock:
            m = self.mapper
            out = {"scan": np.round(self.scan, 3).tolist(), "pose": m.pose.tolist(),
                   "traj": np.round(np.array(m.traj[-3000:]), 3).tolist(),
                   "quality": m.quality, "hz": self.hz, "mapver": self.mapver}
            if client_ver != self.mapver:
                out["map"] = np.round(m.map, 3).tolist()
        return out

    def save(self):
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        with self.lock:
            pts, traj = self.mapper.map.copy(), np.array(self.mapper.traj)
        if not len(pts):
            return "map empty, nothing saved"
        os.makedirs(self.outdir, exist_ok=True)
        base = os.path.join(self.outdir, "lidar_map_" + time.strftime("%Y%m%d_%H%M%S"))
        np.save(base + "_points.npy", pts)
        np.save(base + "_traj.npy", traj)
        fig, ax = plt.subplots(figsize=(8, 8))
        ax.scatter(pts[:, 0], pts[:, 1], s=1, c="k")
        ax.plot(traj[:, 0], traj[:, 1], c="tab:orange", lw=1)
        ax.set_aspect("equal"); ax.grid(alpha=0.3); ax.set_xlabel("m"); ax.set_ylabel("m")
        fig.savefig(base + ".png", dpi=150, bbox_inches="tight")
        plt.close(fig)
        print("saved", base + ".png", flush=True)
        return "saved " + base + ".png"


def make_handler(st):
    class H(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def _send(self, code, body, ctype):
            b = body.encode() if isinstance(body, str) else body
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(b)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(b)

        def do_GET(self):
            u = urlparse(self.path)
            if u.path == "/":
                self._send(200, PAGE, "text/html; charset=utf-8")
            elif u.path == "/data":
                v = int(parse_qs(u.query).get("mapver", ["-1"])[0])
                self._send(200, json.dumps(st.snapshot(v)), "application/json")
            else:
                self._send(404, "not found", "text/plain")

        def do_POST(self):
            if self.path == "/save":
                self._send(200, st.save(), "text/plain")
            elif self.path == "/reset":
                with st.lock:
                    st.mapper.reset()
                    st.mapver += 1
                self._send(200, "map reset", "text/plain")
            else:
                self._send(404, "not found", "text/plain")

    return H


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", default="/dev/hokuyo")
    ap.add_argument("--http", type=int, default=8765)
    ap.add_argument("--host", default="127.0.0.1", help="use 0.0.0.0 to expose on LAN/tailscale")
    ap.add_argument("--out", default=os.path.expanduser("~/robotic_final/maps_raw"))
    a = ap.parse_args()
    st = State(a.port, a.out)
    threading.Thread(target=st.run, daemon=True).start()
    srv = ThreadingHTTPServer((a.host, a.http), make_handler(st))
    print(f"Open http://localhost:{a.http}  (Ctrl+C to stop; map auto-saves on exit)", flush=True)

    def _quit(*_):
        raise KeyboardInterrupt

    signal.signal(signal.SIGINT, _quit)
    signal.signal(signal.SIGTERM, _quit)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        srv.server_close()
        st.stop.set()
        print(st.save())
        time.sleep(0.2)
        st.urg.close()


if __name__ == "__main__":
    main()
