#!/usr/bin/env python3
"""Run a heavy command under a resource watchdog (added after the 2026-12-14 fork-bomb incident).

  run_guarded.py [--min-avail-gb 6] [--max-procs 64] [--max-rss-gb 24] [--max-minutes 60] [--log FILE] -- CMD ...

The command runs in its own session / process group. Every second the watchdog checks:
  * system MemAvailable  < --min-avail-gb       -> kill the whole group
  * processes in the group > --max-procs        -> kill the whole group (runaway spawning)
  * summed RSS of the group > --max-rss-gb      -> kill the whole group
  * runtime > --max-minutes                     -> kill the whole group
It logs usage every 5 s and prints the peak values at the end. Exit code: the command's, or 137 when killed.
"""
import argparse
import os
import signal
import subprocess
import sys
import time


def mem_available_gb():
    with open('/proc/meminfo') as f:
        for line in f:
            if line.startswith('MemAvailable:'):
                return int(line.split()[1]) / 1e6
    return 0.0


def group_members(pgid):
    pids, rss = [], 0
    page = os.sysconf('SC_PAGE_SIZE')
    for d in os.listdir('/proc'):
        if not d.isdigit():
            continue
        try:
            with open(f'/proc/{d}/stat') as f:
                st = f.read().rsplit(')', 1)[1].split()
            if int(st[2]) != pgid:          # field 5 (pgrp) -> index 2 after the comm field
                continue
            with open(f'/proc/{d}/statm') as f:
                rss += int(f.read().split()[1]) * page
            pids.append(int(d))
        except (FileNotFoundError, ProcessLookupError, IndexError, ValueError, PermissionError):
            continue
    return pids, rss / 1e9


def kill_group(pgid, why, log):
    msg = f'[guard] KILLING process group {pgid}: {why}'
    print(msg, file=sys.stderr, flush=True)
    log.write(msg + '\n')
    log.flush()
    for sig in (signal.SIGTERM, signal.SIGKILL):
        try:
            os.killpg(pgid, sig)
        except ProcessLookupError:
            return
        time.sleep(3)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--min-avail-gb', type=float, default=6.0)
    ap.add_argument('--max-procs', type=int, default=64)
    ap.add_argument('--max-rss-gb', type=float, default=24.0)
    ap.add_argument('--max-minutes', type=float, default=60.0)
    ap.add_argument('--log', default=os.path.expanduser(f'~/robotic_final/tools/guard_{time.strftime("%Y%m%d_%H%M%S")}.log'))
    ap.add_argument('cmd', nargs=argparse.REMAINDER)
    a = ap.parse_args()
    cmd = a.cmd[1:] if a.cmd and a.cmd[0] == '--' else a.cmd
    if not cmd:
        ap.error('no command given (use: run_guarded.py [options] -- CMD ...)')

    log = open(a.log, 'w')
    t0 = time.time()
    p = subprocess.Popen(cmd, start_new_session=True)       # own session => own process group (pgid == pid)
    pgid = p.pid
    peak_rss = peak_procs = 0
    min_avail = mem_available_gb()
    killed = None
    print(f'[guard] pid {p.pid} | limits: avail>={a.min_avail_gb} GB, procs<={a.max_procs}, rss<={a.max_rss_gb} GB, '
          f'{a.max_minutes} min | log {a.log}', file=sys.stderr, flush=True)
    while p.poll() is None:
        pids, rss = group_members(pgid)
        avail = mem_available_gb()
        peak_rss, peak_procs, min_avail = max(peak_rss, rss), max(peak_procs, len(pids)), min(min_avail, avail)
        el = time.time() - t0
        if int(el) % 5 == 0:
            log.write(f'{el:7.0f}s procs={len(pids):4d} rss={rss:6.1f}GB avail={avail:6.1f}GB\n')
            log.flush()
        if avail < a.min_avail_gb:
            killed = f'system MemAvailable {avail:.1f} GB < {a.min_avail_gb} GB'
        elif len(pids) > a.max_procs:
            killed = f'{len(pids)} processes > {a.max_procs} (runaway spawning?)'
        elif rss > a.max_rss_gb:
            killed = f'group RSS {rss:.1f} GB > {a.max_rss_gb} GB'
        elif el > a.max_minutes * 60:
            killed = f'runtime {el / 60:.1f} min > {a.max_minutes} min'
        if killed:
            kill_group(pgid, killed, log)
            break
        time.sleep(1.0)
    rc = p.wait() if not killed else 137
    summary = (f'[guard] done in {(time.time() - t0) / 60:.1f} min, exit {rc} | peak group RSS {peak_rss:.1f} GB, '
               f'peak procs {peak_procs}, lowest system avail {min_avail:.1f} GB' + (f' | KILLED: {killed}' if killed else ''))
    print(summary, file=sys.stderr, flush=True)
    log.write(summary + '\n')
    log.close()
    sys.exit(rc)


if __name__ == '__main__':
    main()
