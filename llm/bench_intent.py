#!/home/aup/robotic_final/venv_det/bin/python
"""Benchmark local LLMs on intent -> object-class parsing, Chinese vs English (parallel test set).

  bench_intent.py Qwen/Qwen3.5-2B [more models ...]      # each model runs in its own subprocess
Writes ~/robotic_final/llm/results/<model>.json and prints a summary table (overall, zh, en).
"""
import json
import os
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
EVAL = json.load(open(os.path.join(HERE, 'intent_eval.json')))
OUT = os.path.join(HERE, 'results')
LANGS = ('zh', 'en')


def check(item, d):
    if d is None:
        return ['invalid JSON']
    c = d['candidates']
    if item.get('none'):
        return [f'should be none, got {c}'] if c else []
    if not c:
        return ['empty candidates']
    fails = []
    if c[0] not in item['top']:
        fails.append(f'top1 {c[0]} not in {item["top"]}')
    for n in item.get('need', []):
        if n not in c:
            fails.append(f'missing {n}')
    if 'need_any2' in item and len(set(c) & set(item['need_any2'])) < 2:
        fails.append(f'need >=2 of {item["need_any2"]}')
    bad = set(c) & set(item.get('forbid', []))
    if bad:
        fails.append(f'forbidden {sorted(bad)}')
    return fails


def run_child(model_id):
    import torch
    from intent_parser import LLMIntentParser
    p = LLMIntentParser(model_id)
    p.parse('warm up')                     # first call compiles GPU kernels (~1 min), not timed
    rows = []
    for item in EVAL:
        for lang in LANGS:
            d, raw, dt = p.parse(item[lang])
            f = check(item, d)
            rows.append({'lang': lang, 'q': item[lang], 'none': bool(item.get('none')), 'ok': not f, 'fails': f,
                         'json': d is not None, 'top1': (not item.get('none') and d is not None and bool(d['candidates'])
                                                         and d['candidates'][0] in item['top']),
                         'out': d, 'raw': raw[:300], 's': round(dt, 2)})
    res = {'model': model_id, 'load_s': round(p.load_s, 1),
           'vram_gb': round(torch.cuda.max_memory_allocated() / 1e9, 1), 'rows': rows}
    os.makedirs(OUT, exist_ok=True)
    json.dump(res, open(os.path.join(OUT, model_id.replace('/', '__') + '.json'), 'w'), ensure_ascii=False, indent=1)


def stats(rows):
    nav = [r for r in rows if not r['none']]
    non = [r for r in rows if r['none']]
    lat = sorted(r['s'] for r in rows)
    return {'pass': sum(r['ok'] for r in rows), 'n': len(rows), 'top1': sum(r['top1'] for r in nav), 'n_nav': len(nav),
            'none': sum(r['ok'] for r in non), 'n_none': len(non), 'json': sum(r['json'] for r in rows),
            'lat_med': lat[len(lat) // 2], 'lat_max': lat[-1]}


def table(results):
    hdr = f"{'model':26s} | {'ALL pass':>9s} | {'中文 pass':>9s} {'top1':>6s} {'reject':>6s} | {'EN pass':>8s} {'top1':>6s} {'reject':>6s} | {'json':>6s} {'s/query':>8s} {'GB':>5s}"
    print('\n' + hdr + '\n' + '-' * len(hdr))
    for r in results:
        a = stats(r['rows'])
        z = stats([x for x in r['rows'] if x['lang'] == 'zh'])
        e = stats([x for x in r['rows'] if x['lang'] == 'en'])
        print(f"{r['model']:26s} | {a['pass']:>3d}/{a['n']:<3d} {100 * a['pass'] / a['n']:3.0f}% |"
              f" {z['pass']:>2d}/{z['n']:<2d}{100 * z['pass'] / z['n']:4.0f}% {z['top1']:>2d}/{z['n_nav']:<2d} {z['none']:>2d}/{z['n_none']:<2d}  |"
              f" {e['pass']:>2d}/{e['n']:<2d}{100 * e['pass'] / e['n']:3.0f}% {e['top1']:>2d}/{e['n_nav']:<2d} {e['none']:>2d}/{e['n_none']:<2d}  |"
              f" {a['json']:>2d}/{a['n']:<2d} {a['lat_med']:>7.2f}  {r['vram_gb']:>4.1f}")
    print('\nfailures:')
    for r in results:
        bad = [x for x in r['rows'] if not x['ok']]
        print(f"  {r['model']}: " + ('none' if not bad else ''))
        for x in bad:
            got = x['out']['candidates'] if x['out'] else 'INVALID'
            print(f"     [{x['lang']}] {x['q']}  -> {got}   ({'; '.join(x['fails'])})")


if __name__ == '__main__':
    if len(sys.argv) == 3 and sys.argv[1] == '--child':
        os.environ.setdefault('MIOPEN_FIND_MODE', '2')
        run_child(sys.argv[2])
        sys.exit(0)
    # SAFETY (2026-12-14 fork-bomb incident): a child must never act as a parent.
    if os.environ.get('BENCH_INTENT_CHILD'):
        sys.exit('refusing to spawn: already inside a benchmark child')
    if any(a.startswith('-') for a in sys.argv[1:]):
        sys.exit(f'unexpected arguments: {sys.argv[1:]}')
    import resource
    resource.setrlimit(resource.RLIMIT_NPROC, (2048, 2048))   # hard cap: runaway spawning fails instead of hanging the box
    models = sys.argv[1:]
    results = []
    for m in models:
        t = time.time()
        print(f'=== {m}', flush=True)
        env = dict(os.environ, BENCH_INTENT_CHILD='1')
        try:
            r = subprocess.run([sys.executable, __file__, '--child', m], capture_output=True, text=True,
                               env=env, timeout=900)      # one child at a time, max 15 min each
        except subprocess.TimeoutExpired:
            print('   TIMEOUT (15 min) - skipped', flush=True)
            continue
        f = os.path.join(OUT, m.replace('/', '__') + '.json')
        if r.returncode != 0 or not os.path.exists(f):
            print('   FAILED:', (r.stderr or r.stdout)[-800:], flush=True)
            continue
        res = json.load(open(f))
        print(f"   {sum(x['ok'] for x in res['rows'])}/{len(res['rows'])} passed in {time.time() - t:.0f}s", flush=True)
        results.append(res)
    table(results)
