#!/usr/bin/env python3
"""Compare occupancy-grid maps (e.g. slam_toolbox vs RTAB-Map built from the same bag).

  /usr/bin/python3 ~/robotic_final/tools/compare_maps.py A.yaml B.yaml [more.yaml ...]
Prints metrics and writes <first>_vs_....png with the maps side by side (+ an overlay of the first two).

Metrics (higher is not always better - read them together):
  free m2        explored free area
  occupied cells wall cells
  specks         isolated occupied blobs <= 2 cells inside free space (noise / ghost obstacles)  -> lower is better
  wall thickness mean thickness of walls in cells (1-2 = sharp, >3 = blurred/doubled)                -> lower is better
  overlap IoU    agreement of occupied cells with the first map (after alignment by map origin)
"""
import os
import sys

import numpy as np
import yaml
from PIL import Image
from scipy import ndimage


def load(path):
    y = yaml.safe_load(open(path))
    img = np.array(Image.open(os.path.join(os.path.dirname(path), y['image'])).convert('L'))
    if y.get('negate', 0):
        img = 255 - img
    occ = img < 50
    free = img > 250
    return {'name': os.path.basename(path).rsplit('.', 1)[0], 'img': img, 'occ': occ, 'free': free,
            'res': y['resolution'], 'origin': y['origin'][:2]}


def metrics(m):
    occ, free, res = m['occ'], m['free'], m['res']
    lab, n = ndimage.label(occ, structure=np.ones((3, 3)))
    sizes = ndimage.sum(occ, lab, range(1, n + 1)) if n else np.array([])
    specks = 0
    for i, s in enumerate(sizes, 1):
        if s <= 2:
            ring = ndimage.binary_dilation(lab == i, iterations=2) & (lab != i)
            if free[ring].mean() > 0.8:
                specks += 1
    # wall thickness: occupied cells / skeleton length
    try:
        from skimage.morphology import skeletonize
        skel = skeletonize(occ).sum()
    except ImportError:
        skel = (occ & ~ndimage.binary_erosion(occ)).sum() / 2 or 1
    return {'free m2': free.sum() * res * res, 'occupied cells': int(occ.sum()), 'specks': specks,
            'wall thickness': occ.sum() / max(skel, 1)}


def to_world(m, ox, oy, w, h, res):
    """Resample map m into a common world grid (origin ox,oy, size w x h, resolution res)."""
    H = m['img'].shape[0]
    jj, ii = np.mgrid[0:h, 0:w]
    x = ox + (ii + 0.5) * res
    y = oy + (jj + 0.5) * res
    ci = ((x - m['origin'][0]) / m['res']).astype(int)
    cj = (H - 1 - ((y - m['origin'][1]) / m['res']).astype(int))
    ok = (ci >= 0) & (ci < m['img'].shape[1]) & (cj >= 0) & (cj < H)
    out = np.zeros((h, w), bool)
    out[ok] = m['occ'][cj[ok], ci[ok]]
    return out


def main():
    paths = sys.argv[1:]
    if len(paths) < 2:
        sys.exit(__doc__)
    maps = [load(p) for p in paths]
    rows = [(m['name'], metrics(m)) for m in maps]
    res = min(m['res'] for m in maps)
    xs = [m['origin'][0] for m in maps] + [m['origin'][0] + m['img'].shape[1] * m['res'] for m in maps]
    ys = [m['origin'][1] for m in maps] + [m['origin'][1] + m['img'].shape[0] * m['res'] for m in maps]
    ox, oy, w, h = min(xs), min(ys), int((max(xs) - min(xs)) / res), int((max(ys) - min(ys)) / res)
    ref = ndimage.binary_dilation(to_world(maps[0], ox, oy, w, h, res), iterations=1)
    print(f"{'map':40s} {'free m2':>8s} {'occ cells':>9s} {'specks':>7s} {'wall thick':>10s} {'IoU vs 1st':>10s}")
    for m, (name, k) in zip(maps, rows):
        o = ndimage.binary_dilation(to_world(m, ox, oy, w, h, res), iterations=1)
        iou = (o & ref).sum() / max((o | ref).sum(), 1)
        print(f"{name:40s} {k['free m2']:8.1f} {k['occupied cells']:9d} {k['specks']:7d} {k['wall thickness']:10.2f} {iou:10.2f}")
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, len(maps) + 1, figsize=(6 * (len(maps) + 1), 6))
    for a, m in zip(ax, maps):
        e = [m['origin'][0], m['origin'][0] + m['img'].shape[1] * m['res'],
             m['origin'][1], m['origin'][1] + m['img'].shape[0] * m['res']]
        a.imshow(m['img'], cmap='gray', extent=e)
        a.set_title(m['name'])
        a.set_xlim(ox, ox + w * res)
        a.set_ylim(oy, oy + h * res)
    A, B = to_world(maps[0], ox, oy, w, h, res), to_world(maps[1], ox, oy, w, h, res)
    ov = np.ones((h, w, 3))
    ov[A] = (1, 0, 0)
    ov[B] = (0, 0.4, 1)
    ov[A & B] = (0, 0, 0)
    ax[-1].imshow(ov, origin='lower', extent=[ox, ox + w * res, oy, oy + h * res])
    ax[-1].set_title(f'overlay: red={maps[0]["name"][:18]}  blue={maps[1]["name"][:18]}  black=both')
    out = os.path.join(os.path.dirname(paths[0]), '_vs_'.join(m['name'] for m in maps[:2]) + '.png')
    fig.savefig(out, dpi=70, bbox_inches='tight')
    print('figure:', out)


if __name__ == '__main__':
    main()
