"""Build a floor-aligned mobile SPZ using Walk Into Memory processing.

Uses a screen-stratified budget before wim's cleaning/levelling step so an
ordinary phone need not draw the 1.18M raw SHARP Gaussians. Covariance and
rotation remain intact; this is not a point-cloud conversion.
"""
from pathlib import Path
import json
import numpy as np
from wim import plyio, spz
from wim.mask import load_photo
from wim.pipeline import Options, process


def pack(source: Path, photo: Path, out: Path, budget: int):
    scene = plyio.read(source)
    v = scene.vertex
    xyz = plyio.positions(v)
    width, height = scene.size
    z = xyz[:, 2]
    u = scene.K[0, 0] * xyz[:, 0] / np.maximum(z, 1e-6) + scene.K[0, 2]
    y = scene.K[1, 1] * xyz[:, 1] / np.maximum(z, 1e-6) + scene.K[1, 2]
    alpha = plyio.sigmoid(v['opacity'])
    valid = np.isfinite(xyz).all(1) & (z > .08) & (z < 40) & (u >= 0) & (u < width) & (y >= 0) & (y < height) & (alpha > .025)
    ids = np.flatnonzero(valid)
    if len(ids) < 100:
        raise ValueError('照片没有生成足够的有效 3D 数据，请换一张照片')
    # One high-opacity Gaussian per screen cell, then fill remaining capacity.
    gw = max(1, int(np.sqrt(budget * width / height)))
    gh = max(1, budget // gw)
    cells = np.clip((y[ids] * gh / height).astype(int), 0, gh-1) * gw + np.clip((u[ids] * gw / width).astype(int), 0, gw-1)
    order = np.argsort(-alpha[ids], kind='stable')
    _, first = np.unique(cells[order], return_index=True)
    chosen = ids[order[first]]
    if len(chosen) < min(budget, len(ids)):
        remaining = ids[order[~np.isin(ids[order], chosen)]]
        chosen = np.concatenate((chosen, remaining[:budget-len(chosen)]))
    scene.vertex = v[np.sort(chosen[:budget])].copy()
    image = load_photo(str(photo), width, height)
    options = Options(target=budget, backplate=False, calibration_iterations=0, view_scale=.08)
    processed, sidecar, stats = process(scene, None, image, options)
    out.mkdir(exist_ok=True, parents=True)
    spz.write(out / 'scene.spz', processed)
    p = plyio.positions(processed)
    center = np.median(p, axis=0)
    # SPZ is already right/up/back. App translates the source floor to y=0.
    sidecar['mobile'] = {'budget': budget, 'count': len(processed), 'center': [float(center[0]), 0, float(-center[2])],
                         'floorY': -float(sidecar['cameraHeight']), 'coordinateSystem': 'right-up-back',
                         'floorEstimated': not stats['floor_found'], 'source': 'SHARP + Walk Into Memory',
                         'pruning': 'screen-stratified'}
    (out / 'scene.json').write_text(json.dumps(sidecar, ensure_ascii=False, indent=2))
    (out / 'stats.json').write_text(json.dumps(stats, indent=2))
    plyio.write(out / 'scene.ply', processed)
    return sidecar
