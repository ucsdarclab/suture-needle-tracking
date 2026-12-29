"""Score the recorded poses of trial_1 (see docker/criterion.txt)."""
import argparse
import os
import sys

import cv2
import numpy as np
import pandas as pd

from tracking.ellipse_fitting import EllipseFitting
from tracking.needle_reconstruction import NeedleReconstruction

RADIUS = 11.46e-3
DATA = 'data/trial_1/'
OUT = os.environ.get('OUT_DIR', '.')
K = pd.read_csv(DATA + 'K.csv', header=None).values
DLC = pd.read_csv(DATA + 'DLC_results.csv', header=2).values[:, 1:].reshape(-1, 5, 3)
PTS, SEEN = DLC[:, :, :2], DLC[:, :, 2] >= 0.5  # tip, body 1-3, tail


def project(pose, angles):
    pts = np.stack([RADIUS * np.cos(angles), RADIUS * np.sin(angles),
                    np.zeros_like(angles), np.ones_like(angles)])
    pix = K @ (pose @ pts)[:3]
    return (pix[:2] / pix[2]).T


def errors(poses):
    ends, body = [], []  # ends: tip and tail in turn, nan if not scored
    for pose, pts, seen in zip(poses, PTS, SEEN):
        if not np.isfinite(pose).all():
            continue
        tip_tail = project(pose, np.array([np.pi / 2, 3 * np.pi / 2]))
        dist = np.linalg.norm(tip_tail - pts[[0, 4]], axis=1)
        ends.append(np.where(seen[[0, 4]], dist, np.nan))
        arc = project(pose, np.linspace(np.pi / 2, 3 * np.pi / 2, 721))
        dist = np.linalg.norm(arc[None] - pts[1:4, None], axis=2).min(1)
        body.extend(dist[seen[1:4]])
    return np.array(ends), np.array(body)


def grey_masks():
    masks = []
    for i in range(len(PTS)):
        img = cv2.imread(DATA + 'images/frame%04d.jpg' % i).astype(np.float32)
        grey = (img[..., 2] - img[..., 1]) / np.maximum(img[..., 2], 1) < 0.15
        masks.append(cv2.dilate(grey.astype(np.uint8), np.ones((7, 7), np.uint8)))
    return masks


def share(mask, pix):
    pix = np.round(pix).astype(int)
    ok = (pix[:, 0] >= 0) & (pix[:, 0] < 1920) & (pix[:, 1] >= 0) & (pix[:, 1] < 1080)
    return mask[pix[ok, 1], pix[ok, 0]].sum() / len(pix)


def image_score(poses, masks):
    on_needle, shifted = [], []
    for pose, mask in zip(poses, masks):
        arc = project(pose, np.linspace(np.pi / 2, 5 * np.pi / 6, 200))
        on_needle.append(share(mask, arc))
        shifted.append(np.mean([share(mask, arc + s) for s in
                                ([30, 0], [-30, 0], [0, 30], [0, -30])]))
    return np.median(on_needle), np.median(shifted)


def single_frame():
    fit, recon = EllipseFitting(), NeedleReconstruction(K, RADIUS)
    ref, poses = np.array([[0.], [-RADIUS], [0.], [1.]]), []
    for pts in PTS:
        obs = pts[[4, 0, 1, 2, 3]].T
        try:
            recon.getEllipseInfo(fit.fitEllipse(obs), obs)
            poses.append(recon.needlePoseReconstruction(ref))
        except (TypeError, ValueError, np.linalg.LinAlgError):
            poses.append(np.full((4, 4), np.nan))
    return np.array(poses)


def show(label, poses):
    each, body = errors(poses)
    ends = each[np.isfinite(each)]
    print('%-16s end points median %.2f mean %.2f p95 %.2f px | body median %.2f mean %.2f p95 %.2f px'
          % (label, np.median(ends), ends.mean(), np.percentile(ends, 95),
             np.median(body), body.mean(), np.percentile(body, 95)))
    print('  apart: tail median %.2f px, tip median %.2f px' % tuple(np.nanmedian(each, axis=0)[::-1]))
    return np.median(ends), np.median(body)


parser = argparse.ArgumentParser()
parser.add_argument('--seeds', type=int, nargs='+', default=[0])
seeds = parser.parse_args().seeds
raw = single_frame()
print('single frame: no pose in %d of %d frames' % (np.isnan(raw).any((1, 2)).sum(), len(raw)))
show('single frame', raw)
masks = grey_masks()
verdicts = []
for seed in seeds:
    every = np.load(os.path.join(OUT, 'track_seed%d.npy' % seed))
    control = np.load(os.path.join(OUT, 'control_seed%d.npy' % seed))
    a1 = len(every) == 390 and bool(np.isfinite(every).all())
    ends, body = show('track seed %d' % seed, every[-340:])
    c_ends, _ = show('no update seed %d' % seed, control[-340:])
    on, off = image_score(every[-340:], masks)
    c_on, _ = image_score(control[-340:], masks)
    print('  depth %.1f..%.1f mm; arc on needle pixels %.2f, shifted 30 px %.2f, no update %.2f'
          % (every[-340:, 2, 3].min() * 1e3, every[-340:, 2, 3].max() * 1e3, on, off, c_on))
    checks = [a1, bool(ends <= 10 and body <= 10), bool(c_ends >= 2 * ends),
              bool(on >= 0.7 and on >= 2 * off)]
    texts = ['A1 finite pose for all 390 calls: %d of %d' % (np.isfinite(every).all((1, 2)).sum(), len(every)),
             'A2 median error <= 10 px: end points %.2f, body %.2f' % (ends, body),
             'A3 end points at least 2x better than without update: %.2f against %.2f px' % (ends, c_ends),
             'A4 arc on needle pixels >= 0.70 and >= 2x the shifted arc: %.3f against %.3f' % (on, off)]
    for ok, text in zip(checks, texts):
        print('  [%s] %s' % ('PASS' if ok else 'FAIL', text))
    verdicts.append(all(checks))
print('[demo] seeds with all checks passed: %d of %d' % (sum(verdicts), len(verdicts)))
print('[demo] RESULT (seed %d): %s' % (seeds[0], 'PASS' if verdicts[0] else 'FAIL'))
sys.exit(0 if verdicts[0] else 1)
