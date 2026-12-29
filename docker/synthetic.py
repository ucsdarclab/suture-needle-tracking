"""Own synthetic test after Sec. III-A of the paper; scene values are assumptions (docker/criterion.txt)."""
import argparse
import csv
import os

import numpy as np
import torch
from transforms3d import quaternions as tq

from tracking.feature_points import FeaturePoints
from tracking.run import RealTimeTracking

RADIUS, BASELINE, WARM, FRAMES = 5.4e-3, 5e-3, 50, 150
K = np.array([[221.7, 0., 128.], [0., 221.7, 128.], [0., 0., 1.]])
REF = np.array([[0., 0.], [-RADIUS, RADIUS], [0., 0.], [1., 1.]])


def truth(depth, moving, rng):
    """List of (position, quaternion wxyz) in the camera frame."""
    tilt, az = np.radians(rng.uniform(20, 60)), rng.uniform(0, 2 * np.pi)
    q_0 = tq.qmult(tq.axangle2quat([np.cos(az), np.sin(az), 0], tilt),
                   tq.axangle2quat([0, 0, 1], rng.uniform(0, 2 * np.pi)))
    p_0, d_p, axis = np.array([0, 0, depth]), rng.normal(size=3), rng.normal(size=3)
    d_p /= np.linalg.norm(d_p)
    poses = []
    for i in range(WARM + FRAMES):
        s = np.sin(2 * np.pi * max(0, i - WARM) / FRAMES) if moving else 0.
        poses.append((p_0 + 5e-3 * s * d_p,
                      tq.qmult(tq.axangle2quat(axis, np.radians(20) * s), q_0)))
    return poses


def to_xyzw(pos, quat):
    return np.concatenate([pos, quat[1:], quat[:1]])


def run(depth, moving, sigma, w_scale, stereo, seed):
    poses = truth(depth, moving, np.random.RandomState(1000 + seed))
    np.random.seed(seed)
    points = FeaturePoints('simulation', 5, r_n=RADIUS, K=K, sim_var=sigma ** 2)
    w = w_scale * torch.diag(torch.tensor([1e-5, 1e-5, 1e-5, 1e-2, 1e-2, 1e-2]))
    v = torch.diag(sigma ** 2 * torch.ones(7))
    p_0 = torch.diag(torch.tensor([1e-6, 1e-6, 1e-6, 1e-3, 1e-3, 1e-3]))
    tracker = RealTimeTracking(K, RADIUS, REF, 5, w, v, None, p_0, 5000)
    shift, right = np.array([BASELINE, 0, 0, 0, 0, 0, 0]), {}
    if stereo:
        filt = tracker.n_track
        one = filt.PFUpdate

        def both(particles, alphas, new_ob):
            _, alphas = one(particles, alphas, new_ob)
            _, alphas = one(particles - shift[:, None], alphas, {'f_pts': right['pts']})
            return filt.particles2Pose(particles, alphas), alphas
        filt.PFUpdate = both
    result = []
    for i, (pos, quat) in enumerate(poses):
        now = to_xyzw(pos, quat)
        last_pos, last_quat = poses[max(0, i - 1)]
        step = tq.qmult(quat, tq.qinverse(last_quat))
        step = step if step[0] >= 0 else -step
        step[0] = min(step[0], 1.)
        obs = points.getSimulatedFeaturePoints(now)
        right['pts'] = points.getSimulatedFeaturePoints(now - shift)
        try:
            tracker.runTracking(obs, action=to_xyzw(pos - last_pos, step))
        except (TypeError, np.linalg.LinAlgError):
            if tracker.pose_u is not None:
                raise
            continue  # no reconstruction from these noisy points: try the next frame
        if i < WARM:
            continue
        if tracker.pose_u is None:
            result.append([np.nan] * 3)
            continue
        est = tracker.pose_u.numpy()
        q_est = np.concatenate([est[6:], est[3:6]]) / np.linalg.norm(est[3:])
        diff = est[:3] - pos
        angle = 2 * np.arccos(min(1., abs(np.dot(q_est, quat))))
        result.append([1e3 * np.linalg.norm(diff), np.degrees(angle), 1e3 * abs(diff[2])])
    return np.array(result)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--case', choices=['mono', 'stereo'], default='mono')
    parser.add_argument('--seeds', type=int, default=5)
    parser.add_argument('--out', default=os.environ.get('OUT_DIR', '.'))
    args = parser.parse_args()
    torch.set_default_tensor_type(torch.DoubleTensor)
    torch.set_num_threads(1)
    with open(os.path.join(args.out, 'synthetic_%s.csv' % args.case), 'w', newline='') as handle:
        writer = csv.writer(handle)
        writer.writerow('case depth_mm w_scale motion sigma seed pos_mm ori_deg abs_z_mm nan_frames'.split())
        for depth in (0.05, 0.025):
            for w_scale in (1., 0.01):
                for moving in (False, True):
                    for sigma in (0.5, 1., 1.5):
                        rows = []
                        for seed in range(args.seeds):
                            res = run(depth, moving, sigma, w_scale, args.case == 'stereo', seed)
                            bad = int(np.isnan(res).any(1).sum())
                            rows.append(res.mean(0))
                            writer.writerow([args.case, depth * 1e3, w_scale, int(moving), sigma, seed,
                                             *np.round(rows[-1], 4), bad])
                            handle.flush()
                        mean, std = np.mean(rows, 0), np.std(rows, 0)
                        print('SYN %s z=%.0f mm W*%g %s sigma=%.1f: pos %.2f +- %.2f mm (|dz| %.2f), ori %.2f +- %.2f deg = %.3f rad'
                              % (args.case, depth * 1e3, w_scale, 'moving' if moving else 'static', sigma,
                                 mean[0], std[0], mean[2], mean[1], std[1], np.radians(mean[1])))


if __name__ == '__main__':
    main()
