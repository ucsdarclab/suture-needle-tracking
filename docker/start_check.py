"""Added after the synthetic run, as a diagnosis: is the large rotation error decided by the start pose?

Same main case as synthetic.py (one camera, 50 mm, W of run.py, static). Prints the error of the authors'
reconstruction without noise, and the filter's error when it starts from the true pose.
"""
import numpy as np
import torch
from transforms3d import quaternions as tq

import synthetic as syn
from tracking.run import RealTimeTracking

torch.set_default_tensor_type(torch.DoubleTensor)
torch.set_num_threads(1)


def angle(q_1, q_2):
    return np.degrees(2 * np.arccos(min(1., abs(np.dot(q_1, q_2)) / np.linalg.norm(q_1))))


def reconstruct(pos, quat):
    points = syn.FeaturePoints('simulation', 5, r_n=syn.RADIUS, K=syn.K, sim_var=0.)
    tracker = RealTimeTracking(syn.K, syn.RADIUS, syn.REF, 5, None, None, None, None)
    obs = points.getSimulatedFeaturePoints(syn.to_xyzw(pos, quat))
    tracker.n_recon.getEllipseInfo(tracker.e_fitting.fitEllipse(obs), obs)
    pose = tracker.n_recon.needlePoseReconstruction(syn.REF[:, :1])
    moved = np.vstack([syn.RADIUS * np.array([0, 1, 0]), np.zeros(3)]).T
    tip = syn.K @ (pose[:3, :3] @ moved[:, :1] + pose[:3, 3:])
    return (1e3 * np.linalg.norm(pose[:3, 3] - pos), angle(tq.mat2quat(pose[:3, :3]), quat),
            np.linalg.norm(tip[:2, 0] / tip[2, 0] - obs[:, 1]))


original = RealTimeTracking.runTracking
TRUE = {}


def from_truth(self, feature_points, pose=None, action=None, img=None):
    start = TRUE['pose'] if self.pose_u is None else pose
    return original(self, feature_points, pose=start, action=action, img=img)


for seed in range(5):
    pos_0, quat_0 = syn.truth(0.05, False, np.random.RandomState(1000 + seed))[0]
    print('CHECK seed %d reconstruction without noise: %.2f mm, %.1f deg, tip off by %.2f px'
          % ((seed,) + reconstruct(pos_0, quat_0)))
for sigma in (0.5, 1., 1.5):
    for label, method in (('reconstruction', original), ('true pose', from_truth)):
        RealTimeTracking.runTracking = method
        rows = []
        for seed in range(5):
            TRUE['pose'] = syn.to_xyzw(*syn.truth(0.05, False, np.random.RandomState(1000 + seed))[0])
            rows.append(syn.run(0.05, False, sigma, 1., False, seed).mean(0))
        rows = np.array(rows)
        print('CHECK sigma %.1f start from %s: pos %.2f mm, ori %.2f deg = %.3f rad, per seed %s deg'
              % (sigma, label, rows[:, 0].mean(), rows[:, 1].mean(), np.radians(rows[:, 1].mean()),
                 np.round(rows[:, 1], 1)))
