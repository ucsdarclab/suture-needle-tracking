"""Does the single-frame reconstruction return the true pose when the five points have no noise?

Uses the K matrix and the needle radius of trial_1, a needle at 100 mm and random orientations (tilt 20 to 60 deg).
See "Test of this branch" in docker/REPLICATION_LOG.md; docker/suggested_fix.patch is the change tested there.
"""
import numpy as np
import pandas as pd
from transforms3d import quaternions as tq

from tracking.feature_points import FeaturePoints
from tracking.run import EllipseFitting, NeedleReconstruction

RADIUS, DEPTH, COUNT = 11.46e-3, 0.10, 1000
K = pd.read_csv('data/trial_1/K.csv', header=None).values
REF = np.array([[0., 0.], [-RADIUS, RADIUS], [0., 0.], [1., 1.]])


def random_pose(rng, away):
    """Position and quaternion (wxyz); the needle normal points away from the camera or towards it."""
    tilt, azimuth = np.radians(rng.uniform(20, 60)), rng.uniform(0, 2 * np.pi)
    quat = tq.qmult(tq.axangle2quat([np.cos(azimuth), np.sin(azimuth), 0], tilt),
                    tq.axangle2quat([0, 0, 1], rng.uniform(0, 2 * np.pi)))
    if not away:
        quat = tq.qmult(quat, [0, 0, 1, 0])
    return DEPTH * np.array([rng.uniform(-.2, .2), rng.uniform(-.15, .15), 1.]), quat


def reconstruct(points):
    recon = NeedleReconstruction(K, RADIUS)
    recon.getEllipseInfo(EllipseFitting().fitEllipse(points), points)
    try:
        return recon.needlePoseReconstruction(REF)  # patched code: tail and tip
    except ValueError:
        return recon.needlePoseReconstruction(REF[:, :1])  # released code: tail only


for away in (True, False):
    rng, angles, missing = np.random.RandomState(1), [], 0
    simulated = FeaturePoints('simulation', 5, r_n=RADIUS, K=K, sim_var=0.)
    for _ in range(COUNT):
        pos, quat = random_pose(rng, away)
        found = reconstruct(simulated.getSimulatedFeaturePoints(np.concatenate([pos, quat[1:], quat[:1]])))
        if np.isnan(found).any():
            missing += 1
            continue
        cosine = (np.trace(found[:3, :3].T @ tq.quat2mat(quat)) - 1) / 2
        angles.append(np.degrees(np.arccos(np.clip(cosine, -1, 1))))
    print('normal %-19s correct pose (< 0.1 deg) %4d, wrong pose %4d, no pose %4d, of %d'
          % ('away from the camera' if away else 'towards the camera', np.sum(np.array(angles) < 0.1),
             np.sum(np.array(angles) >= 0.1), missing, COUNT))
