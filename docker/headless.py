"""Run tracking.run unmodified with the arguments of run.sh: no window, poses recorded."""
import argparse
import os
import re
import runpy
import sys
import time

import cv2
import numpy as np

from tracking.needle_reconstruction import NeedleReconstruction
from tracking.needle_tracking import NeedleTracking

parser = argparse.ArgumentParser()
parser.add_argument('--seed', type=int, default=0)
parser.add_argument('--no-update', action='store_true', help='control: skip the update step')
args = parser.parse_args()

out = os.environ.get('OUT_DIR', '.')
name = '%s_seed%d' % ('control' if args.no_update else 'track', args.seed)
poses = []
draw = NeedleReconstruction.projectEstNeedlePose


def record(self, pose, img, show=True):
    """Keep the pose, let the authors' code draw it, and save a few pictures."""
    poses.append(np.array(pose))
    draw(self, pose, img, show)
    frame = len(poses) - 51
    if args.seed == 0 and frame in (0, 60, 110, 160, 220, 339):
        cv2.imwrite(os.path.join(out, '%s_%04d.jpg' % (name, frame)), img)


NeedleReconstruction.projectEstNeedlePose = record
cv2.imshow = lambda *_: None
cv2.waitKey = lambda *_: -1
cv2.destroyAllWindows = lambda: None
if args.no_update:
    NeedleTracking.PFUpdate = lambda self, particles, alphas, new_ob: (
        self.particles2Pose(particles, alphas), alphas)

with open('run.sh') as handle:
    options = re.search(r'tracking\.run (.*)', handle.read()).group(1).split()
np.random.seed(args.seed)
sys.argv = ['tracking.run'] + options
start = time.time()
runpy.run_module('tracking.run', run_name='__main__')
np.save(os.path.join(out, name + '.npy'), np.array(poses))
print('[%s] %d poses in %.1f s' % (name, len(poses), time.time() - start))
