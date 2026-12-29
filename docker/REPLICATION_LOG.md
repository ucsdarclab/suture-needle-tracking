---
venue: IROS
year: 2022
repo: ucsdarclab__suture-needle-tracking
url: https://github.com/ucsdarclab/suture-needle-tracking
commit: d6c6bf1
paper: Markerless Suture Needle 6D Pose Tracking with Robust Uncertainty Estimation for Autonomous Minimally Invasive Robotic Surgery
languages: Python
ros: none
upstream_docker: none
replication_files: Dockerfile, docker/ (criterion.txt, fetch_data.sh, run_demo.sh, headless.py, evaluate.py, synthetic.py, start_check.py, check_reconstruction.py, suggested_fix.patch)
base_image: python:3.8-slim-bullseye
gpu_required: "no"
data: "downloaded: the authors' trial_1 (291 MB, public Google Drive link of the README)"
demo: the authors' run.sh on their real da Vinci sequence (340 frames), headless, scored in pixels against a control without the update step
run_command: "docker build -t osrr/ucsdarclab__suture-needle-tracking:demo . && docker run --rm --init -v $PWD/data:/opt/app/data:ro -v $PWD/out:/out osrr/ucsdarclab__suture-needle-tracking:demo"
result: partial
result_detail: "Real trial: 390/390 poses, median error 2.4-3.4 px at tail/tip (5 seeds; 200-206 px without update), 4 of 5 seeds pass all checks; the paper has no number for it. Own synthetic test (invented scene, one camera): 1.8-2.5 mm and 16-36 deg against 0.64-1.16 mm and 0.07-0.20 deg in Table I, not reproduced"
fixes: "window calls replaced in a wrapper; seeds set in the wrapper; Python packages pinned; no upstream file changed"
image_size: 1.12 GB
build_minutes: 1
work_minutes: 33
date: "2026-12-28"
---

## Summary
The released tracker runs unmodified on the authors' real sequence and its projected needle lies on the needle in the image. The paper
judges real data only by eye, so there is no number to compare. Table I (simulation) was not reproduced: its CoppeliaSim scene is not
released, and my own synthetic test gives larger errors, above all in rotation. That test uses invented scene values, so it does not
show that the paper is wrong.

## Repository
954 lines of Python: a particle filter with the "2 points + ellipse matching" observation, plus an EKF that `run.py` never calls.
The other observation models of Table I, the simulation scene and the regrasping policy of Table II are not included. No licence file:
the image is therefore only for local use and is not published.
- `trial_1` is real: 340 frames of 1920x1080, a dVRK arm over a tissue phantom, needle radius 11.46 mm, DeepLabCut points and robot
  actions. It contains no true pose.
- One camera only: `run.py` takes one K, one image folder and one set of points. The paper's simulation mentions a stereo camera.
- `run.sh` uses 5000 particles and pixel variance 100 (sigma 10 px); the paper says 2000 particles for real data.
- The motion noise is fixed in `run.py`: variance 1e-5 m² and 1e-2 rad², that is 3.2 mm and 5.7 deg per axis and frame.

## Steps
1. Read paper and code, downloaded the data with gdown, looked at four raw images.
2. Wrote `docker/criterion.txt` before the first tracker run. It was not changed.
3. Built the image (first build worked). `headless.py` replaces the OpenCV window calls, sets the seed and records the poses the authors'
   code draws. The control replaces only the update step; the authors' flip check still resets it from the detections.
4. Ran 5 seeds on trial_1, then the synthetic test (5 seeds per cell).
5. The stereo variant stopped after 15 of its 24 cells: all particle weights became zero, the pose became NaN, and
   `_flipNeedle` raised `LinAlgError: Eigenvalues did not converge` (25 mm distance, W/100, sigma 0.5). The update is
   `alphas * ob_pdfs / np.sum(alphas * ob_pdfs)` without protection. It happened with my stereo wrapper, not in the released use. Not rerun.
6. The rotation errors were large, so I added `start_check.py` afterwards, as a diagnosis outside the criterion.

## Result
**(a) Authors' trial**, median over 340 frames (`demo_5seeds.log`); detections with likelihood below 0.5 are not scored:

| Seed | tail/tip error | body error | control tail/tip | arc on needle pixels (shifted 30 px) | A1-A4 |
| --- | --- | --- | --- | --- | --- |
| 0 | 2.61 px | 2.29 px | 204.93 px | 0.77 (0.05) | pass |
| 1 | 3.42 px | 2.91 px | 206.40 px | 0.69 (0.07) | **A4 fails** (limit 0.70) |
| 2 | 2.52 px | 2.13 px | 199.94 px | 0.79 (0.05) | pass |
| 3 | 2.66 px | 2.28 px | 203.21 px | 0.77 (0.05) | pass |
| 4 | 2.40 px | 2.14 px | 202.47 px | 0.79 (0.05) | pass |

The criterion's demo verdict is seed 0: `[demo] RESULT: PASS`. The single-frame reconstruction has a lower median (0.79 px tail/tip) but
gives no pose in 22 of 340 frames and has mean 34.7 px and 95th percentile 148 px; the filter has mean 3.3-5.2 px and 95th percentile
7-16 px. The low median is expected: that ellipse is fitted through the same five points used for scoring. (Corrected below: it only comes from the tail, the tip is off by 42 px in the median.)
Pixel agreement says little about depth, which cannot be checked here. A run takes about 29 s for 390 steps with image reading and
drawing (load about 1).

**(b) Own synthetic test**, main case (one camera, 50 mm, motion noise of `run.py`), mean ± std over 5 seeds; paper = Table I, "2 points + EM":

| Motion, sigma | position, ours | paper | rotation, ours | paper |
| --- | --- | --- | --- | --- |
| static 0.5 px | 2.03 ± 0.27 mm | 0.64 | 15.8 ± 13.0 deg | 0.07 |
| static 1 px | 2.16 ± 0.29 mm | 0.84 | 35.9 ± 32.8 deg | 0.12 |
| static 1.5 px | 2.49 ± 0.79 mm | 1.14 | 22.5 ± 18.1 deg | 0.17 |
| moving 0.5 px | 1.82 ± 0.19 mm | 0.87 | 16.1 ± 13.7 deg | 0.12 |
| moving 1 px | 2.17 ± 0.24 mm | 0.85 | 35.8 ± 32.5 deg | 0.13 |
| moving 1.5 px | 2.46 ± 0.56 mm | 1.16 | 26.4 ± 19.7 deg | 0.20 |

None of the 12 numbers is within the factor 2 of the criterion. Almost all of the position error is depth.
- Sensitivity (both cameras, 25 or 50 mm, W or W/100, finished cells): position 0.59-2.49 mm, rotation 7-41 deg. Position reaches the
  paper's range in several cells, rotation in none.
- Diagnosis (`start_check.log`): without noise the authors' reconstruction returns the exact pose for 3 of 5 seeds, which also validates
  my scoring. For the other 2 it returns a wrong plane (43 and 50 deg off, tip off by 2.4 and 1.3 px): it compares only the tail point
  when it chooses between the two solutions, not the tip. (This explanation is corrected below: the second true solution is not
  among its candidates.) Starting from the true pose lowers the mean rotation error, but it stays at
  11, 14 and 15 deg for sigma 0.5, 1 and 1.5 px, so the start explains only a part.
- Open question, not confirmed: were a smaller motion noise and both stereo images used for Table I? The paper mentions a stereo camera
  model and does not give the motion noise. (An earlier version also asked if Table I is in radians. The paper says degrees, in the
  table and in the text, so this question is withdrawn.)

## How to reproduce
```
git clone -b osrr-replication https://github.com/OpenSourceRoboticsRepos/ucsdarclab__suture-needle-tracking.git
cd ucsdarclab__suture-needle-tracking
docker build -t osrr/ucsdarclab__suture-needle-tracking:demo .
mkdir -p data out && chmod 777 data out
IMG=osrr/ucsdarclab__suture-needle-tracking:demo
docker run --rm --init -v "$PWD/data:/opt/app/data" $IMG bash docker/fetch_data.sh
docker run --rm --init -e SEEDS="0 1 2 3 4" -v "$PWD/data:/opt/app/data:ro" -v "$PWD/out:/out" $IMG
docker run --rm --init -v "$PWD/out:/out" $IMG python docker/synthetic.py --case mono     # also --case stereo
docker run --rm --init $IMG python docker/start_check.py
```

## Limitations / notes
- Authors' code: tracker, reconstruction, point simulation, data. Mine: wrapper, control, pixel measures, synthetic scene, stereo update.
- Synthetic assumptions (not in the paper): 60 deg field of view, distance, tilt 20-60 deg, trajectory, exact actions, 50 + 150 frames,
  filter variance equal to the true noise, 5 mm stereo baseline.
- `fetch_data.sh` itself was not run in the first replication (it was in the test of this branch); the same file was downloaded separately with gdown and its checksum is in the script.
- Table II (regrasping) and the other rows of Table I were not attempted: no code. CoppeliaSim was not used.

## Reviewer note (2026-12-28)
The tail/tip errors of all ten real-data runs and the synthetic table were recomputed from the saved poses and per-seed values with separate code and agree. The large rotation errors of the synthetic test are averages over 5 seeds with a very large spread (up to 33 deg), partly from starts in the wrong plane; they describe the invented scene of this log, not that of the paper. If Table I were in radians, 0.07 to 0.20 would be 4 to 11 deg; this stays a guess.

## Test of this branch
Done on 2026-12-29 on a second computer (2 CPU cores, no GPU), with the image built from a fresh clone of this branch and the data
downloaded with `docker/fetch_data.sh`. The download worked (291 MB in about 40 s, checksum correct). `criterion.txt` is unchanged.

Changes to the scripts for this branch: `evaluate.py` prints each check with its values, shows tail and tip apart, and ends with exit
code 1 if seed 0 fails; `fetch_data.sh` unpacks in a separate folder and deletes the zip file; `check_reconstruction.py` and
`suggested_fix.patch` are new. The measures and limits are the same.

**Repetition.** The default demo, the 5 seeds, the one-camera synthetic test and `start_check.py` gave the numbers of the tables above.
Only one small difference: the single-frame reconstruction gives no pose in 21 frames instead of 22. Seed 1 fails A4 again
(0.685, limit 0.70). The stereo variant was not repeated.

**Tail and tip apart.** The filter is equally good at both ends: 2.4 to 3.2 px at the tail and 2.4 to 3.6 px at the tip. The
single-frame reconstruction is not: 0.00 px at the tail (its pose is built from this point) and 42 px at the tip. The pooled median
of 0.79 px in the Result section hides this, so the reconstruction is not better than the filter.

**Single-frame reconstruction.** One ellipse has two possible circles. In `needle_reconstruction.py`:
- `_target3DLocation` combines both plane orientations (+theta, -theta) with the same sign of `delta`. Only one of these two centres
  belongs to a circle that projects to the ellipse, and the second true circle is never tried. Which one is found, and whether it lies in
  front of the camera, depends on the arbitrary signs of the eigenvectors.
- `_target3DPose` multiplies the normal with `z_dir` before it computes `scale`, so for a normal towards the camera the tail
  point is placed behind the camera.
- With all candidates present, the tail cannot decide, because it is exact for both circles; the tip can. Comparing the tip
  without adding the missing candidates changes nothing.

`docker/check_reconstruction.py`, 1000 random poses without noise (K and radius of trial_1, 100 mm, tilt 20 to 60 deg):

| Needle normal | released: correct / wrong / no pose | with `suggested_fix.patch` |
| --- | --- | --- |
| away from the camera (as in trial_1) | 386 / 439 / 175 | 1000 / 0 / 0 |
| towards the camera | 0 / 825 / 175 | 1000 / 0 / 0 |

With noise of 1 px (normal away), 391 poses are within 10 deg with the released code and 873 with the patch; with 3 px, 298 and 542.

**Effect on trial_1.** Tracker with 25 seeds each, released code and patch (added after the 5 seeds, not part of the criterion). There is
no true pose, so the runs are only compared with each other; the reference is the run with patch and seed 0.
- With the patch, all 25 runs follow the same pose (median difference 1.3 to 1.6 deg, at most one frame above 20 deg), and all 25 pass A4.
- With the released code, all 25 runs start in another pose, about 115 deg away. 22 change to the common pose
  within the first 20 to 30 of the 340 frames. Seeds 1, 19 and 20 never do (median difference 129 to 130 deg). Their projection is still
  close to the needle (3.4 to 3.6 px), and seeds 1 and 20 are the only two that fail A4. This explains the FAIL of seed 1.
- The mean end-point error goes from 3.2 to 5.3 px down to 2.6 to 3.0 px with the patch.

**Synthetic test.** For the 5 start poses of the test, the second circle is 43 to 92 deg away and its tip differs by only 1.3 to
5.1 px (1000 random poses of the same scene: median 83 deg and 3.8 px). In this small image, one camera can hardly separate the two poses under
a noise of 0.5 to 1.5 px. The patch does not solve this: in a similar test with the camera of trial_1 and 3 px noise, the filter
also ended in a wrong pose in many runs. The large rotation errors above therefore describe one camera in the scene of this log and not
the stereo setup of the paper. The synthetic test was not repeated with the patch.
