# SyncMMH: synchronized motion capture and video-based pose for manual material handling

SyncMMH pairs marker-based motion capture with human pose estimated from up to five cameras while 24 people (12 men, 12 women) lift, carry, push, pull, walk, and stand. The recordings with verified timing are ready to use: motion capture and pose in one file, on one time axis, with a table that describes every motion.

| | |
|---|---|
| Motions with verified timing | 7,014 (6,059 lifts and carries) in 1,157 recordings |
| Camera views of those motions | 25,044 (18.0 hours) |
| All annotated camera views | 34,875 (25.9 hours) |
| Lifting videos with verified timing | 81% |
| Timing difference on held-out lift segments | median 0.44 frame, 95th percentile 2.1 frames (60 Hz) |

[Gallery](#gallery) · [Get the dataset](#get-the-dataset) · [Synchronization](#synchronization) · [Download](#data-download) · [Quick start](#quick-start) · [Data format](#modalities) · [Citation](#citation)

## Gallery

<p align="center">
  <img src="visualization/lift.gif" width="820" alt="Lifting a box between shelves, seen in 3D and from four cameras">
</p>

Orange is the motion capture and blue is the pose BlazePose found in the video. The motion capture is projected into each camera with the estimated camera position and time offset. Participants can be identified in the videos, so only skeletons are shown. Where the blue skeleton is missing, BlazePose found no person.

<table>
  <tr>
    <td width="50%"><img src="visualization/carry.gif" width="100%" alt="Carrying a large box"></td>
    <td width="50%"><img src="visualization/push.gif" width="100%" alt="Pushing a cart"></td>
  </tr>
  <tr>
    <td width="50%"><img src="visualization/pull.gif" width="100%" alt="Pulling a cart"></td>
    <td width="50%"><img src="visualization/walk.gif" width="100%" alt="Walking"></td>
  </tr>
  <tr>
    <td colspan="2" align="center"><img src="visualization/stand.gif" width="50%" alt="Standing"></td>
  </tr>
</table>

## Dataset at a glance

<p align="center">
  <img src="figures/dataset_overview.png" width="640" alt="Camera views and frames with verified timing, by activity and camera">
</p>

Views with verified timing (tiers A and B). Every camera that recorded a motion adds one view, and pilot participant `s1` is left out. The counts and the figure come from `scripts/dataset_summary.py`.

## Get the dataset

The files are attached to the [latest release](https://github.com/s2h22/SyncMMH/releases/latest). Every file pairs the pose of one model with the synchronized motion capture.

| File | Pose model | Covers | Size |
|---|---|---|---|
| `s02.zip` to `s25.zip` | BlazePose | All 7,014 motions, whole recordings, with all 37 markers | 1.6 GB in total |
| [`pose_nlf.zip`](https://github.com/s2h22/SyncMMH/releases/latest/download/pose_nlf.zip) | Neural Localizer Fields | Start and end of lifts and carries | 47 MB |
| [`pose_sam3d_body.zip`](https://github.com/s2h22/SyncMMH/releases/latest/download/pose_sam3d_body.zip) | SAM 3D Body | Start and end of lifts and carries | 70 MB |
| [`pose_openpose.zip`](https://github.com/s2h22/SyncMMH/releases/latest/download/pose_openpose.zip) | OpenPose | Start and end of lifts and carries | 50 MB |
| [`pose_hrnet.zip`](https://github.com/s2h22/SyncMMH/releases/latest/download/pose_hrnet.zip) | HRNet | Start and end of lifts and carries | 50 MB |
| [`pose_vitpose.zip`](https://github.com/s2h22/SyncMMH/releases/latest/download/pose_vitpose.zip) | ViTPose | Start and end of lifts and carries | 50 MB |

Unzip them in `data/`. Each model can be used on its own. One recording is included as a sample, so the code below runs right after cloning.

```
data/
├── motions.csv            one row per motion: activity, box, direction, start and end, hand heights, cameras
├── views.csv              one row per motion and camera: video frames, time offset, tier
├── recordings.csv         one row per motion capture recording
├── lift_kinematics.csv.gz joint angles, hand height, and reach at the start and end of every lift, from motion capture and six pose models
├── sample/s03_push_01.npz
├── recordings/s02/s02_lift_01.npz, ...       BlazePose and motion capture (from the release)
└── recordings/s02/s02_lift_01_nlf.npz, ...   the same for one further model (from the release)
```

```python
import sys, pandas as pd
sys.path.append("scripts")
from load_recording import Recording

r = Recording("data/sample/s03_push_01.npz")
mocap, pose = r.aligned("c1")       # both (n_frames, 16, 3): the same 16 joints at the same instants
print(r.cameras, r.joint_names)

motions = pd.read_csv("data/motions.csv")
low_lifts = motions[(motions.activity == "lift") & (motions.start_hand_height_cm < 75)]
m = low_lifts.iloc[0]               # joints of this lift: joints[int(m.start_sample):int(m.end_sample) + 1]
```

**Recording file (`.npz`)**

| Array | Meaning |
|---|---|
| `markers` | `(n_samples, 37, 3)`: marker positions in meters at 60 Hz, `NaN` where a marker was hidden. X is mediolateral, Y up, Z along the walkway |
| `joints` | `(n_samples, 16, 3)`: joint positions derived from the markers, as used in the analysis. Elbows, wrists, knees, and ankles are midpoints of the medial and lateral markers, hips come from a regression on the pelvis markers (Harrington et al., 2007), and shoulders, heels, and toes are single markers. Gaps are filled only when short (0.2 s, or 1 s when the other marker of a pair is visible) |
| `c1_frame` | Video frame index (from 0) of every pose from camera 1. The same arrays exist for each camera with verified timing |
| `c1_mocap_sample` | The motion capture sample (fractional, from 0) at the instant of that frame |
| `c1_world`, `c1_image` | `(n_frames, 22, 3)`: unfiltered BlazePose result, in meters with the origin at the hips, and in image coordinates from 0 to 1 |
| `c1_camera` | Camera parameters for `project` in `scripts/analysis/synclib.py` (not available for walking) |
| `marker_names`, `joint_names`, `keypoint_names` | Names of the 37 markers, 16 joints, and 22 BlazePose keypoints |

Video frames without a pose are left out, so check `c1_frame` for gaps.

### Files of the further models (`_nlf.npz`, `_sam3d_body.npz`, `_openpose.npz`, `_hrnet.npz`, `_vitpose.npz`)

| Array | Meaning |
|---|---|
| `c1_joints` | `(n_frames, n_joints, 3)`: pose of the model in meters, in camera axes |
| `c1_mocap` | `(n_frames, 16, 3)`: motion capture joints at the same instants, in meters, in the axes of the laboratory |
| `c1_frame`, `c1_mocap_sample` | Video frame index and motion capture sample of every row |
| `c1_up` | Vertical direction in camera axes |
| `c1_keypoints`, `c1_keypoints_mocap`, `c1_keypoints_frame`, `c1_keypoints_mocap_sample` | OpenPose, HRNet, and ViTPose only: image positions and score of the model, with their own motion capture and time |
| `joint_names`, `mocap_joint_names`, `keypoint_names` | Names of the joints |

```python
import numpy as np
z = np.load("data/recordings/s02/s02_lift_01_nlf.npz")
pose, mocap = z["c1_joints"], z["c1_mocap"]      # row i of both is the same instant
```

### Completeness of the motion capture

Boxes and shelves hide markers, mostly in lifting. Hidden joints are `NaN` and are not filled, so select the joints you need. Share of the samples within the motions in which a joint is present:

| Joint | Lift and carry | Walk | Push | Pull | Stand |
|---|---|---|---|---|---|
| Wrists | 81% | 99% | 91% | 89% | 98% |
| Elbows | 79% | 98% | 96% | 95% | 98% |
| Left shoulder | 52% | 100% | 97% | 99% | 100% |
| Right shoulder | 97% | 100% | 100% | 99% | 100% |
| Hips | 28% | 97% | 67% | 80% | 85% |
| Knees, ankles, heels, toes | 95% | 100% | 98% | 99% | 98% |

For pairs, the lower of the two sides is given.

**Motion table (`motions.csv`)**

| Column | Meaning |
|---|---|
| `motion`, `recording`, `participant` | Identifiers. `s02_lift_01_003` is the third motion of recording `s02_lift_01` |
| `activity` | `lift`, `carry`, `walk`, `push`, `pull`, or `stand` |
| `box`, `direction`, `shelves` | Box size, direction of the lift, and adjacent or distant shelves. For walking and the cart, `direction` is toward or away from camera 1 |
| `layout` | Walking only: regular or close-up camera positions |
| `start_sample`, `end_sample`, `duration_s` | Extent in the motion capture (median of the cameras) and duration |
| `start_hand_height_cm`, `end_hand_height_cm` | Lifts and carries: height of the hands above the floor from motion capture, empty where markers were hidden |
| `cameras` | Cameras with verified timing |

In `recordings.csv`, `marker_names` tells whether the markers were named by hand or automatically, and `missing_markers` is the share of hidden markers. The pose of the five further models in `data/pose_3d/` uses the same video frames: match `camera`, `task_parameters`, and `video` with `views.csv`, then use `offset_frames + rate * frame`.

**Lifting kinematics (`lift_kinematics.csv.gz`)**

One row per lift or carry, camera, and event (`start` or `end`). These are the values behind the comparison of pose models, so the errors can be recomputed without running any model.

| Column | Meaning |
|---|---|
| `motion`, `camera`, `event` | Match `motions.csv` and `views.csv` |
| `seen_from` | Side of the body that the camera saw (`front`, `side`, or `back`), from motion capture |
| `mocap_*` | Motion capture |
| `<model>_one_*` | Pose model with this camera only: `blazepose`, `openpose`, `hrnet`, `vitpose`, `nlf`, or `sam3d_body` |
| `<model>_several_*` | The same model triangulated from all cameras with verified timing |

Each method has `trunk_deg`, `shoulder_deg`, `elbow_deg`, `knee_deg`, `height_cm`, and `reach_cm`. Values are empty where markers were hidden or the model gave no result.

```python
k = pd.read_csv("data/lift_kinematics.csv.gz")
values = [c for c in k if c.endswith(("_deg", "_cm"))]
k = k.dropna(subset=values)         # the 4,224 postures available from every method
print((k.nlf_one_height_cm - k.mocap_height_cm).abs().median())     # 5.3 cm
```

## Synchronization

`data/sync/sync_offsets.csv` has one row per video paired with a motion capture recording. To find the motion capture sample for a video frame:

```
mocap_sample = offset_frames + rate * video_frame
```

Both indices start at 0. `video_frame` is the frame index used in the pose files. The video runs at 59.94 Hz and the motion capture at 60 Hz, so using equal frame numbers drifts by about 16 frames over a 4.5-minute recording.

| Column | Meaning |
|---|---|
| `tier` | `A`, `B`, or `not verified` (see below) |
| `reprojection_error_px` | Median distance between projected motion capture joints and video keypoints |
| `held_out_difference_frames` | Offset difference between the segments used for alignment and the segments left out (empty for walking) |
| `arm_leg_difference_frames` | Offset difference when only the arms or only the legs are used |

| Tier | Reprojection error | Held-out difference | Arm and leg difference |
|---|---|---|---|
| A | < 10 px | ≤ 1 frame | ≤ 3 frames |
| B | < 10 px | ≤ 3 frames | ≤ 6 frames |

Walking trials share one camera position across many short recordings. Their tiers use the reprojection error and an arm and leg difference of 1 frame (A) or 3 frames (B).

| Activity | Tier A | Tier B | Share of all videos accepted |
|---|---|---|---|
| Lift and carry | 646 | 78 | 81% |
| Push | 450 | 119 | 68% |
| Pull | 431 | 122 | 68% |
| Walk | 1,754 | 494 | 84% |
| Stand | 47 | 65 | 29% |

As a check that does not use pose at all, the time between cameras was also measured from their sound for 872 camera pairs. The median difference from the table was 1.1 frames. One camera unit recorded sound about 4 frames apart from its own images in part of the sessions. Without that unit, 98% of pairs agreed within 3 frames.

### Known issues

- All videos were recorded in the GoPro **SuperView** mode, which stretches the image sideways, most strongly near the edges. A pinhole or purely radial lens model does not fit.
- Cameras were moved between some box sizes and shelf layouts. Use a separate camera position for each combination.
- Fourteen videos have a wrong label in `data/metadata.txt` and in the pose files: twelve close-up walking trials of `s25`, camera 1, are labeled as regular view (`rv`), and one push and one pull of `s15`, camera 2, are swapped. `data/sync/label_corrections.csv` lists the correct labels, which `motions.csv` and `views.csv` already use. The original identifiers are unchanged so that the files still match each other.
- The released BlazePose output covers about 79% of the annotated frames.
- For eight lifts of camera 1, the start or end frame in `metadata.txt` and in the BlazePose text files differs from `views.csv` by 1 to 8 frames. The analysis used the frames in `views.csv`.

## Data Download

Most users only need the [recordings with verified timing](#get-the-dataset). The complete source files are listed here. The large ones are hosted externally. See the [Modalities](#modalities) section below for download links and the folder structure to use after downloading.

| Component | Size | Format | Host | Remark |
|---|---|---|---|---|
| Recordings with verified timing | 1.6 GB | `.npz` | [Latest release](https://github.com/s2h22/SyncMMH/releases/latest) | BlazePose and motion capture on one time axis, one file per participant |
| Further pose models with motion capture | 267 MB | `.npz` | [Latest release](https://github.com/s2h22/SyncMMH/releases/latest) | One file per model |
| Original motion capture | 304 GB | `.trc` + Cortex-associated files | Available upon request — contact the author ([apps.ehee@gmail.com](mailto:apps.ehee@gmail.com)) | `.trc` (coordinate data) plus Cortex auxiliary files (`.add`, `.cap`, `.trb`) and mocap camera video (`.avi`) |
| Pose (all cameras) | 1.85 GB (zipped) | `.txt` | [`pose_data.zip`](https://github.com/s2h22/SyncMMH/releases/latest/download/pose_data.zip) | 4 files after unzipping: `raw_poses_3d_normalized.txt` (1.83 GB), `raw_poses_3d_world.txt` (1.92 GB), `pre_processed_poses_3d_normalized.txt` (1.77 GB), `pre_processed_poses_3d_world.txt` (1.86 GB) |
| Pose at lift start and end from five further models | 158 MB | `.npz` | Included in this repo (`data/pose_3d/`) | Lifts with verified timing only; see [below](#further-pose-models-npz) |
| Metadata | 510 KB | `.txt` | Included in this repo (`data/metadata.txt`) | |

## Experimental Setup

Five GoPro Hero8 Black cameras (1920×1080, 59.94 Hz, SuperView) and a 14-camera infrared motion capture system (Cortex v7.02.1815, Motion Analysis Corp.) recorded the tasks. The cameras stood on tripods at a height of about 1.4 m in a half circle around the work area: one at the end of the walkway, two on the diagonals, and one on each side.

<p align="center">
  <img src="figures/experimental_layout.png" width="460" alt="Camera and shelf layout seen from above">
</p>

The dataset covers six tasks: pushing and pulling a cart, standing, walking, lifting, and carrying.

## Quick start

The analysis code is in [`scripts/analysis`](scripts/analysis/README.md).

```bash
# Trial and frame counts by activity, camera, and subject
cd scripts
python dataset_summary.py
```

```python
# Motion capture samples that belong to the frames of one video
import pandas as pd
sync = pd.read_csv("data/sync/sync_offsets.csv")
row = sync[(sync.tier != "not verified") & (sync.activity == "lift")].iloc[0]
mocap_sample = row.offset_frames + row.rate * 1000   # video frame 1000
```

## File Naming Convention

The activity and experimental conditions for each trial are encoded into a **trial identifier** in `data/metadata.txt`, following this format:

```
[activity]_[camera]-[subject]-[task parameters]-[filename]
```

**Example:** `lift_c1-s1-sr2laf-GH010014` — a lifting trial using a small box, moved right-to-left, at an adjacent shelf location, recorded by fixed cameras.

| Field | Values |
|---|---|
| `activity` | `push`, `pull`, `stand`, `walk`, `lift`, `carry` |
| `camera` | `c1`–`c5` |
| `subject` | `s2`–`s25` |
| `filename` | GoPro video filename (e.g., `GH010014`) |

**`task parameters`** — the tag's structure depends on the activity:

| Activity | Tag structure | Values |
|---|---|---|
| Push / Pull | `[relation]` | `gc` (getting close) or `gf` (getting far) — direction relative to camera `c1`, which stands at the end of the path |
| Stand | `na` | No task parameters apply; the tag is fixed as non-applicable |
| Walk | `[relation][view]` | `relation`: `gc`/`gf` as above. `view`: `cv` (close-up view, cameras repositioned 2 m from the path center for the second half of the walking trials) or `rv` (regular view, default camera positions) |
| Lift / Carry | `[size][direction][location][state]` | `size`: `s` (small), `m` (medium), `l` (large). `direction`: `r2l` (right-to-left) or `l2r` (left-to-right). `location`: `a` (adjacent shelves) or `d` (distant shelves). `state`: `f` (fixed cameras) or `m` (moving cameras) |

Immediately below each trial identifier, one or more `start_frame/end_frame` lines (1-based) mark each trial's extent. Lifting and carrying tasks involve multiple trials per recording, so their identifiers are followed by multiple frame-index lines; every other task consists of a single trial with just one line.

## Modalities

Raw multi-view video (1.24 TB, five cameras; see [Experimental Setup](#experimental-setup) for the camera specs) is part of the original data collection but isn't distributed as its own downloadable component, since participants are identifiable in it; the modalities below are.

### 1. Motion Capture (`.trc`)

Original motion capture files (304 GB total, `.trc` and Cortex-associated files). The positions of all markers in the recordings with verified timing are in the [release](#get-the-dataset). The original files are available upon request — contact the author ([apps.ehee@gmail.com](mailto:apps.ehee@gmail.com)).

- **System**: Cortex v7.02.1815 (Motion Analysis Corp.), 14 infrared cameras, 60 Hz
- **Markers**: 37 reflective markers (ISB placement; [Wu et al., 2002](https://doi.org/10.1016/S0021-9290(01)00222-6), [2005](https://doi.org/10.1016/j.jbiomech.2004.05.042))
- **Coordinate system**: Origin at force plate intersection; X = mediolateral, Y = vertical, Z = anterior-posterior (mm)

<p align="center">
  <img src="figures/mocap_marker_placement.png" width="300" alt="Positions of the 37 markers">
</p>

Thirty-seven reflective markers were attached to anatomical landmarks following ISB recommendations. The coordinate origin is defined as the intersection of the four force plates on the ground.

<details>
<summary>Marker names</summary>

| Index | Marker | Index | Marker |
|-------|--------|-------|--------|
| 1 | Forehead | 2/3 | Temple (R/L) |
| 4/5 | Acromion — shoulder points (R/L) | 6 | C7 — spinous process of the 7th cervical vertebra (base of neck) |
| 7 | Suprasternal notch (base of throat) | 8 | T8 — spinous process of the 8th thoracic vertebra (mid-back, below shoulder blades) |
| 9 | Xiphoid process (bottom tip of breastbone) | 10/11 | Lateral epicondyle — outer elbows (R/L) |
| 12/13 | Medial epicondyle — inner elbows (R/L) | 14/15 | Radial styloid — wrists, thumb side (R/L) |
| 16/17 | Ulnar styloid — wrists, pinky side (R/L) | 18/19 | ASIS — anterior superior iliac spine, front of hip bones (R/L) |
| 20/21 | PSIS — posterior superior iliac spine, lower back dimples (R/L) | 22/23 | Patella — kneecaps (R/L) |
| 24/25 | Lateral tibial condyle — outer upper shins (R/L) | 26/27 | Medial tibial condyle — inner upper shins (R/L) |
| 28/29 | Lateral malleolus — outer ankle bones (R/L) | 30/31 | Medial malleolus — inner ankle bones (R/L) |
| 32/33 | Big toe (R/L) | 34/35 | Calcaneus — heels (R/L) |
| 36/37 | Right-side identifiers | | |

</details>

Motion capture was recorded at 60 Hz. Use `data/sync/sync_offsets.csv` to align it with the video. For lifting tasks, participants lifted three box sizes between two adjacent five-level shelves (small/medium) or four-level shelves (large).

| Shelf | Boxes | Height of each level above the floor (m) |
|---|---|---|
| Five-level | Small, medium | 0.14, 0.60, 1.03, 1.44, 1.82 |
| Four-level | Large | 0.20, 0.73, 1.26, 1.82 |

### 2. Vision-Based 3D Pose (`.txt`)

BlazePose 3D keypoint data of all annotated views, covering all 5 cameras (1.85 GB zipped). Download [`pose_data.zip`](https://github.com/s2h22/SyncMMH/releases/latest/download/pose_data.zip).

After downloading, unzip directly into `data/` so the structure looks like:

```
data/
├── raw_poses_3d_normalized.txt
├── raw_poses_3d_world.txt
├── pre_processed_poses_3d_normalized.txt
└── pre_processed_poses_3d_world.txt
```

- **Model**: Google BlazePose (22 keypoints)
- **Cameras**: 5 × GoPro Hero8 Black, 1920×1080, 59.94 Hz. All views are combined into each file; which camera a block of frames came from is encoded in that block's trial identifier (see [File Naming Convention](#file-naming-convention))
- **Per row**: 66 values = 22 keypoints × 3 (X, Y, Z)
- **Shape after loading**: `(n_frames, 22, 3)`
- **Coordinate system**: Origin at hip midpoint; X = mediolateral, Y = vertical, Z = anterior-posterior (m for `_world`, image-space for `_normalized` — see below)
- **`raw_` vs `pre_processed_`**: `raw_` is the direct BlazePose output; `pre_processed_` has a zero-phase 5th-order Butterworth low-pass filter applied at 3 Hz
- **File structure**: each file is a sequence of blocks — a header line `<camera>-<subject>-<task parameters>-<filename>.MP4;<activity class>` (`activity class`: `0`=push, `1`=pull, `3`=stand, `4`=walk, `5`=lift, `6`=carry — note this header line omits the `push_`/`lift_`/etc. activity prefix that `data/metadata.txt` identifiers have; the numeric class is the only activity marker here) followed by one line per tracked frame, `<frame_index>;<66 comma-separated values>` (66 = 22 keypoints × 3 X/Y/Z coordinates, see below). A blank line separates blocks; lifting/carrying recordings contain multiple blocks per file (one per trial), matching the multi-trial identifiers described in [File Naming Convention](#file-naming-convention)

<p align="center">
  <img src="figures/blazepose_keypoints.png" width="240" alt="The 22 BlazePose keypoints">
</p>

Twenty-two key body joints were extracted per frame using Google BlazePose. The coordinate origin (red dot) is defined as the midpoint between the hips. The numbers in the figure start at 1, and the indices in the table and the files start at 0.

<details>
<summary>Keypoint names</summary>

| Index | Joint | Index | Joint |
|---|---|---|---|
| 0 | L shoulder | 1 | R shoulder |
| 2 | L elbow | 3 | R elbow |
| 4 | L wrist | 5 | R wrist |
| 6 | L pinky knuckle | 7 | R pinky knuckle |
| 8 | L index knuckle | 9 | R index knuckle |
| 10 | L thumb knuckle | 11 | R thumb knuckle |
| 12 | L hip | 13 | R hip |
| 14 | L knee | 15 | R knee |
| 16 | L ankle | 17 | R ankle |
| 18 | L heel | 19 | R heel |
| 20 | L index toe | 21 | R index toe |

</details>

**Normalized vs. World coordinates**

BlazePose, via [MediaPipe's PoseLandmarker](https://developers.google.com/edge/mediapipe/solutions/vision/pose_landmarker/python), outputs two parallel sets of landmarks per frame, and this dataset keeps both as separate files:

- **Normalized** (`pose_landmarks`; `*_normalized.txt`) — `x`/`y` are scaled to `[0, 1]` by image width/height, i.e. image-space, not metric. `z` is depth relative to the hip midpoint, on roughly the same scale as `x`.
- **World** (`pose_world_landmarks`; `*_world.txt`) — `x`/`y`/`z` are real-world coordinates in **meters**, independent of image size or camera distance.

Both use the same hip-midpoint origin and 22-keypoint topology above; only the units/scale differ. See the MediaPipe PoseLandmarker link above for the full details on how each is computed.

### Further pose models (`.npz`)

`data/pose_3d/` holds the pose that five models other than BlazePose estimated at the start and end of every lift with verified timing. There is one file per model and participant. Only the participant is included, not other people in the picture.

| Folder | Model | Joints | Frames per 0.2 s window | Frames |
|---|---|---|---|---|
| `nlf` | [Neural Localizer Fields](https://github.com/isarandi/nlf) (`nlf_l_multi_0.3.2.patch6`) | 24 (SMPL) | 3 | 128,523 |
| `sam3d_body` | [SAM 3D Body](https://github.com/facebookresearch/sam-3d-body) (DINOv3-H+, body decoder) | 70 (MHR) | 2 | 85,684 |
| `openpose` | [OpenPose](https://github.com/CMU-Perceptual-Computing-Lab/openpose) body model (COCO), in the [PyTorch conversion](https://github.com/Hzzone/pytorch-openpose) | 17 (COCO), image positions | 3 | 129,342 |
| `hrnet` | [HRNet-W48](https://github.com/leoxiaobin/deep-high-resolution-net.pytorch) (COCO, 384 × 288) | 17 (COCO), image positions | 3 | 129,342 |
| `vitpose` | [ViTPose+ huge](https://huggingface.co/usyd-community/vitpose-plus-huge) (COCO head) | 17 (COCO), image positions | 3 | 129,342 |

| Array | Meaning |
|---|---|
| `joints` | Position in meters, `(n_frames, n_joints, 3)`, camera coordinates (x right, y down, z away from the camera); `NaN` where nothing was found |
| `joint_names` | Name of every joint |
| `frame` | Video frame index, the same index as in the BlazePose files |
| `video_index` | Row of `camera`, `task_parameters`, `video`, and `up` that the frame belongs to |
| `camera`, `task_parameters`, `video` | Identifiers as in [File Naming Convention](#file-naming-convention) |
| `up` | Vertical direction in camera coordinates, from the camera calibration |

```python
import numpy as np
z = np.load("data/pose_3d/sam3d_body/s25.npz")
names = list(z["joint_names"])
wrists = z["joints"][:, [names.index("left_wrist"), names.index("right_wrist")]].mean(1)
ankles = z["joints"][:, [names.index("left_ankle"), names.index("right_ankle")]].mean(1)
up = z["up"][z["video_index"]]
wrist_above_ankle_m = ((wrists - ankles) * up).sum(1)
```

The files of `openpose`, `hrnet`, and `vitpose` contain these arrays in addition to `camera`, `task_parameters`, `video`, and `up`:

| Array | Meaning |
|---|---|
| `keypoints` | `(n_frames, 17, 3)`: x and y in pixels of the undistorted image (focal length 620 pixels, center 960, 540), and the score of the model |
| `frame`, `video_index` | Video frame index and row of `video` for every entry of `keypoints` |
| `joints` | `(m, 17, 3)`: the same pose in 3D from [VideoPose3D](https://github.com/facebookresearch/VideoPose3D) (243 frames), in meters relative to the pelvis, camera axes. Available for the lifts used in the comparison of models |
| `joints_frame`, `joints_video_index`, `joints_lift_start` | Frame, row of `video`, and first frame of the lift for every entry of `joints` |
| `keypoint_names`, `joint_names` | Names of the 17 COCO keypoints and of the 17 Human3.6M joints |

The finger joints of SAM 3D Body come from the body decoder without hand refinement and were not evaluated. Compared with motion capture, trunk inclination is estimated reliably by all five models. From one camera, NLF and SAM 3D Body place the hands most accurately, and OpenPose, HRNet, and ViTPose with VideoPose3D give the lowest errors in shoulder and elbow angles. Models and markers define the shoulder and elbow differently, which adds a constant offset.

### 3. Metadata (`data/metadata.txt`)
- Trial identifiers encoding activity, camera, subject, and task parameters
- Start/end frame indices for each trial (1-based)

## Disclaimer

Both the motion capture and pose data have gone through quality checks, but some incorrect values may still remain — please use the data with appropriate discretion. The author will continue identifying and fixing such issues, and will keep this dataset updated accordingly.

## Citation

A paper describing the dataset and how far video-based pose can be trusted in lifting assessment is in preparation. Until it is published, please cite this repository:

```bibtex
@misc{jung2026syncmmh,
  title  = {SyncMMH: Synchronized motion capture and video-based pose for manual material handling},
  author = {Jung, Sehee},
  year   = {2026},
  url    = {https://github.com/s2h22/SyncMMH}
}
```

## License

This dataset is released under the [Creative Commons Attribution 4.0 International (CC BY 4.0)](LICENSE) license, except for the pose in `data/pose_3d/` and in the `pose_*.zip` files of the same models in the release:

- `data/pose_3d/sam3d_body/` was made with SAM Materials and is shared under the [SAM License](data/pose_3d/sam3d_body/LICENSE).
- `data/pose_3d/openpose/`, `hrnet/`, and `vitpose/`: OpenPose is licensed for noncommercial research use, and VideoPose3D, which produced `joints` in all three folders, under CC BY-NC 4.0. Use these files for noncommercial purposes only.
- `data/pose_3d/nlf/` was made with NLF models that their authors provide for noncommercial research use. Use it for the same purpose only.
- The columns of these five models in `data/lift_kinematics.csv.gz` follow the terms of the model that produced them.
