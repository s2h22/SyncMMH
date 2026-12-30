# Data format

[Recordings](#recordings) · [Tables](#tables) · [Pose of five further models](#pose-of-five-further-models-pose_3d) · [Markers](#markers) · [BlazePose text files](#blazepose-text-files) · [Known issues](#known-issues)

```
data/
├── motions.csv, views.csv, recordings.csv, lift_kinematics.csv.gz
├── sync/sync_offsets.csv, sync/label_corrections.csv
├── sample/s03_push_01.npz
├── pose_3d/<model>/s02.npz ...               pose of five further models
├── metadata.txt                              original annotation
├── recordings/s02/s02_lift_01.npz ...        BlazePose and motion capture (s02.zip to s25.zip)
└── recordings/s02/s02_lift_01_nlf.npz ...    one further model and motion capture (pose_*.zip)
```

Frame and sample numbers start at 0, except in `metadata.txt` (from 1).

## Recordings

### BlazePose and motion capture (`s02_lift_01.npz`)

| Array | Meaning |
|---|---|
| `markers` | `(n_samples, 37, 3)`: marker positions in meters at 60 Hz, `NaN` where a marker was hidden. X is mediolateral, Y up, Z along the walkway |
| `joints` | `(n_samples, 16, 3)`: joint positions derived from the markers, as used in the analysis. Elbows, wrists, knees, and ankles are midpoints of the medial and lateral markers, hips come from a regression on the pelvis markers (Harrington et al., 2007), and shoulders, heels, and toes are single markers. Gaps are filled only when short (0.2 s, or 1 s when the other marker of a pair is visible) |
| `c1_frame` | Video frame index (from 0) of every pose from camera 1. The same arrays exist for each camera with verified timing |
| `c1_mocap_sample` | The motion capture sample (fractional, from 0) at the instant of that frame |
| `c1_world`, `c1_image` | `(n_frames, 22, 3)`: unfiltered BlazePose result, in meters with the origin at the hips, and in image coordinates from 0 to 1 |
| `c1_camera` | Camera parameters for `project` in `scripts/analysis/synclib.py` (not available for walking) |
| `c1_vitpose_frame`, `c1_vitpose_mocap_sample`, `c1_vitpose_image` | Only for views aligned with ViTPose: frame, motion capture sample, and `(n_frames, 17, 3)` image coordinates from 0 to 1 with the score, on every second frame (every sixth in lifts). Names are in `vitpose_keypoint_names` |
| `marker_names`, `joint_names`, `keypoint_names` | Names of the 37 markers, 16 joints, and 22 BlazePose keypoints |

Video frames without a pose are left out, so check `c1_frame` for gaps.

### Further models and motion capture (`_nlf.npz`, `_sam3d_body.npz`, `_openpose.npz`, `_hrnet.npz`, `_vitpose.npz`)

| Array | Meaning |
|---|---|
| `c1_joints` | `(n_frames, n_joints, 3)`: pose of the model in meters, in camera axes |
| `c1_mocap` | `(n_frames, 16, 3)`: motion capture joints at the same instants, in meters, in the axes of the laboratory |
| `c1_frame`, `c1_mocap_sample` | Video frame index and motion capture sample of every row |
| `c1_up` | Vertical direction in camera axes |
| `c1_keypoints`, `c1_keypoints_mocap`, `c1_keypoints_frame`, `c1_keypoints_mocap_sample` | OpenPose, HRNet, and ViTPose only: image positions and score of the model, with their own motion capture and time |
| `joint_names`, `mocap_joint_names`, `keypoint_names` | Names of the joints |

Row `i` of `c1_joints` and `c1_mocap` is the same instant.

### Completeness of the motion capture

Share of the samples within the motions in which a joint is present (the lower of the two sides):

| Joint | Lift and carry | Walk | Push | Pull | Stand |
|---|---|---|---|---|---|
| Wrists | 81% | 99% | 91% | 89% | 98% |
| Elbows | 79% | 98% | 96% | 95% | 98% |
| Left shoulder | 52% | 100% | 97% | 99% | 100% |
| Right shoulder | 97% | 100% | 100% | 99% | 100% |
| Hips | 28% | 97% | 67% | 80% | 85% |
| Knees, ankles, heels, toes | 95% | 100% | 98% | 99% | 98% |

## Tables

### `motions.csv`

| Column | Meaning |
|---|---|
| `motion`, `recording`, `participant` | Identifiers. `s02_lift_01_003` is the third motion of recording `s02_lift_01` |
| `activity` | `lift`, `carry`, `walk`, `push`, `pull`, or `stand` |
| `box`, `direction`, `shelves` | Box size, direction of the lift, and adjacent or distant shelves. For walking and the cart, `direction` is toward or away from camera 1 |
| `layout` | Walking only: regular or close-up camera positions |
| `start_sample`, `end_sample`, `duration_s` | Extent in the motion capture (median of the cameras) and duration |
| `start_hand_height_cm`, `end_hand_height_cm` | Lifts and carries: height of the hands above the floor from motion capture, empty where markers were hidden |
| `cameras` | Cameras with verified timing |

### `views.csv`

Video, start and end frame, tier, `offset_frames`, and `rate` for every motion and camera. `aligned_with` names the image keypoints used for the alignment: `BlazePose`, or `ViTPose` for part of tier S, where BlazePose is often poor.

### `recordings.csv`

`marker_names` tells whether the markers were named by hand or automatically, and `missing_markers` is the share of hidden markers. `original_name` is the name of the original motion capture file; it equals `mocap_recording` in `sync/sync_offsets.csv`, which links the two tables.

### `lift_kinematics.csv.gz`

| Column | Meaning |
|---|---|
| `motion`, `camera`, `event` | Match `motions.csv` and `views.csv` |
| `seen_from` | Side of the body that the camera saw (`front`, `side`, or `back`), from motion capture |
| `mocap_*` | Motion capture |
| `<model>_one_*` | Pose model with this camera only: `blazepose`, `openpose`, `hrnet`, `vitpose`, `nlf`, or `sam3d_body` |
| `<model>_several_*` | The same model triangulated from all cameras with verified timing |

Each method has `trunk_deg`, `shoulder_deg`, `elbow_deg`, `knee_deg`, `height_cm`, and `reach_cm`. Values are empty where markers were hidden or the model gave no result.

### `sync/sync_offsets.csv`

| Column | Meaning |
|---|---|
| `tier` | `A`, `B`, `S`, or `not verified` ([criteria](../README.md#synchronization)) |
| `aligned_with` | Image keypoints used for the alignment: `BlazePose`, or `ViTPose` for part of tier S |
| `confirmed_by` | Second method of tier S, where a camera fitted to that recording alone gives an error below 10 px and the offset lies within 3 frames of this independent estimate: `sound`, or `3D pose` (joint distances from NLF, no camera model; not used for standing, which moves too little). Views aligned with ViTPose and confirmed by sound also pass the checks of tier B |
| `reprojection_error_px` | Median distance between projected motion capture joints and video keypoints |
| `held_out_difference_frames` | Offset difference between the segments used for alignment and the segments left out (empty for walking and tier S) |
| `arm_leg_difference_frames` | Offset difference when only the arms or only the legs are used (empty for tier S) |

## Pose of five further models (`pose_3d/`)

The same poses as in the `pose_*.zip` files, without motion capture: the first and last 0.2 s of every lift and carry, one file per model and participant.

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
| `camera`, `task_parameters`, `video` | Identifiers as in [Identifiers](#identifiers-and-metadatatxt) |
| `up` | Vertical direction in camera coordinates, from the camera calibration |

To find the time of a frame, match `camera`, `task_parameters`, and `video` with `views.csv` and use `offset_frames + rate * frame`.

OpenPose, HRNet, and ViTPose have these arrays instead of `joints`, `frame`, and `video_index` above:

| Array | Meaning |
|---|---|
| `keypoints` | `(n_frames, 17, 3)`: x and y in pixels of the undistorted image (focal length 620 pixels, center 960, 540), and the score of the model |
| `frame`, `video_index` | Video frame index and row of `video` for every entry of `keypoints` |
| `joints` | `(m, 17, 3)`: the same pose in 3D from [VideoPose3D](https://github.com/facebookresearch/VideoPose3D) (243 frames), in meters relative to the pelvis, camera axes. Available for the lifts used in the comparison of models |
| `joints_frame`, `joints_video_index`, `joints_lift_start` | Frame, row of `video`, and first frame of the lift for every entry of `joints` |
| `keypoint_names`, `joint_names` | Names of the 17 COCO keypoints and of the 17 Human3.6M joints |

The finger joints of SAM 3D Body were not evaluated.

## Markers

Thirty-seven reflective markers were placed on anatomical landmarks after the recommendations of the International Society of Biomechanics ([Wu et al., 2002](https://doi.org/10.1016/S0021-9290(01)00222-6), [2005](https://doi.org/10.1016/j.jbiomech.2004.05.042)). The origin is the intersection of the force plates.

<p align="center">
  <img src="../figures/mocap_marker_placement.png" width="300" alt="Positions of the 37 markers">
</p>

<details>
<summary>Marker names</summary>

| Index | Marker | Index | Marker |
|-------|--------|-------|--------|
| 1 | Forehead | 2/3 | Temple (R/L) |
| 4/5 | Acromion, shoulder points (R/L) | 6 | C7, spinous process of the 7th cervical vertebra (base of neck) |
| 7 | Suprasternal notch (base of throat) | 8 | T8, spinous process of the 8th thoracic vertebra (mid-back, below shoulder blades) |
| 9 | Xiphoid process (bottom tip of breastbone) | 10/11 | Lateral epicondyle, outer elbows (R/L) |
| 12/13 | Medial epicondyle, inner elbows (R/L) | 14/15 | Radial styloid, wrists, thumb side (R/L) |
| 16/17 | Ulnar styloid, wrists, pinky side (R/L) | 18/19 | ASIS, anterior superior iliac spine, front of hip bones (R/L) |
| 20/21 | PSIS, posterior superior iliac spine, lower back dimples (R/L) | 22/23 | Patella, kneecaps (R/L) |
| 24/25 | Lateral tibial condyle, outer upper shins (R/L) | 26/27 | Medial tibial condyle, inner upper shins (R/L) |
| 28/29 | Lateral malleolus, outer ankle bones (R/L) | 30/31 | Medial malleolus, inner ankle bones (R/L) |
| 32/33 | Big toe (R/L) | 34/35 | Calcaneus, heels (R/L) |
| 36/37 | Right-side identifiers | | |

</details>

Height of the shelves above the floor:

| Shelf | Boxes | Height of each level above the floor (m) |
|---|---|---|
| Five-level | Small, medium | 0.14, 0.60, 1.03, 1.44, 1.82 |
| Four-level | Large | 0.20, 0.73, 1.26, 1.82 |

## BlazePose text files

[`pose_data.zip`](https://github.com/s2h22/SyncMMH/releases/latest/download/pose_data.zip) (1.85 GB) holds the BlazePose output of all 34,875 annotated views, including those without verified timing. Most users do not need it.

| File | Content |
|---|---|
| `raw_poses_3d_world.txt` | Meters, origin at the middle of the hips |
| `raw_poses_3d_normalized.txt` | Image coordinates from 0 to 1, depth relative to the hips |
| `pre_processed_poses_3d_*.txt` | The same after a zero-phase 5th-order Butterworth low-pass filter at 3 Hz |

Blocks are separated by a blank line. The first line is `<camera>-<subject>-<task parameters>-<video>.MP4;<class>` (0 push, 1 pull, 3 stand, 4 walk, 5 lift, 6 carry). Every further line is `<frame>;<66 values>`: x, y, and z of 22 keypoints.

<p align="center">
  <img src="../figures/blazepose_keypoints.png" width="240" alt="The 22 BlazePose keypoints">
</p>

The numbers in the figure start at 1, those in the table at 0.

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

### Identifiers and `metadata.txt`

`metadata.txt` lists every annotated video as `[activity]_[camera]-[subject]-[task parameters]-[video]`, followed by one line with the start and end frame (from 1) per motion. Example: `lift_c1-s2-sr2laf-GH010119`.

| Activity | Tag structure | Values |
|---|---|---|
| Push / Pull | `[relation]` | `gc` (getting close) or `gf` (getting far): direction relative to camera `c1`, which stands at the end of the path |
| Stand | `na` | No task parameters apply; the tag is fixed as non-applicable |
| Walk | `[relation][view]` | `relation`: `gc`/`gf` as above. `view`: `cv` (close-up view, cameras repositioned 2 m from the path center for the second half of the walking trials) or `rv` (regular view, default camera positions) |
| Lift / Carry | `[size][direction][location][state]` | `size`: `s` (small), `m` (medium), `l` (large). `direction`: `r2l` (right-to-left) or `l2r` (left-to-right). `location`: `a` (adjacent shelves) or `d` (distant shelves). `state`: `f` (fixed cameras) or `m` (moving cameras) |

## Known issues

- Videos were recorded in GoPro SuperView, which stretches the image sideways. A pinhole or radial lens model does not fit. Use `project` in [`synclib.py`](../scripts/analysis/synclib.py).
- Cameras were moved between some box sizes and shelf layouts, so each combination has its own camera position.
- Fourteen videos have a wrong label in `metadata.txt` and the pose text files. `sync/label_corrections.csv` lists the correct ones, which all tables already use.
- The BlazePose text files cover about 79% of the annotated frames.
- For eight lifts of camera 1, `metadata.txt` differs from `views.csv` by 1 to 8 frames. Use `views.csv`.
- One camera unit recorded sound about 4 frames apart from its images in part of the sessions.
