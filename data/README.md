# Data

> In preparation: `metadata.xlsx` holds the sheets `participants`, `boxes`, and `shelves` so far; the sheet `trials`, the motion capture, and the pose files follow with the release.

SyncMMH holds lifts and carries. Every trial is one lift or carry of a box between two shelves.

```
metadata.xlsx   one workbook: sheets trials (one row per trial and camera), participants, boxes, shelves
mocap/s02/s02_lift_01.npz                 motion capture of one recording, 60 Hz
pose/<model>/2d/s02/s02_lift_01.npz       image positions of one model
pose/<model>/3d/s02/s02_lift_01.npz       three-dimensional joints of one model
```

A recording is one motion capture take with about ten trials. Motion capture and pose files of a recording share its name. The models are `blazepose`, `openpose`, `hrnet`, `vitpose`, `nlf`, and `sam3d_body`. NLF and SAM 3D Body return three-dimensional joints only and have no `2d` folder.

## metadata.xlsx

One workbook with four sheets. A value is stored in one sheet only: `trials` refers to the others by `participant`, `box`, and shelf level.

### Sheet `trials`: one row per trial and camera

| Column | Meaning |
|---|---|
| `trial` | Name of the lift or carry, e.g. `s02_lift_01_003` |
| `participant`, `box` | Keys of the sheets `participants` and `boxes` |
| `activity` | `lift` (shelves next to each other) or `carry` (shelves apart, a few steps in between) |
| `direction`, `shelves` | Direction of the transfer, and `adjacent` or `distant` shelves |
| `shelf_level_origin`, `shelf_level_destination` | Shelf level where the trial starts and ends (1 is the lowest). Estimated from the hand height; empty where the hands were not captured |
| `duration_s` | Duration of the trial |
| `H_origin_cm`, `V_origin_cm`, `A_origin_deg`, `H_destination_cm`, `V_destination_cm`, `A_destination_deg`, `D_cm` | Variables of the revised NIOSH lifting equation from motion capture: horizontal reach, hand height, asymmetry angle at the first and last 0.2 s, and vertical travel |
| `RWL_origin_kg`, `RWL_destination_kg` | Recommended weight limit with frequency and coupling multipliers of 1; 0 when a variable is outside the limits of the equation |
| `recording`, `mocap_file` | Recording of the trial and its motion capture file |
| `mocap_start_sample`, `mocap_end_sample` | Trial in motion capture samples (from 0, 60 Hz) |
| `mocap_joints_present` | Share of the 16 joint centers captured during the trial |
| `camera`, `video` | Camera (`c1` to `c5`) and number of the original video |
| `start_frame`, `end_frame` | Trial in video frames (from 0, 59.94 Hz) |
| `offset_frames`, `rate` | Synchronization: `mocap_sample = offset_frames + rate × video_frame` |
| `tier`, `aligned_with`, `confirmed_by` | Quality of the synchronization |
| `pose_frames` | Video frames of the trial with a pose |
| `<model>_2d_frames`, `<model>_3d_frames` | Frames in which that model returned a result |

The lifting equation variables are empty when the wrists or feet were hidden from the motion capture cameras.

### Sheet `participants`

`participant`, `sex`, `age_years`, `height_cm`, `body_mass_kg`, `in_dataset`, `note`. Participant `s01` was a pilot session to rehearse the data collection and has no data.

### Sheet `boxes`

`box` (`small`, `medium`, `large`), `box_length_cm`, `box_width_cm`, `box_height_cm`, `shelf_unit`, `mass`, `handles`, `coupling`, `CM`.
The boxes were empty and were not weighed (below 1 kg), so no lifting index is given: divide the load of interest by the recommended weight limit. Every box had cut-out handholds wide enough for the hand, which is good coupling (`CM` = 1).

### Sheet `shelves`

`shelf_unit`, `level`, `surface_height_cm`: height of each shelf surface above the floor. Small and medium boxes were moved on the unit with five levels, large boxes on the unit with four.

## Matching pose and motion capture

- **Files.** A pose file and the motion capture file of the same recording share their name: `pose/nlf/3d/s02/s02_lift_01.npz` belongs to `mocap/s02/s02_lift_01.npz`. `mocap.zip` and the zip of one model are enough.
- **Time.** Every pose file stores, for each video frame, the motion capture sample of that instant (`c1_mocap_sample` for camera 1). It equals `offset_frames + rate × frame` of the sheet `trials` and is fractional, so interpolate between two samples.
- **Frames.** Within one camera all six models have the same frame list (`c1_frame`): whole trials, every sixth video frame (10 Hz). Rows of different models therefore refer to the same instants.
- **Gaps.** A frame without a result of a model is NaN in its file. The columns `<model>_2d_frames` and `<model>_3d_frames` of `trials` count the frames with a result.
- **Trials.** A row of `trials` gives the trial in both time axes: `start_frame` to `end_frame` in the video and `mocap_start_sample` to `mocap_end_sample` in the motion capture.

```python
import numpy as np
m = np.load("mocap/s02/s02_lift_01.npz")
p = np.load("pose/nlf/3d/s02/s02_lift_01.npz")
t = p["c1_mocap_sample"]                                    # one fractional sample per frame
i = np.clip(np.floor(t).astype(int), 0, len(m["joints"]) - 2)
w = (t - i)[:, None, None]
mocap = (1 - w) * m["joints"][i] + w * m["joints"][i + 1]   # (n_frames, 16, 3) at the instants of p["c1_joints"]
```

The motion capture is in room coordinates and the 3D pose in camera coordinates: `c1_camera` in the motion capture file moves one into the other (`x_camera = R x + t`).

## Synchronization

`mocap_sample = offset_frames + rate × video_frame`, both counted from 0. Each offset was estimated from the movement of the participant: motion capture joints projected into the image were matched to the joints seen in the video. Every video was then graded (`tier` in the sheet `trials`).

| Tier | Videos | Reprojection error | Held-out difference | Arm and leg difference |
|---|---|---|---|---|
| A | 646 | < 10 px | ≤ 1 frame | ≤ 3 frames |
| B | 78 | < 10 px | ≤ 3 frames | ≤ 6 frames |
| S | 116 | failed a check above, confirmed by a second method | | |

- **Held-out difference**: offset difference between the lifts used for the alignment and the lifts left out.
- **Arm and leg difference**: offset difference when only the arms or only the legs are used.
- **Tier S**: a camera fitted to that recording alone gives an error below 10 px, and the offset lies within 3 frames of a second, independent estimate (`confirmed_by`). **Sound** gives the time between cameras, so a verified camera predicts the offset of the others. **3D pose** is used where no sound estimate exists: joint distances of NLF matched to motion capture give an offset without a camera model; on all 60 verified views tested it was within 3 frames.
- `aligned_with` names the image keypoints used for the alignment: BlazePose, or ViTPose for part of tier S.

For lifts in tiers A and B, the time between cameras measured from sound differed from the offsets by a median of 1.1 frames (872 camera pairs). The paper analyzes tiers A and B; 188 trials have tier S views only.

## Motion capture files

| Array | Content |
|---|---|
| `markers` | `(n_samples, 37, 3)` marker positions in meters. X sideways, Y up, Z along the shelves. NaN where a marker was not captured |
| `joints` | `(n_samples, 16, 3)` joint centers computed from the markers |
| `marker_names`, `joint_names` | Names of the 37 markers and 16 joints |
| `c1_camera` | Position and lens of each synchronized camera: focal length, image center (2), distortion (2), rotation vector (3), translation (3). `x_camera = R x + t` |

## Pose files

All models were run on the same video frames, every sixth frame (10 Hz), and on the same person. Arrays of one camera start with its name.

| Array | Content |
|---|---|
| `c1_frame` | Video frame numbers, from 0 |
| `c1_mocap_sample` | Motion capture sample at the instant of each frame (fractional) |
| `c1_keypoints` (2d) | `(n_frames, n_keypoints, 3)`: x, y, and score. Pixels of the undistorted image: a pinhole image of 1920 × 1080 pixels with a focal length of 620 pixels and its center at (960, 540) |
| `c1_joints` (3d) | `(n_frames, n_joints, 3)` in meters, camera axes: x right, y down, z forward |
| `keypoint_names`, `joint_names` | Names, in the order of the arrays |

NaN marks frames without a result of that model. Scores are on the scale of each model and cannot be compared between models.

| Model | 2d | 3d |
|---|---|---|
| BlazePose | 33 landmarks; the score is the visibility | 17 joints from VideoPose3D, relative to the pelvis. `c1_joints_blazepose` holds the model's own 33 world landmarks |
| OpenPose, HRNet, ViTPose | 17 COCO keypoints | 17 joints from VideoPose3D, relative to the pelvis |
| NLF | none | 24 SMPL joints, absolute position; `c1_uncertainty` per joint |
| SAM 3D Body | none | 70 joints (body, feet, hands), absolute position |

VideoPose3D turns a sequence of image positions into three-dimensional joints. For BlazePose its result is closer to the motion capture than the model's own three-dimensional output (95 against 116 mm in 5,624 postures), so it is the default.

### Model versions

Most models come in several sizes. The versions used here:

| Model | Version |
|---|---|
| BlazePose | MediaPipe Pose Landmarker, the largest of its three sizes (`pose_landmarker_heavy`) |
| OpenPose | Body model trained on COCO |
| HRNet | HRNet-W48, input of 384 × 288 pixels |
| ViTPose | ViTPose+ huge (`usyd-community/vitpose-plus-huge`) |
| VideoPose3D | Model trained on Human3.6M for COCO keypoints, 243 frames |
| NLF | Large model (`nlf_l_multi_0.3.2`) |
| SAM 3D Body | DINOv3 ViT-H+ backbone |
