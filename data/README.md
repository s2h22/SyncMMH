# Data

```
metadata.xlsx                          sheets: trials, participants, boxes, shelves
mocap/s02/s02_lift_01.npz              motion capture of one recording, 60 Hz
pose/<model>/2d/s02/s02_lift_01.npz    image keypoints of one model
pose/<model>/3d/s02/s02_lift_01.npz    3D joints of one model
```

A recording is one motion capture take with about ten trials (lifts or carries). Models: `blazepose`, `openpose`, `hrnet`, `vitpose`, `nlf`, `sam3d_body`. NLF and SAM 3D Body give 3D only.

## Matching pose and motion capture

- Pose and motion capture files of a recording have the same name.
- Each pose file gives the motion capture sample of every frame (`c1_mocap_sample` for camera 1). It is fractional: interpolate.
- Within a camera, all models have the same frames (`c1_frame`): whole trials, every third video frame (20 Hz).
- A frame without a result is NaN.

```python
import numpy as np
m = np.load("mocap/s02/s02_lift_01.npz")
p = np.load("pose/nlf/3d/s02/s02_lift_01.npz")
t = p["c1_mocap_sample"]
i = np.clip(np.floor(t).astype(int), 0, len(m["joints"]) - 2)
w = (t - i)[:, None, None]
mocap = (1 - w) * m["joints"][i] + w * m["joints"][i + 1]   # (n_frames, 16, 3) at the instants of p["c1_joints"]
```

Motion capture is in room coordinates, 3D pose in camera coordinates. `c1_camera` converts: `x_camera = R x + t`.

## metadata.xlsx

### `trials`: one row per trial and camera

| Column | Meaning |
|---|---|
| `trial` | Name, e.g. `s02_lift_01_003` |
| `participant`, `box` | Keys of the sheets `participants` and `boxes` |
| `activity` | `lift` (adjacent shelves) or `carry` (distant shelves, a few steps) |
| `direction`, `shelves` | Direction of the transfer; `adjacent` or `distant` |
| `shelf_level_origin`, `shelf_level_destination` | Shelf level at the start and end (1 = lowest), estimated from the hand height |
| `duration_s` | Duration |
| `H_origin_cm`, `V_origin_cm`, `A_origin_deg`, `H_destination_cm`, `V_destination_cm`, `A_destination_deg`, `D_cm` | Revised NIOSH lifting equation variables from motion capture: horizontal reach, hand height, asymmetry angle, vertical travel |
| `RWL_origin_kg`, `RWL_destination_kg` | Recommended weight limit (frequency multiplier 1, fair coupling); 0 outside the limits of the equation |
| `recording`, `mocap_file` | Recording and its motion capture file |
| `mocap_start_sample`, `mocap_end_sample` | Trial in motion capture samples (from 0), one start and end for all cameras. The lifting variables are taken here: select pose frames by `c1_mocap_sample`, not by `start_frame` |
| `mocap_joints_present` | Share of the 16 joints captured during the trial |
| `camera`, `video` | Camera (`c1` to `c5`) and original video number |
| `start_frame`, `end_frame` | Trial in video frames (from 0, 59.94 Hz); annotated frames are a few frames from the trial start (median 2) |
| `frames_from` | Origin of `start_frame` and `end_frame`: `annotation`, or `motion capture` for 242 views whose video annotation lacks the trial. Their frames follow from the motion capture samples of the trial and the timing of the camera |
| `offset_frames`, `rate` | `mocap_sample = offset_frames + rate × video_frame` |
| `tier`, `aligned_with`, `confirmed_by` | Quality of the synchronization (below) |
| `pose_frames` | Frames of the trial with a pose |
| `<model>_2d_frames`, `<model>_3d_frames` | Frames with a result of that model |

Lifting equation variables and shelf levels are empty where wrists or feet were hidden.

### `participants`

`participant`, `sex`, `age_years`, `height_cm`, `body_mass_kg`, `in_dataset`, `note`. `s01` was a pilot session without data.

### `boxes`

`box`, `box_length_cm`, `box_width_cm`, `box_height_cm`, `shelf_unit`, `mass`, `handles`, `coupling`, `CM`. The boxes were empty (below 1 kg, not weighed) and had cut-out handholds. Coupling is rated fair, since the boxes exceed the optimal container size of the equation: the coupling multiplier is 0.95 with the hands below 75 cm and 1.00 from 75 cm. No lifting index is given: divide a load by the recommended weight limit.

### `shelves`

`shelf_unit`, `level`, `surface_height_cm`. Small and medium boxes used the unit with five levels, large boxes the unit with four.

## Motion capture files

| Array | Content |
|---|---|
| `markers` | `(n_samples, 37, 3)`, meters. X sideways, Y up, Z along the shelves. NaN where hidden |
| `joints` | `(n_samples, 16, 3)` joint centers from the markers |
| `marker_names`, `joint_names` | Names |
| `c1_camera` | Camera: focal length, image center (2), distortion (2), rotation vector (3), translation (3) |

## Pose files

Arrays start with the camera name.

| Array | Content |
|---|---|
| `c1_frame` | Video frame numbers, from 0 |
| `c1_mocap_sample` | Motion capture sample of each frame |
| `c1_keypoints` (2d) | `(n_frames, n_keypoints, 3)`: x, y, score. Pixels of the undistorted image (1920 × 1080, focal length 620, center 960, 540) |
| `c1_joints` (3d) | `(n_frames, n_joints, 3)`, meters, camera axes: x right, y down, z forward |
| `keypoint_names`, `joint_names` | Names |

Scores are on the scale of each model and cannot be compared between models.

| Model | 2d | 3d |
|---|---|---|
| BlazePose | 33 landmarks; score = visibility | 17 joints from VideoPose3D, relative to the pelvis |
| OpenPose, HRNet, ViTPose | 17 COCO keypoints | 17 joints from VideoPose3D, relative to the pelvis |
| NLF | none | 24 SMPL joints, absolute; `c1_uncertainty` per joint |
| SAM 3D Body | none | 70 joints (body, feet, hands), absolute |

VideoPose3D turns a sequence of image keypoints into 3D joints. BlazePose's own 3D output is not included: the VideoPose3D joints are closer to motion capture (95 against 116 mm in 5,624 postures).

### Model versions

| Model | Version |
|---|---|
| BlazePose | MediaPipe Pose Landmarker, largest size (`pose_landmarker_heavy`) |
| OpenPose | Body model trained on COCO |
| HRNet | HRNet-W48, 384 × 288 input |
| ViTPose | ViTPose+ huge (`usyd-community/vitpose-plus-huge`) |
| VideoPose3D | Trained on Human3.6M for COCO keypoints, 243 frames |
| NLF | Large model (`nlf_l_multi_0.3.2`) |
| SAM 3D Body | DINOv3 ViT-H+ backbone |

## Synchronization

Each offset was estimated from the movement of the participant: motion capture joints projected into the image were matched to the joints seen in the video. Every video was then graded.

| Tier | Videos | Reprojection error | Held-out difference | Arm and leg difference |
|---|---|---|---|---|
| A | 646 | < 10 px | ≤ 1 frame | ≤ 3 frames |
| B | 78 | < 10 px | ≤ 3 frames | ≤ 6 frames |
| S | 116 | failed a check above, confirmed by a second method within 3 frames | | |

- Held-out difference: offset from the lifts used for the alignment against the lifts left out.
- Arm and leg difference: offset from the arms alone against the legs alone.
- Second method of tier S (`confirmed_by`): sound between cameras, or joint distances of NLF matched to motion capture.
- `aligned_with`: keypoints used for the alignment (BlazePose, or ViTPose for part of tier S).

## Notes

- Boxes and shelves hide markers; hidden joints are NaN (hips present in 28% of the lifting samples). `mocap_joints_present` gives the share per trial.
- The box was not tracked, and forces and muscle activity were not recorded.
