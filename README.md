# SyncMMH

Synchronized motion capture and video-based pose for manual material handling.

24 people (12 women, 12 men) lift, carry, push, pull, walk, and stand. Marker-based motion capture and the pose from up to five cameras share one time axis, and a table describes every motion.

| | |
|---|---|
| Motions | 7,204 (6,247 lifts and carries) in 1,166 recordings |
| Camera views | 29,173 (20.9 hours) |
| Pose models | BlazePose, OpenPose, HRNet, ViTPose, Neural Localizer Fields (NLF), SAM 3D Body |
| Timing difference on held-out lift segments | median 0.44 frame, 95th percentile 2.1 frames (60 Hz) |

[Download](#download) · [Use](#use) · [Synchronization](#synchronization) · [Data format](data/README.md) · [Code](scripts/analysis/README.md) · [Citation](#citation) · [License](#license)

<p align="center">
  <img src="visualization/lift.gif" width="820" alt="Lifting a box between shelves, seen in 3D and from four cameras">
</p>

Orange is motion capture and blue is BlazePose. Only skeletons are shown because participants can be identified in the videos.

<details>
<summary>Carry, push, pull, walk, and stand</summary>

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

</details>

## Download

| File | Content | Size |
|---|---|---|
| [`s02.zip` to `s25.zip`](https://github.com/s2h22/SyncMMH/releases/latest) | All motions: motion capture (37 markers, 16 joints) and BlazePose, one file per participant | 1.6 GB |
| [`pose_nlf.zip`](https://github.com/s2h22/SyncMMH/releases/latest/download/pose_nlf.zip) | NLF and motion capture | 47 MB |
| [`pose_sam3d_body.zip`](https://github.com/s2h22/SyncMMH/releases/latest/download/pose_sam3d_body.zip) | SAM 3D Body and motion capture | 70 MB |
| [`pose_openpose.zip`](https://github.com/s2h22/SyncMMH/releases/latest/download/pose_openpose.zip) | OpenPose and motion capture | 50 MB |
| [`pose_hrnet.zip`](https://github.com/s2h22/SyncMMH/releases/latest/download/pose_hrnet.zip) | HRNet and motion capture | 50 MB |
| [`pose_vitpose.zip`](https://github.com/s2h22/SyncMMH/releases/latest/download/pose_vitpose.zip) | ViTPose and motion capture | 50 MB |

Unzip them in `data/`. The five `pose_*.zip` files cover the start and end of lifts and carries. The tables and one sample recording are already in this repository.

Videos are not distributed. The original motion capture files (304 GB) are available on request: [apps.ehee@gmail.com](mailto:apps.ehee@gmail.com).

## Use

Python with `numpy` and `pandas`, from the main folder:

```python
import sys, pandas as pd
sys.path.append("scripts")
from load_recording import Recording

r = Recording("data/sample/s03_push_01.npz")
mocap, pose = r.aligned("c1")       # both (n_frames, 16, 3): the same 16 joints at the same instants

motions = pd.read_csv("data/motions.csv")
low_lifts = motions[(motions.activity == "lift") & (motions.start_hand_height_cm < 75)]
```

Compare the pose models without running them:

```python
k = pd.read_csv("data/lift_kinematics.csv.gz")
values = [c for c in k if c.endswith(("_deg", "_cm"))]
k = k.dropna(subset=values)         # the 4,224 postures available from every method
print((k.nlf_one_height_cm - k.mocap_height_cm).abs().median())     # 5.3 cm
```

| Table | One row per |
|---|---|
| `data/motions.csv` | Motion: activity, box, direction, start, end, hand heights |
| `data/views.csv` | Motion and camera: video frames, time offset |
| `data/recordings.csv` | Motion capture recording |
| `data/lift_kinematics.csv.gz` | Lift, camera, and event: joint angles, hand height, and reach from motion capture and six pose models |
| `data/sync/sync_offsets.csv` | Video: time offset and quality of the synchronization |

All columns and arrays are explained in [data/README.md](data/README.md).

> **Missing values.** Boxes and shelves hide markers during lifting, and hidden joints are `NaN`. The hips are present in 28% of the lifting samples. See the [table of completeness](data/README.md#completeness-of-the-motion-capture).

## Recordings

<p align="center">
  <img src="figures/dataset_overview.png" width="640" alt="Camera views and frames with verified timing, by activity and camera">
</p>

Five GoPro Hero8 Black cameras (1920×1080, 59.94 Hz) and 14 infrared cameras (Cortex, Motion Analysis Corp., 60 Hz) recorded the tasks. Camera 5 is available for participants 14 to 25.

<p align="center">
  <img src="figures/experimental_layout.png" width="420" alt="Camera and shelf layout seen from above">
</p>

## Synchronization

```
mocap_sample = offset_frames + rate * video_frame      # both indices start at 0
```

Each offset was estimated from the movement of the participant: the motion capture joints were projected into the image and matched to the joints seen in the video. Recordings were then checked and graded.

| Tier | Reprojection error | Held-out difference | Arm and leg difference |
|---|---|---|---|
| A | < 10 px | ≤ 1 frame | ≤ 3 frames |
| B | < 10 px | ≤ 3 frames | ≤ 6 frames |

Walking uses the reprojection error and an arm and leg difference of 1 frame (A) or 3 frames (B).

Tier S holds views that failed these checks but were confirmed by a second method: a camera fitted to that recording alone gives an error below 10 px, and its offset lies within 3 frames of an independent estimate (`confirmed_by` in `sync_offsets.csv`):

- **Sound** gives the time between cameras, so a verified camera predicts the offset of the others. Shifted by 8 frames, 2 to 4% as many views passed.
- **3D pose** (v1.3, where no sound estimate exists). Distances between arm and leg joints do not depend on the camera; matching them between NLF and motion capture gives an offset without a camera model. On all 60 verified views tested it was within 3 frames.

Where BlazePose was too poor for the fit, ViTPose keypoints were used (`aligned_with` in `views.csv`). In about half of these views BlazePose is over 20 px off, so their files also hold the ViTPose keypoints. The paper analyzes tiers A and B; 188 lifts and carries have tier S views only.

| Activity | Tier A | Tier B | Tier S | Share of all videos accepted |
|---|---|---|---|---|
| Lift and carry | 646 | 78 | 116 | 94% |
| Push | 450 | 119 | 134 | 84% |
| Pull | 431 | 122 | 117 | 82% |
| Walk | 1,754 | 494 | 17 | 85% |
| Stand | 47 | 65 | 73 | 48% |

For lifts in tiers A and B, the time between cameras measured from sound differed from the offsets by a median of 1.1 frames (872 camera pairs).

## Citation

A paper on the reliability of video-based pose in lifting is in preparation. Until then, please cite this repository:

```bibtex
@misc{jung2026syncmmh,
  title  = {SyncMMH: Synchronized motion capture and video-based pose for manual material handling},
  author = {Jung, Sehee},
  year   = {2026},
  url    = {https://github.com/s2h22/SyncMMH}
}
```

## License

[CC BY 4.0](LICENSE), except for the pose of these models (`data/pose_3d/`, `pose_*.zip`, and their columns in `data/lift_kinematics.csv.gz`):

| Model | Terms |
|---|---|
| SAM 3D Body | [SAM License](data/pose_3d/sam3d_body/LICENSE) |
| OpenPose, HRNet, ViTPose | Noncommercial use only (OpenPose license; VideoPose3D, used for all three, is CC BY-NC 4.0) |
| NLF | Noncommercial research use only |
