# SyncMMH

Synchronized motion capture and video-based pose for manual lifting and carrying.

24 people (12 women, 12 men) lift and carry boxes between shelves. Marker-based motion capture and the pose of six models from up to five cameras share one time axis, and one workbook describes every trial, participant, box, and shelf.

| | |
|---|---|
| Trials | 6,247 (5,812 lifts, 435 carries) in 209 recordings |
| Camera views | 25,350 (15.0 hours) |
| Pose models | BlazePose, OpenPose, HRNet, ViTPose (2D and 3D), Neural Localizer Fields (NLF), SAM 3D Body (3D); [versions](data/README.md#model-versions) |
| Frames | Whole trials at 10 Hz, the same frames for every model |
| Timing difference on held-out lift segments | median 0.44 frame, 95th percentile 2.1 frames (60 Hz) |

> **Status, 30 December 2026.** Version 2.0 is being prepared: the files marked below follow with the upload, and counts may change slightly.

[Download](#download) · [Use](#use) · [Recordings](#recordings) · [Synchronization](#synchronization) · [Data format](data/README.md) · [Code](scripts/analysis/README.md) · [Citation](#citation) · [License](#license)

<p align="center">
  <img src="visualization/lift.gif" width="820" alt="Lifting a box between shelves, seen in 3D and from four cameras">
</p>

Orange is motion capture and blue is BlazePose. Videos would identify the participants, so only skeletons are shown.

<p align="center">
  <img src="visualization/carry.gif" width="560" alt="Carrying a large box between distant shelves">
</p>

## Download

| File | Content | Status |
|---|---|---|
| [`data/metadata.xlsx`](data/metadata.xlsx) | One workbook: trials, participants, boxes, shelves | participants, boxes, and shelves available; trials with the release |
| `mocap.zip` | Motion capture of every recording: 37 markers, 16 joint centers, camera parameters | with the release |
| `pose_blazepose_2d.zip`, `pose_blazepose_3d.zip` | BlazePose: 33 landmarks; 3D from VideoPose3D | being computed |
| `pose_openpose_2d.zip`, `pose_openpose_3d.zip` | OpenPose: 17 keypoints; 3D from VideoPose3D | being computed |
| `pose_hrnet_2d.zip`, `pose_hrnet_3d.zip` | HRNet: 17 keypoints; 3D from VideoPose3D | being computed |
| `pose_vitpose_2d.zip`, `pose_vitpose_3d.zip` | ViTPose: 17 keypoints; 3D from VideoPose3D | being computed |
| `pose_nlf_3d.zip` | NLF: 24 joints with uncertainty | being computed |
| `pose_sam3d_body_3d.zip` | SAM 3D Body: 70 joints | being computed |

Every pose zip is used together with `mocap.zip`: files of one recording share their name, and all models hold the same frames. NLF and SAM 3D Body return 3D joints only. Every 2D keypoint has a confidence score.

Videos and the original recording files are not distributed because participants can be identified in them. The earlier version 1.3 stays under [Releases](https://github.com/s2h22/SyncMMH/releases) until version 2.0 is uploaded.

## Use

Unzip the files in `data/`. Each pose file stores the motion capture sample of every video frame:

```python
import numpy as np
m = np.load("data/mocap/s02/s02_lift_01.npz")
p = np.load("data/pose/nlf/3d/s02/s02_lift_01.npz")
t = p["c1_mocap_sample"]                                    # camera 1: one fractional sample per frame
i = np.clip(np.floor(t).astype(int), 0, len(m["joints"]) - 2)
w = (t - i)[:, None, None]
mocap = (1 - w) * m["joints"][i] + w * m["joints"][i + 1]   # (n_frames, 16, 3) at the instants of p["c1_joints"]
```

[data/README.md](data/README.md) explains every sheet, column, and array, and [how pose and motion capture are matched](data/README.md#matching-pose-and-motion-capture).

## Recordings

<p align="center">
  <img src="figures/dataset_overview.png" width="760" alt="Lifts and carries by box, camera views, and hand height at the start and end">
</p>

Five GoPro Hero8 Black cameras (1920×1080, 59.94 Hz) and 14 infrared cameras (Cortex, Motion Analysis Corp., 60 Hz) recorded the tasks. Camera 5 is available for participants 14 to 25. The Institutional Review Board of North Carolina State University approved the protocol (no. 24910, 19 August 2022), and all participants gave written informed consent, including consent for data release.

<p align="center">
  <img src="figures/experimental_layout.png" width="420" alt="Camera and shelf layout seen from above">
</p>

| Box | Length × width × height (cm) | Shelf unit, surface heights (cm) |
|---|---|---|
| Small | 40.6 × 26.3 × 26.5 | Five levels: 14.1, 59.8, 103.1, 143.8, 182.1 |
| Medium | 45.6 × 36.5 × 31.5 | Five levels |
| Large | 51.2 × 51.0 × 38.9 | Four levels: 19.7, 73.0, 126.4, 182.3 |

The boxes were empty (below 1 kg, not weighed) and had cut-out handholds. A carry moves the large box between shelves a few steps apart.

For every trial the workbook gives the variables of the revised NIOSH lifting equation from motion capture and the recommended weight limit.

> **Limits.** Boxes and shelves hide markers, and hidden joints are `NaN`: the hips are present in 28% of the lifting samples, and the lifting equation variables are empty where wrists or feet were hidden. The box was not tracked. Ground reaction forces and muscle activity were not recorded.

## Synchronization

```
mocap_sample = offset_frames + rate * video_frame      # both indices start at 0
```

Each offset was estimated from the movement of the participant: motion capture joints projected into the image were matched to the joints seen in the video. Every video was then graded.

| Tier | Videos | Reprojection error | Held-out difference | Arm and leg difference |
|---|---|---|---|---|
| A | 646 | < 10 px | ≤ 1 frame | ≤ 3 frames |
| B | 78 | < 10 px | ≤ 3 frames | ≤ 6 frames |
| S | 116 | failed a check above, confirmed by a second method within 3 frames | | |

Together these are 94% of the lift and carry videos. The second method of tier S is one of two:

- **Sound** gives the time between cameras, so a verified camera predicts the offset of the others.
- **3D pose**, where no sound estimate exists. Matching distances between arm and leg joints of NLF and motion capture gives an offset without a camera model.

For lifts in tiers A and B, the time between cameras measured from sound differed from the offsets by a median of 1.1 frames (872 camera pairs). The paper analyzes tiers A and B; 188 trials have tier S views only. The tier of every view is in the sheet `trials`.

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

[CC BY 4.0](LICENSE), except for the pose files (`pose_*.zip`):

| Model | Terms |
|---|---|
| SAM 3D Body | [SAM License](data/LICENSE_SAM) |
| OpenPose (2D and 3D); 3D of BlazePose, HRNet, ViTPose | Noncommercial use only (OpenPose license; VideoPose3D is CC BY-NC 4.0) |
| NLF | Noncommercial research use only |
