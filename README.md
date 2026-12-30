# SyncMMH

Synchronized motion capture and video-based pose for manual lifting and carrying.

24 people (12 women, 12 men) lift and carry boxes between shelves. Marker-based motion capture and the pose of six models from up to five cameras share one time axis, and one workbook describes every trial, participant, box, and shelf.

| | |
|---|---|
| Trials | 6,247 (5,812 lifts, 435 carries) in 209 recordings |
| Camera views | 25,350 (15.0 hours) |
| Pose models | BlazePose, OpenPose, HRNet, ViTPose (2D and 3D), Neural Localizer Fields (NLF), SAM 3D Body (3D); [versions](data/README.md#model-versions) |
| Pose frames | Whole trials at 10 Hz (every sixth video frame), the same for every model |
| Timing difference on held-out lift segments | median 0.44 frame, 95th percentile 2.1 frames (60 Hz) |

[Gallery](#gallery) · [Download](#download) · [Use](#use) · [Recordings](#recordings) · [Synchronization](#synchronization) · [To do](#to-do) · [Data format](data/README.md) · [Code](scripts/analysis/README.md) · [Citation](#citation) · [License](#license)

## Gallery

<p align="center">
  <img src="visualization/lift_models.gif" width="860" alt="Motion capture in 3D, and motion capture with each of the six pose models in the image of one camera">
</p>

Three lifts of one participant. The pose files hold 10 Hz; the clip interpolates between their samples. Only skeletons are shown because videos would identify the participants.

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

Use every pose zip with `mocap.zip`: files of one recording share their name. Every 2D keypoint has a confidence score.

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

A carry moves the large box between shelves a few steps apart. Box sizes and shelf heights are in [`data/metadata.xlsx`](data/metadata.xlsx).

> **Limits.** Boxes and shelves hide markers, and hidden joints are `NaN`: the hips are present in 28% of the lifting samples, and the lifting equation variables are empty where wrists or feet were hidden. The box was not tracked. Ground reaction forces and muscle activity were not recorded.

## Synchronization

```
mocap_sample = offset_frames + rate * video_frame      # both indices start at 0
```

Each offset was estimated from the movement of the participant: motion capture joints projected into the image were matched to the joints seen in the video. Every video was then checked and graded: 646 videos are tier A, 78 tier B, and 116 tier S, together 94% of all. The [criteria of the tiers](data/README.md#synchronization) are in the data description.

## To do

Version 2.0 is being prepared; files marked in the [download table](#download) follow with the upload. Frame rate of the pose files:

- [x] 10 Hz (version 2.0, being computed)
- [ ] 20 Hz
- [ ] 30 Hz
- [ ] 60 Hz, every frame of the 59.94 Hz videos
- [ ] Other activities of the same sessions (pushing, pulling, walking, standing), synchronized in the same way

Motion capture is at 60 Hz already.

## Citation

A paper is in preparation. Until then, please cite this repository:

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
