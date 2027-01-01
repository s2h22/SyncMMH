# SyncMMH

Synchronized motion capture and video-based pose for manual lifting and carrying.

24 people (12 women, 12 men) lift and carry boxes between shelves. Motion capture and the pose of six models from up to five cameras share one time axis.

| | |
|---|---|
| Trials | 6,247 (5,812 lifts, 435 carries) in 209 recordings |
| Camera views | 25,592 (15.1 hours) |
| Pose models | BlazePose, OpenPose, HRNet, ViTPose (2D and 3D), NLF, SAM 3D Body (3D) |
| Pose frames | 1,085,019 per model: whole trials at 20 Hz, the same frames for every model |
| Motion capture | 37 markers and 16 joint centers at 60 Hz |
| Timing difference on held-out lifts | median 0.44 frame, 95th percentile 2.1 frames (60 Hz) |

[Gallery](#gallery) · [Download](#download) · [Use](#use) · [Recordings](#recordings) · [Synchronization](#synchronization) · [To do](#to-do) · [Data format](data/README.md) · [License](#license)

## Gallery

<p align="center">
  <img src="visualization/lift_models.gif" width="860" alt="Motion capture in 3D, and motion capture with each of the six pose models in the image of one camera">
</p>

Three lifts of one participant. Only skeletons are shown because videos would identify the participants.

## Download

| File | Content |
|---|---|
| [`data/metadata.xlsx`](data/metadata.xlsx) | Trials, participants, boxes, shelves |
| [`mocap.zip`](https://github.com/s2h22/SyncMMH/releases/download/v2.1/mocap.zip) | Motion capture and camera parameters |
| [`pose_blazepose_2d.zip`](https://github.com/s2h22/SyncMMH/releases/download/v2.1/pose_blazepose_2d.zip), [`pose_blazepose_3d.zip`](https://github.com/s2h22/SyncMMH/releases/download/v2.1/pose_blazepose_3d.zip) | BlazePose, 33 landmarks |
| [`pose_openpose_2d.zip`](https://github.com/s2h22/SyncMMH/releases/download/v2.1/pose_openpose_2d.zip), [`pose_openpose_3d.zip`](https://github.com/s2h22/SyncMMH/releases/download/v2.1/pose_openpose_3d.zip) | OpenPose, 17 keypoints |
| [`pose_hrnet_2d.zip`](https://github.com/s2h22/SyncMMH/releases/download/v2.1/pose_hrnet_2d.zip), [`pose_hrnet_3d.zip`](https://github.com/s2h22/SyncMMH/releases/download/v2.1/pose_hrnet_3d.zip) | HRNet, 17 keypoints |
| [`pose_vitpose_2d.zip`](https://github.com/s2h22/SyncMMH/releases/download/v2.1/pose_vitpose_2d.zip), [`pose_vitpose_3d.zip`](https://github.com/s2h22/SyncMMH/releases/download/v2.1/pose_vitpose_3d.zip) | ViTPose, 17 keypoints |
| [`pose_nlf_3d.zip`](https://github.com/s2h22/SyncMMH/releases/download/v2.1/pose_nlf_3d.zip) | NLF, 24 joints |
| [`pose_sam3d_body_3d.zip`](https://github.com/s2h22/SyncMMH/releases/download/v2.1/pose_sam3d_body_3d.zip) | SAM 3D Body, 70 joints |

Each pose zip is used with `mocap.zip`. Videos and the original recording files are not distributed because participants can be identified. Every release passes the checks in [`scripts/analysis/63_validate.py`](scripts/analysis/63_validate.py).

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

`scripts/load_recording.py` does the same for every model: `Recording("data", "s02_lift_01").aligned("nlf", "c1")` returns motion capture and pose for the 12 joints all models share. `scripts/dataset_summary.py` prints the counts.

All files, columns, and arrays: [data/README.md](data/README.md).

## Recordings

<p align="center">
  <img src="figures/dataset_overview.png" width="760" alt="Lifts and carries by box, camera views, and hand height at the start and end">
</p>

Five GoPro Hero8 Black cameras (1920×1080, 59.94 Hz) and 14 infrared cameras (Cortex, Motion Analysis Corp., 60 Hz). Camera 5 is available for participants 14 to 25.

<p align="center">
  <img src="figures/experimental_layout.png" width="420" alt="Camera and shelf layout seen from above">
</p>

The Institutional Review Board of North Carolina State University approved the protocol (no. 24910, 19 August 2022), and all participants gave written informed consent, including consent for data release.

## Synchronization

```
mocap_sample = offset_frames + rate * video_frame      # both indices start at 0
```

Offsets were estimated from the movement of the participant and every video was graded: 646 videos are tier A, 78 tier B, and 116 tier S ([criteria](data/README.md#synchronization)).

## To do

- [x] Pose at 10 Hz (version 2.0)
- [x] 20 Hz (version 2.1)
- [ ] 30 Hz
- [ ] 60 Hz, every video frame
- [ ] Pushing, pulling, walking, and standing from the same sessions

## License

[CC BY 4.0](LICENSE), except for the pose files (`pose_*.zip`):

| Model | Terms |
|---|---|
| SAM 3D Body | [SAM License](data/LICENSE_SAM) |
| OpenPose (2D and 3D); 3D of BlazePose, HRNet, ViTPose | Noncommercial use only (OpenPose license; VideoPose3D is CC BY-NC 4.0) |
| NLF | Noncommercial research use only |
