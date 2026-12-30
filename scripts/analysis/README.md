# Analysis code

Code behind the synchronization table, the released pose of five models, and the comparison of lifting kinematics with motion capture.

## Data folders

| Variable | Contents | Default |
|---|---|---|
| `SYNCMMH_RAW` | Videos (`c1`–`c5`), motion capture (`mts`, `mts_trc`), BlazePose text files, annotations | `raw` |
| `SYNCMMH_WORK` | Everything the scripts write | `work` |
| `SYNCMMH_MODELS` | Downloaded model weights | `work/models` |
| `THIRD_PARTY` | Model code: `hrnet/` (`pose_hrnet.py`, and the W48 384 × 288 configuration as `w48.yaml`), `pytorch-openpose/` (`model.py`), `VideoPose3D/` (`model.py`) | `third_party` |
| `SAM3D_REPO` | Checkout of [sam-3d-body](https://github.com/facebookresearch/sam-3d-body) | `third_party/sam-3d-body` |
| `SYNCMMH_FIGURES` | Figures and animations | `work/figures` |

The videos are not public because participants can be identified, and the motion capture is available on request. The steps marked V need the videos. `decisions.py` also reads `work/stature.json` (participant number to body height in cm), which is not in the repository.

## Order of the steps

Run the scripts from this folder.

| Step | Script | Result |
|---|---|---|
| 1 | `01_inventory.py` (V), `02_pose_index.py`, `03_match.py`, `00_camera_mode.py` (V) | Videos paired with motion capture recordings, and the camera settings |
| 2 | `label_stats.py`, `07_label_all.py`; `06_label_validate.py 25 12 10 11` | Marker names for unnamed recordings, and a test against hand labels |
| 3 | `04_calibrate.py 2 3 ... 25`, `08_lens.py`, `11_superview.py`, `12_cameras.py` | Lens model and camera positions from walking. `superview.npy` must not exist before `11`. |
| 4 | `10_sync_group.py`, then `SPLIT=1 10_sync_group.py` | Time offsets; the second run gives lifts one camera position per box size and shelf layout |
| 5 | `21_audio_lift.py` (V), `21b_audio_by_camera.py` (V) | Independent check from sound |
| 5b | `43_sync_rescue.py`, `44_audio_pairs.py` (V), `45_sync_extend.py`, `46_sync_extend_check.py`, `48_sync_keypoints.py` (V), `49_sync_vitpose.py`, `51_sync_nlf_joints.py` (V), `53_sync_3d.py`, `54_sync_3d_accept.py`, `47_sync_table.py ../../data/sync/sync_offsets.csv`; `50_check_export.py ../../data` | Tier S: views that failed the checks of step 4, refitted alone (with BlazePose, then with ViTPose keypoints) and confirmed by sound or by 3D pose; check of the exported files |
| 6 | `14_rnle.py`, `17_nlf_od.py` (V), `19_sam3d.py` (V), `14_rnle.py` again | Joint positions at the origin and destination of every lift. The first run lists the lifts that the pose models process. |
| 6b | `36_kp_models.py` (V), `37_lift3d.py`, `14_rnle.py` again | Image positions from OpenPose, HRNet, and ViTPose, and their 3D version from VideoPose3D. `36` reads `kinematics.parquet` of an earlier run of step 8 to choose the lifts that need 243 frames of context. |
| 7 | `15_decisions.py`, `SAME=1 14_rnle.py`, `25_model_compare.py`, `27_joint_error.py`, `22_numbers.py`, `20_figures.py` | Case study with the revised NIOSH lifting equation, and the numbers on synchronization |
| 8 | `28_kinematics.py`, `29_kinematic_figures.py` | Trunk, shoulder, elbow, and knee angles, hand height, and reach of six pose models against motion capture, each with one camera and triangulated over several cameras, with figures. These are the main results of the paper. |
| 9 | `30_anova.py` | Repeated-measures ANOVA with post hoc tests: effects of model, number of cameras, hand height, and viewing direction on the kinematic error, and of model, number of cameras, and stature on lifting-equation decisions. Needs `pingouin`. |
| 10 | `16_gap_test.py`, `18_render.py`, `26_export_pose.py`, `39_export_dataset.py`, `40_export_models.py`, `42_export_kinematics.py` | Gap-filling test, animations, released pose files, recordings, and the table of lifting kinematics |

To skip the pose models, turn the released pose files back into the working format and continue with the last `14_rnle.py` of step 6:

```bash
python 26_export_pose.py unpack ../../data/pose_3d
```

`09_sync_lift.py` holds functions used by `10_sync_group.py` and can also synchronize single recordings. `synclib.py` has the lens, camera, and timing functions, `label.py` the marker labeling, `decisions.py` the lifting-risk functions, and `od_video.py` the video decoding.

Other switches: `NP` (processes), `ND` (video decoding threads), `LIMIT` (only the first videos), and `FR` (frames per 0.2 s window for SAM 3D Body: 2 in the paper, or 3).

## Requirements

Python 3.11 with `numpy`, `scipy`, `pandas`, `pyarrow`, `matplotlib`, `pillow`, and `av`. Steps 17, 19, 36, and 37 also need `torch`, `torchvision`, a CUDA GPU, and the model weights from [NLF](https://github.com/isarandi/nlf) (`nlf_l_multi_0.3.2.patch6.torchscript`) and [SAM 3D Body](https://github.com/facebookresearch/sam-3d-body) (access must be requested from Meta). Step 36 also needs `transformers` and `pyyaml`, and these weights in `SYNCMMH_MODELS`: `hrnet_w48_384.pth` ([OpenMMLab](https://download.openmmlab.com/mmpose/top_down/hrnet/hrnet_w48_coco_384x288-314c8528_20200708.pth)), `openpose_coco.pth` (`body_pose_model.pth` of the PyTorch conversion), and `videopose3d_coco.bin` (`pretrained_h36m_detectron_coco.bin` of VideoPose3D). The ViTPose weights are downloaded from Hugging Face on first use.
