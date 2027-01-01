# Analysis code

Scripts that synchronized the recordings, ran the pose models, and compared lifting kinematics with motion capture. They need the videos (steps marked V), which are not public.

## Folders

| Variable | Contents | Default |
|---|---|---|
| `SYNCMMH_RAW` | Videos, motion capture, annotations | `raw` |
| `SYNCMMH_WORK` | Everything the scripts write | `work` |
| `SYNCMMH_MODELS` | Model weights | `work/models` |
| `THIRD_PARTY` | Model code: `hrnet/`, `pytorch-openpose/`, `VideoPose3D/` | `third_party` |
| `SAM3D_REPO` | Checkout of [sam-3d-body](https://github.com/facebookresearch/sam-3d-body) | `third_party/sam-3d-body` |
| `SYNCMMH_FIGURES` | Figures and animations | `work/figures` |

## Steps

Run from this folder, in this order.

| Step | Scripts | Result |
|---|---|---|
| 1 | `01` (V), `02`, `03`, `00` (V) | Videos paired with motion capture recordings |
| 2 | `label_stats.py`, `07`, `06` | Marker names for unnamed recordings |
| 3 | `04`, `08`, `11`, `12` | Lens model and camera positions |
| 4 | `10`, then `SPLIT=1 10` | Time offsets |
| 5 | `21` (V), `21b` (V) | Check from sound |
| 6 | `43` to `54` (`44`, `48`, `51`: V), `47` | Tier S |
| 7 | `14`, `17` (V), `19` (V), `36` (V), `37`, `14` | Joint positions of the six pose models |
| 8 | `15`, `SAME=1 14`, `25`, `27`, `22`, `20` | Case study with the revised NIOSH lifting equation |
| 9 | `28`, `29`, `30` | Kinematic comparison with motion capture, figures, ANOVA |
| 10 | `DENSE=1` with `17` (V), `36` (V), `37`, `19` (V); `58` (V), `CONTEXT=1 58` (V), `59`; `60` | Version 2.0 files: every model at 10 Hz, export |
| 11 | `68`; with `DENSE=1 STEP=3 MERGE=1 VIEWS=<table of 68>`: `17` (V), `67`, `KPOUT=kp_dense 36` (V), `CONTEXT=1 58` (V), `19` (V), `KPOUT=kp_dense KP3D=kp3d_dense 37`, `59`; `60`, `69` | Version 2.1 files: 20 Hz, views without an annotation, check of the added views |
| 12 | `63`, `64`, `65`, `66` (V) | Validation of a release, test of the validation with deliberate faults, archives, second model run on random videos |

`synclib.py`: lens, camera, and timing functions. `label.py`: marker labeling. `decisions.py`: lifting-risk functions. `od_video.py`: video decoding. `V2=<data folder>` makes `14` and `28` read the released files. `61`: gallery clip. `MERGE=1` adds the frames a stored result lacks and keeps the stored ones. Switches: `NP` (processes), `ND` (decoding threads), `LIMIT` (first videos only).

## Requirements

Python 3.11 with `numpy`, `scipy`, `pandas`, `pyarrow`, `matplotlib`, `pillow`, `av`, `openpyxl`; `pingouin` for step 9; `mediapipe` for `58`. The pose models need `torch`, `torchvision`, `transformers`, `pyyaml`, a CUDA GPU, and these weights in `SYNCMMH_MODELS`:

| Model | File |
|---|---|
| [NLF](https://github.com/isarandi/nlf) | `nlf_l_multi_0.3.2.patch6.torchscript` |
| [SAM 3D Body](https://github.com/facebookresearch/sam-3d-body) | request access from Meta |
| HRNet | `hrnet_w48_384.pth` ([OpenMMLab](https://download.openmmlab.com/mmpose/top_down/hrnet/hrnet_w48_coco_384x288-314c8528_20200708.pth)) |
| OpenPose | `openpose_coco.pth` (`body_pose_model.pth` of the PyTorch conversion) |
| VideoPose3D | `videopose3d_coco.bin` (`pretrained_h36m_detectron_coco.bin`) |
| ViTPose | downloaded from Hugging Face on first use |
