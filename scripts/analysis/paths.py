"""Where the data live. Set SYNCMMH_WORK (intermediate results) and SYNCMMH_RAW (videos, .trc files, annotations)."""

import os

WORK = os.path.join(os.environ.get("SYNCMMH_WORK", "work"), "")
RAW = os.path.join(os.environ.get("SYNCMMH_RAW", "raw"), "")
MODELS = os.path.join(os.environ.get("SYNCMMH_MODELS", WORK + "models"), "")  # downloaded model weights
THIRD_PARTY = os.path.join(
    os.environ.get("THIRD_PARTY", "third_party"), ""
)  # hrnet, pytorch-openpose, VideoPose3D (see README)
SAM3D_REPO = os.environ.get("SAM3D_REPO", "third_party/sam-3d-body")  # checkout of facebookresearch/sam-3d-body
FIGURES = os.path.join(os.environ.get("SYNCMMH_FIGURES", WORK + "figures"), "")
