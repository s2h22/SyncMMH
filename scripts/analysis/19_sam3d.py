"""SAM 3D Body (Meta, DINOv3-H+) at the origin and destination of every lift with verified sync.
Two frames per 0.2 s window by default (FR=3: three). Person boxes come from the NLF run (17_nlf_od.py), so both models see the
same people. Body decoder only. Resumable, one file per video."""

import contextlib
import io
import os
import sys
import time
import numpy as np
import torch
from synclib import W
from od_video import *
from paths import MODELS, SAM3D_REPO

sys.path.insert(0, SAM3D_REPO)
from sam_3d_body import load_sam_3d_body, SAM3DBodyEstimator
from sam_3d_body.data.utils.prepare_batch import prepare_batch
from sam_3d_body.utils import recursive_to

FR = int(os.environ.get("FR", "2"))
jobs = lift_jobs("sam_od", (0, 12) if FR == 2 else (0, 6, 12), need="nlf_od")
Kt = intrinsics()
M = MODELS + "sam3d/"
mod, cfg = load_sam_3d_body(M + "model.ckpt", device="cuda", mhr_path=M + "assets/mhr_model.pt")
est = SAM3DBodyEstimator(mod, cfg)
ZERO = np.zeros((1080, 1920, 3), np.uint8)
BOX = {}


def infer(imgs, boxes, which):
    """imgs: (n,3,1080,1920) float cuda SuperView; boxes: (m,4) xyxy in the pinhole image; which: frame index of every box"""
    b = recursive_to(prepare_batch(ZERO, est.transform, boxes), "cuda")
    h, w = b["img"].shape[-2:]
    A = b["affine_trans"][0]
    T = torch.cat([A, torch.tensor([[[0, 0, 1.0]]]).cuda().expand(len(A), -1, -1)], 1).inverse()
    yy, xx = torch.meshgrid(torch.arange(h).cuda().float(), torch.arange(w).cuda().float(), indexing="ij")
    P = torch.stack([xx, yy, torch.ones_like(xx)], -1)
    q = torch.einsum("nij,hwj->nhwi", T, P)[..., :2]
    b["img"] = (torch.nn.functional.grid_sample(imgs[which], superview(q).float(), align_corners=False) / 255).clamp(
        0, 1
    )[None]
    b["cam_int"] = Kt.clone()
    mod._initialize_batch(b)
    o = mod.run_inference(ZERO, b, inference_type="body")["mhr"]
    return (o["pred_keypoints_3d"] + o["pred_cam_t"][:, None]).float().cpu().numpy()


A = {}
n = 0
nv = 0
t0 = time.time()
with torch.inference_mode():
    for out, B, ids, end in batches(jobs):
        R = A.setdefault(out, [])
        if B is not None:
            if out not in BOX:
                z = np.load(os.path.dirname(out).replace("sam_od", "nlf_od") + "/" + os.path.basename(out))
                BOX[out] = dict(zip(z["frame"].tolist(), z["box"]))
            I = torch.from_numpy(B).cuda().permute(0, 3, 1, 2).float()
            bx = [BOX[out].get(i, np.full((3, 5), np.nan)) for i in ids]
            K = [(z, p) for z in range(len(ids)) for p in range(2) if np.isfinite(bx[z][p, 0])]
            JJ = np.full((len(ids), 3, 70, 3), np.nan, np.float32)
            if K:
                xy = np.array(
                    [[bx[z][p, 0], bx[z][p, 1], bx[z][p, 0] + bx[z][p, 2], bx[z][p, 1] + bx[z][p, 3]] for z, p in K],
                    np.float32,
                )
                with contextlib.redirect_stdout(io.StringIO()):
                    r = infer(I, xy, torch.tensor([z for z, p in K]).cuda())
                for (z, p), v in zip(K, r):
                    JJ[z, p] = v
            for z, i in enumerate(ids):
                # the model gives no uncertainty: 0 where a person was found
                R.append((i, JJ[z], bx[z][:, 4] * 0, bx[z]))
            n += len(ids)
        if end is True and R:
            save(out, R)
            nv += 1
            if nv % 10 == 1:
                print(nv, "videos", n, "frames %.1f fps" % (n / (time.time() - t0)), flush=True)
        if end:
            A.pop(out, None)
print("DONE", nv, n, "%.0f s" % (time.time() - t0), "peak GB %.1f" % (torch.cuda.max_memory_allocated() / 1e9))
