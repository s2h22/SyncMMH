"""NLF 3D pose at the origin and destination of every lift with verified sync (3 frames each). Resumable, one file per video."""

import time
import numpy as np
import torch
import torchvision  # not used by name: registers the operators that the TorchScript model needs
from od_video import *
from paths import MODELS

jobs = lift_jobs("nlf_od", (0, 6, 12))
y, x = torch.meshgrid(torch.arange(1080.0), torch.arange(1920.0), indexing="ij")
grid = superview(torch.stack([x, y], -1))[None].cuda().float()
Kt = intrinsics()
m = torch.jit.load(MODELS + "nlf_l_multi_0.3.2.patch6.torchscript").cuda().eval()
A = {}
n = 0
nv = 0
t0 = time.time()
with torch.inference_mode():
    for out, B, ids, end in batches(jobs):
        R = A.setdefault(out, [])
        if B is not None:
            I = torch.from_numpy(B).cuda().permute(0, 3, 1, 2).float()
            I = (
                torch.nn.functional.grid_sample(I, grid.expand(len(I), -1, -1, -1), align_corners=False)
                .round()
                .clamp(0, 255)
                .byte()
            )
            o = m.detect_smpl_batched(I, intrinsic_matrix=Kt)
            for z, i in enumerate(ids):
                b = o["boxes"][z] if "boxes" in o else torch.zeros((0, 5))  # the model returns no boxes when a whole batch is empty
                h = (b[:, 2] * b[:, 3] * b[:, 4]).argsort(descending=True)[:3]
                J3 = np.full((3, 24, 3), np.nan, np.float32)
                U = np.full((3, 24), np.nan, np.float32)
                bx = np.full((3, 5), np.nan, np.float32)
                e = len(h)
                if e:
                    J3[:e] = o["joints3d"][z][h].cpu().numpy()
                    bx[:e] = b[h, :5].cpu().numpy()
                if e and "joint_uncertainties" in o:
                    U[:e] = o["joint_uncertainties"][z][h].cpu().numpy()
                R.append((i, J3, U, bx))
            n += len(ids)
        if end is True and R:
            save(out, R)
            nv += 1
            if nv % 10 == 1:
                print(nv, "videos", n, "frames %.1f fps" % (n / (time.time() - t0)), flush=True)
        if end:
            A.pop(out, None)
print("DONE", nv, n, "%.0f s" % (time.time() - t0), "peak GB %.1f" % (torch.cuda.max_memory_allocated() / 1e9))
