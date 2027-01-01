"""3D pose for BlazePose from its image positions: the 17 COCO keypoints among its 33 landmarks -> VideoPose3D, exactly as
37_lift3d.py does for OpenPose, HRNet and ViTPose. In lifts this is closer to the motion capture than the 3D output of
BlazePose itself (57_blazepose_3d_trial.py). work/bp_heavy_ctx (58_blazepose_heavy.py with CONTEXT=1) -> work/bp3d_dense
Usage: VIEWS=<views.csv> DENSE=1 [STEP=3 MERGE=1] 59_blazepose_lift.py   (environment of 37_lift3d.py)"""

import os
import importlib
import numpy as np
from paths import WORK as W
from od_video import tier_s_lifts, MERGE, STEP

L = importlib.import_module("37_lift3d")
IN, OUT = W + "bp_heavy_ctx/", W + "bp3d_dense/"
COCO = [0, 2, 5, 7, 8, 11, 12, 13, 14, 15, 16, 23, 24, 25, 26, 27, 28]

if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    n = 0
    for (s, c, f), g in tier_s_lifts().groupby(["s", "cam", "file"]):
        b = f"{c}_s{s}_{f}.npz"
        if not os.path.exists(IN + b) or (os.path.exists(OUT + b) and not MERGE):
            continue
        z = np.load(IN + b)
        ok = np.isfinite(z["kp"][:, 0, 0])
        fr, uv = z["frame"][ok], z["kp"][ok][:, COCO, :2].astype(float)
        old = None
        if os.path.exists(OUT + b):  # MERGE: stored frames stay as they are
            with np.load(OUT + b) as q:
                old = (q["frame"], q["j3"])
        # a lift with too few frames with a pose around it gets no 3D (checked for each 10 Hz sequence)
        F, J = L.dense(fr, uv, g, old, STEP, lambda k, x, y: k >= (y - x + 2 * L.PAD) / 6 * 0.6, found=fr, with_ends=False)
        if old is not None and len(F) == len(old[0]):
            continue
        np.savez_compressed(OUT + b + ".tmp.npz", frame=F, j3=J)
        os.replace(OUT + b + ".tmp.npz", OUT + b)
        n += 1
    print("videos", n)
