"""3D pose for BlazePose from its image positions: the 17 COCO keypoints among its 33 landmarks -> VideoPose3D, exactly as
37_lift3d.py does for OpenPose, HRNet and ViTPose. In lifts this is closer to the motion capture than the 3D output of
BlazePose itself (57_blazepose_3d_trial.py). work/bp_heavy_ctx (58_blazepose_heavy.py with CONTEXT=1) -> work/bp3d_dense
Usage: VIEWS=<views.csv> DENSE=1 59_blazepose_lift.py   (environment of 37_lift3d.py)"""

import os
import importlib
import numpy as np
from paths import WORK as W
from od_video import tier_s_lifts, dense_frames

L = importlib.import_module("37_lift3d")
IN, OUT = W + "bp_heavy_ctx/", W + "bp3d_dense/"
COCO = [0, 2, 5, 7, 8, 11, 12, 13, 14, 15, 16, 23, 24, 25, 26, 27, 28]

if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    n = skipped = 0
    for (s, c, f), g in tier_s_lifts().groupby(["s", "cam", "file"]):
        b = f"{c}_s{s}_{f}.npz"
        if not os.path.exists(IN + b) or os.path.exists(OUT + b):
            continue
        z = np.load(IN + b)
        ok = np.isfinite(z["kp"][:, 0, 0])
        fr, uv = z["frame"][ok], z["kp"][ok][:, COCO, :2].astype(float)
        F, J = [], []
        for x, y in zip(g.start, g.end):
            if ((fr >= x - L.PAD) & (fr <= y + L.PAD)).sum() < (y - x + 2 * L.PAD) / 6 * 0.6:
                skipped += 1
                continue  # too few frames with a pose around this lift
            t = np.array(dense_frames(x - 1, y - 1))  # start and end count from 1, video frames from 0
            if len(t):
                F.append(t)
                j = L.lift(fr, uv, t.astype(float))
                j[~np.isin(t, fr)] = np.nan  # no BlazePose result in this frame: no 3D either (the lifting only bridges it for its neighbours)
                J.append(j)
        F, i = np.unique(np.concatenate(F) if F else np.zeros(0, int), return_index=True)
        np.savez_compressed(OUT + b + ".tmp.npz", frame=F.astype(np.int32), j3=(np.concatenate(J)[i] if len(i) else np.zeros((0, 17, 3))).astype(np.float32))
        os.replace(OUT + b + ".tmp.npz", OUT + b)
        n += 1
    print("videos", n, "lifts without enough frames", skipped)
