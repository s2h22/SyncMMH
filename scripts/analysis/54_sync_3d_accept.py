"""Add to tier S the views that are confirmed by 3D pose (53_sync_3d.py): the camera fitted with ViTPose keypoints gives
less than 10 px, and the offset found from the 3D joint distances alone lies within 3 frames of it, returns to the same
place when the search window is moved by 40 frames, and has a distinct minimum. A sound estimate, where one exists,
must agree as well. Standing is left out: too little movement for the 3D offset. -> work/sync_extended.pkl
Usage: 54_sync_3d_accept.py"""

import numpy as np, pandas as pd
from synclib import *

HOW = "ViTPose keypoints, confirmed by 3D pose"
R = pd.read_pickle(W + "sync_3d.pkl")
V = pd.read_pickle(W + "sync_vitpose.pkl")[["mocap", "cam", "s", "th", "err_even"]]
X = pd.read_pickle(W + "sync_extended.pkl")
X = X[X.how != HOW]
c = R[R.group == "verified"]
print("verified views: n %d, 3D minus image-based offset median %+.2f, within 1 frame %.0f%%, within 3 frames %.0f%%, pass all three conditions %d" % (len(c), c.d.median(), 100 * (c.d.abs() <= 1).mean(), 100 * (c.d.abs() <= 3).mean(), c.good.sum()))
n = R[(R.group != "verified") & (R.act != "stand") & ~pd.MultiIndex.from_frame(R[["mocap", "cam"]]).isin(list(zip(X.mocap, X.cam)))]
sound_ok = n.sound.isna() | ((n.off - n.sound).abs() <= 3)
print("candidates", len(n), "| confirmed by 3D pose", int(n.good.sum()), "| of these, sound disagrees", int((n.good & ~sound_ok).sum()))
for s in (-12, -8, 8, 12):
    print("  image-based offset shifted by %+d frames: %d would pass" % (s, (((n.off3d - n.off - s).abs() <= 3) & n.stable & (n.peak >= 1.05)).sum()))
a = n[n.good & sound_ok].merge(V, on=["mocap", "cam"])
T = pd.DataFrame(dict(s=a.s, cam=a.cam, act=a.act, mocap=a.mocap, off=a.off, th=a.th, tier="S", how=HOW, e=a.err_even))
print(T.groupby("act").size().to_dict(), "| with tier B checks passed:", int((a.group != "fits, fails the checks").sum()))
X = pd.concat([X, T], ignore_index=True)
assert not X.duplicated(["mocap", "cam"]).any()
X.to_pickle(W + "sync_extended.pkl")
print(X.groupby(["act", "tier"]).size().unstack(fill_value=0).assign(total=X.groupby("act").size()).to_string())
