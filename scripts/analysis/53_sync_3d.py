"""Time offset from 3D pose alone, with no camera. The distances between elbows, wrists, knees and ankles do
not depend on the viewpoint, so the 28 distances from the NLF joints (51_sync_nlf_joints.py) are compared
with those from the motion capture at every candidate offset. A second method for views that have no sound estimate.
-> work/sync_3d.pkl
Usage: 53_sync_3d.py   (HALF: half-width of the search around the image-based offset in frames, default 90)"""

import os, importlib
import numpy as np, pandas as pd
from concurrent.futures import ProcessPoolExecutor
from synclib import *

g = importlib.import_module("10_sync_group")
SMPL = [18, 19, 20, 21, 4, 5, 7, 8]  # the joints of synclib.JOINTS in the SMPL order of NLF
IU = np.triu_indices(8, 1)
HALF = int(os.environ.get("HALF", "90"))


def dist(P):
    return np.linalg.norm(P[:, IU[0]] - P[:, IU[1]], axis=-1)


def cost(Dv, J, t, o):
    Dm = dist(at(J, o + RATE_MEASURED * t))
    r = Dv - Dm
    ok = np.isfinite(r)
    use = ok.sum(0) >= 30
    if use.sum() < 6:
        return np.nan
    r = r[:, use] - np.nanmedian(r[:, use], 0)  # constant difference of each distance: joint definitions differ
    return 1000 * np.nanmean(np.abs(r))  # mm


def one(a):
    cam, s, f, mo, o0 = a
    z = np.load(f"{W}kp_nlf3d/{cam}_s{s}_{f}.npz")
    J, _ = g.sl.mocap(mo)
    t, Dv = z["frame"].astype(float), dist(z["j3"][:, SMPL].astype(float))
    if J is None or np.isfinite(Dv).all(1).sum() < 60:
        return None
    Dv = Dv / 1000  # NLF gives millimetres, the markers are in metres
    O = np.arange(round(o0) - HALF, round(o0) + HALF + 1.0)
    c = np.array([cost(Dv, J, t, o) for o in O])
    if not np.isfinite(c).any():
        return None
    i = int(np.nanargmin(c))
    F = np.arange(O[i] - 1.5, O[i] + 1.51, 0.25)
    cf = np.array([cost(Dv, J, t, o) for o in F])
    far = c[np.abs(O - O[i]) > 6]
    return dict(mocap=mo, cam=cam, off3d=F[int(np.nanargmin(cf))], cost=np.nanmin(cf), cost_elsewhere=np.nanmin(far), moved=np.nanmedian(np.nanstd(Dv, 0)), frames=len(t))


if __name__ == "__main__":
    T = pd.read_pickle(W + "nlf3d_targets.pkl")
    T = T[[os.path.exists(f"{W}kp_nlf3d/{c}_s{s}_{f}.npz") for c, s, f in zip(T.cam, T.subject, T.file)]]
    print("views", len(T), "| without an image-based offset, left out:", int(T.off.isna().sum()), flush=True)
    T = T[T.off.notna()]
    J = [(r.cam, int(r.subject), r.file, r.mocap, r.off) for r in T.itertuples()]
    with ProcessPoolExecutor(int(os.environ.get("NP", "8"))) as P:
        R = [r for r in P.map(one, J) if r]
        moved = [{(r["mocap"], r["cam"]): r["off3d"] for r in P.map(one, [j[:4] + (j[4] + s,) for j in J]) if r} for s in (40, -40)]
    R = pd.DataFrame(R).merge(T[["mocap", "cam", "group", "act", "off", "tier"]], on=["mocap", "cam"])
    R["d"] = R.off3d - R.off
    R["peak"] = R.cost_elsewhere / R.cost  # how much worse the best offset more than 6 frames away is
    # the same offset must come out when the search window is moved by 40 frames to either side
    R["stable"] = np.all([[abs(m.get(k, np.nan) - o) <= 1 for k, o in zip(zip(R.mocap, R.cam), R.off3d)] for m in moved], 0)
    R["ok3"] = R.d.abs() <= 3
    R["good"] = R.ok3 & R.stable & (R.peak >= 1.05)
    # offset carried by sound from the cameras verified so far, where there is one
    e45 = importlib.import_module("45_sync_extend")
    X = pd.read_pickle(W + "sync_extended.pkl")
    X = X[~X.how.str.endswith("3D pose")]
    G, _, D, _ = e45.load()
    acc = G[G.accepted]
    _, B = e45.bias(D, {(m, c): o for m, c, o in zip(acc.mocap, acc.cam, acc.off)})
    keys = set(zip(R.mocap, R.cam))
    pr = e45.predict(D, {(m, c): o for m, c, o in zip(X.mocap, X.cam, X.off) if (m, c) not in keys}, B, keys)
    R["sound"] = [np.median(pr[k]) if k in pr and (len(pr[k]) == 1 or np.ptp(pr[k]) <= 3) else np.nan for k in zip(R.mocap, R.cam)]
    R.to_pickle(W + "sync_3d.pkl")
    pd.set_option("display.width", 200)
    for name, q in R.groupby("group"):
        print(f"\n{name}: n {len(q)} of {int((T.group == name).sum())}")
        print("  3D offset minus image-based offset: median %+.2f, |d| median %.2f, within 1 frame %.0f%%, within 3 frames %.0f%%" % (q.d.median(), q.d.abs().median(), 100 * (q.d.abs() <= 1).mean(), 100 * (q.d.abs() <= 3).mean()))
        print(q.assign(w3=q.d.abs() <= 3, a=q.d.abs()).groupby("act").agg(n=("d", "size"), within3=("w3", "mean"), median_abs=("a", "median"), bias=("d", "median"), peak=("peak", "median")).round(2).to_string())
