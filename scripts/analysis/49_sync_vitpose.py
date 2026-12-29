"""Synchronization of the views that failed with BlazePose, repeated with ViTPose keypoints (48_sync_keypoints.py).
Each recording gets its own camera position; the checks are those of 10_sync_group.py. Verified views processed as a
control show whether the two keypoint sets give the same offset. -> work/sync_vitpose.pkl, and the accepted views are added to work/sync_extended.pkl as tier S
Usage: 49_sync_vitpose.py   (THR: lowest keypoint score used, default 0.3)"""

import os, glob, importlib
import numpy as np, pandas as pd
from concurrent.futures import ProcessPoolExecutor
from synclib import *

g = importlib.import_module("10_sync_group")
THR = float(os.environ.get("THR", "0.3"))
HOW = "ViTPose keypoints, confirmed by sound"
COCO = [7, 8, 9, 10, 13, 14, 15, 16]  # elbows, wrists, knees, ankles: the joints of synclib.JOINTS


def keypoints(cam, s, files):
    P = []
    for f, _ in files:
        p = f"{W}kp_sync/{cam}_s{s}_{f}.npz"
        if os.path.exists(p):
            z = np.load(p)
            u = z["kp"][:, COCO, :2].astype(float)
            u[z["kp"][:, COCO, 2] < THR] = np.nan
            k = np.isfinite(u[..., 0]).sum(1) >= 4
            P.append((z["frame"][k], u[k]))
    if not P:
        return None
    return np.concatenate([p[0] for p in P]), np.concatenate([p[1] for p in P])


g.load_pose_joined = keypoints


def one(a):
    s, cam, rec = a
    return g.job((s, cam, "single", [rec]))


def finish(R):
    """accept a view when it passes the checks of tier B with ViTPose and its offset is within 3 frames of the offset
    carried by sound from a verified camera; accepted views then serve as verified cameras for the rest"""
    e45 = importlib.import_module("45_sync_extend")
    X = pd.read_pickle(W + "sync_extended.pkl")
    X = X[X.how != HOW]
    c = R.merge(X[["mocap", "cam", "off", "tier"]], on=["mocap", "cam"], suffixes=("", "_bp"))
    d = (c.off - c.off_bp).abs()
    print("control (verified views): n %d, fit median %.1f px, passes the checks %.2f, |ViTPose - BlazePose offset| median %.2f, p95 %.2f, mean signed %+.2f" % (len(c), c.err_even.median(), c.accepted.mean(), d.median(), d.quantile(0.95), (c.off - c.off_bp).mean()))
    n = R[~pd.MultiIndex.from_frame(R[["mocap", "cam"]]).isin(list(zip(X.mocap, X.cam)))]
    G, _, D, _ = e45.load()
    acc = G[G.accepted]
    _, B = e45.bias(D, {(m, c): o for m, c, o in zip(acc.mocap, acc.cam, acc.off)})
    off = {(m, c): o for m, c, o in zip(X.mocap, X.cam, X.off)}
    cand = {(r.mocap, r.cam): r for r in n[n.accepted].itertuples()}
    print("failed views with keypoints", len(n), "| fit below 10 px", int((n.err_even < 10).sum()), "| pass the checks", len(cand))
    new, chance = {}, []
    for it in range(5):
        todo = set(cand) - set(new)
        pr = e45.predict(D, {**off, **{k: v.off for k, v in new.items()}}, B, todo)
        got = {}
        for k, e in pr.items():
            e = np.array(e)
            if (len(e) == 1 or np.ptp(e) <= 3) and abs(cand[k].off - np.median(e)) <= 3:
                got[k] = cand[k]
            if it == 0 and (len(e) == 1 or np.ptp(e) <= 3):
                chance.append([abs(cand[k].off - np.median(e) - s) <= 3 for s in (0, -12, -8, 8, 12)])
        print("pass", it + 1, "with a sound estimate", len(pr), "accepted", len(got))
        if not got:
            break
        new.update(got)
    chance = np.array(chance).sum(0)
    print("first pass: agree with sound %d; with the sound offset shifted by 8 or 12 frames %.1f on average" % (chance[0], chance[1:].mean()))
    T = pd.DataFrame([dict(s=r.s, cam=r.cam, act=r.act, mocap=r.mocap, off=r.off, th=r.th, tier="S", how=HOW, e=r.err_even) for r in new.values()])
    print(T.groupby("act").size().to_dict())
    X = pd.concat([X, T], ignore_index=True)
    assert not X.duplicated(["mocap", "cam"]).any()
    X.to_pickle(W + "sync_extended.pkl")
    print(X.groupby(["act", "tier"]).size().unstack(fill_value=0).assign(total=X.groupby("act").size()).to_string())


if __name__ == "__main__":
    M = g.O[g.O.mocap.notna()].drop_duplicates(["act", "mocap", "cam"])
    have = {os.path.basename(f)[:-4] for f in glob.glob(W + "kp_sync/c*.npz")}
    M = M[[f"{c}_s{s}_{f}" in have for c, s, f in zip(M.cam, M.subject, M.file)]]
    J = [(int(r.subject), r.cam, (r.act, r.mocap, [(r.file, r.params)])) for r in M.itertuples()]
    print("views", len(J), flush=True)
    with ProcessPoolExecutor(int(os.environ.get("NP", "8"))) as P:
        R = pd.DataFrame(sum(P.map(one, J, chunksize=2), []))
    if "status" in R:
        print("errors", R.status.notna().sum(), R.status.dropna().unique()[:3])
        R = R[R.status.isna()]
    R = sync_checks(R)
    R.to_pickle(W + "sync_vitpose.pkl")
    finish(R)

