"""Tier S: a view whose own checks failed is accepted when two independent methods agree. The offset carried by sound
from verified cameras of the same recording (45) starts a camera fit for this view alone; the view is accepted when that
fit has a reprojection error below 10 px and its movement-based offset settles within 3 frames of the sound offset.
The published offset is the movement-based one. A sample of verified views goes through the same steps as a reference.
-> work/sync_extended.pkl (tiers A, B, S) and work/sync_sound_only.pkl (sound offset without confirmation, not released)"""

import os, importlib
import numpy as np, pandas as pd
from concurrent.futures import ProcessPoolExecutor
from synclib import *

g = importlib.import_module("10_sync_group")
sl = g.sl
O = sl.O.drop_duplicates(["act", "mocap", "cam"]).set_index(["mocap", "cam"])
KEY = ["s", "cam", "act", "mocap"]
LIM, PX = 3.0, 10.0


def job(a):
    s, cam, mo, o, th = a
    none = (np.nan, np.nan, None)
    try:
        J, src = sl.mocap(mo)
        r = O.loc[(mo, cam)]
        P = load_pose_joined(cam, s, [(r.file, r.params)])
        if J is None or P is None or len(P[0]) < 60:
            return none
        c = g.thin((J, *P), 400)
        best = none
        for _, t0 in ([("group", np.asarray(th))] if th is not None else []) + sl.cands(s, cam)[:2]:
            try:
                t1, o1 = fit([c], np.array([float(o)]), t0, intr=t0[:5], free_intr=False)
                e = float(np.nanmedian(errs(c, o1[0], t1)))
                o2 = g.refine(c, t1, o1[0], h=12)[0]
                if np.isfinite(e) and np.isfinite(o2) and not e >= best[0]:
                    best = (e, float(o2), t1.tolist())
            except Exception:
                pass
        return best
    except Exception:
        return none


def run(q):
    A = [(int(r.s), r.cam, r.mocap, r.off, r.th if isinstance(r.th, list) else None) for r in q.itertuples()]
    with ProcessPoolExecutor(int(os.environ.get("NP", "8"))) as P:
        R = list(P.map(job, A, chunksize=4))
    return q.assign(e=[r[0] for r in R], mv=[r[1] for r in R], th2=[r[2] for r in R])


if __name__ == "__main__":
    X = pd.read_pickle(W + "sync_extended_base.pkl")
    S = pd.read_pickle(W + "sync_sound_candidates.pkl")
    wk = S[S.act == "walk"].assign(e=lambda d: d.walk_err, mv=lambda d: d.walk_off, th2=None)  # walking: its own fit (04_calibrate.py)
    q = pd.concat([run(S[S.act != "walk"]), wk], ignore_index=True)
    q["d"] = (q.mv - q.off).abs()
    q["ok"] = (q.e < PX) & (q.d <= LIM)
    ref = run(X[(X.how == "movement") & (X.act != "walk")].sample(300, random_state=0))
    d = (ref.mv - ref.off).abs()
    print("reference, verified views: fit below %d px %.3f, offset within %d frames %.3f" % (PX, (ref.e < PX).mean(), LIM, (d <= LIM).mean()))
    print(q.assign(fit=q.e < PX, near=q.d <= LIM).groupby("act").agg(candidates=("ok", "size"), fit_below_10px=("fit", "sum"), accepted=("ok", "sum")).to_string())
    a = q[q.ok]
    print("accepted: |movement - sound| median %.2f frames, p95 %.2f; fit error median %.1f px" % (a.d.median(), a.d.quantile(0.95), a.e.median()))
    T = a.assign(off=a.mv, th=a.th2, tier="S", how="movement, confirmed by sound")[KEY + ["off", "th", "tier", "how", "e"]]
    X = pd.concat([X, T], ignore_index=True)
    assert not X.duplicated(["mocap", "cam"]).any()
    X.to_pickle(W + "sync_extended.pkl")
    q[~q.ok][KEY + ["off", "sources", "e", "mv"]].to_pickle(W + "sync_sound_only.pkl")
    print(X.groupby(["act", "tier"]).size().unstack(fill_value=0).assign(total=X.groupby("act").size()).to_string())
