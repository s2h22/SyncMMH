"""Time offset of every long recording (lift, push, pull, sit, stand) per camera.
Start from the walking cameras (both views, both lens fits), refit position on ODD time blocks, test on EVEN blocks.
Checks: held-out block offsets, upper vs lower body, drift against the 59.94/60 Hz rate."""

import os
import sys
import pickle
import numpy as np
import pandas as pd
from concurrent.futures import ProcessPoolExecutor
from synclib import *

O = pd.read_parquet(W + "match.parquet")
LENS, CS = pickle.load(open(W + "cams.pkl", "rb"))


def mocap(b):
    X, src = load_markers(b)
    return (None if X is None else joints(X)), src


def cands(s, cam):
    c = []
    for v in ("rv", "cv"):
        z = CS.get((s, cam, v))
        if isinstance(z, tuple):
            c.append((v, z[0]))
    if not c:
        for q in sorted(range(2, 26), key=lambda q: abs(q - s)):
            for v in ("rv", "cv"):
                if (q, cam, v) in CS and len(c) < 8:
                    c.append((v + "*", CS[(q, cam, v)][0]))
    return c


def curve(c, g, th, js=slice(None)):
    """mean capped reprojection error at every offset in g; NaN where too few joints overlap"""
    E = [errs(c, o, th)[:, js] for o in g]
    return np.array([np.nanmean(np.minimum(e, 80)) if np.isfinite(e).mean() > 0.15 else np.nan for e in E])


def best(c, g, th, js=slice(None)):
    e = curve(c, g, th, js)
    if np.isfinite(e).sum() < 5:
        return np.nan, np.nan
    k = int(np.nanargmin(e))
    if 0 < k < len(g) - 1 and np.isfinite(e[k - 1 : k + 2]).all():
        a, b, d = e[k - 1 : k + 2]
        return g[k] + (g[1] - g[0]) * 0.5 * (a - d) / (a - 2 * b + d + 1e-12), b
    return np.nan, e[k]


def job(a):
    s, cam, act, mo, files = a
    try:
        J, src = mocap(mo)
        if J is None:
            return dict(s=s, cam=cam, act=act, mocap=mo, status="no labels")
        P = load_pose_joined(cam, s, files)
        if P is None:
            return dict(s=s, cam=cam, act=act, mocap=mo, status="no pose")
        t, u = P
        nb = max(2, min(16, len(t) // 250))
        blk = np.arange(len(t)) * nb // len(t)
        z = max(1, len(t) // 1500)
        th_ = slice(None, None, z)
        c = (J, t[th_], u[th_])
        b = blk[th_]
        g = np.arange(-60, 140, 4.0)
        r = []
        for v, th in cands(s, cam):
            e = curve(c, g, th)
            if np.isfinite(e).any():
                r.append((np.nanmin(e), g[int(np.nanargmin(e))], v, th))
        if not r:
            return dict(s=s, cam=cam, act=act, mocap=mo, status="no overlap")
        out = None
        for e0, o0, v, th in sorted(r, key=lambda x: x[0])[:2]:
            odd = (J, c[1][b % 2 == 1], c[2][b % 2 == 1])
            ev = (J, c[1][b % 2 == 0], c[2][b % 2 == 0])
            try:
                q, o = fit([odd], np.array([o0]), th, intr=th[:5], free_intr=False)
            except Exception:
                continue
            e = float(np.nanmedian(errs(ev, o[0], q)))
            if out is None or e < out[0]:
                out = (e, o[0], v, q, e0)
        if out is None:
            return dict(s=s, cam=cam, act=act, mocap=mo, status="fit failed")
        e, o, v, q, e0 = out
        f = lambda c, js=slice(None): best(c, np.arange(o - 12, o + 12.1, 0.5), q, js)
        ev = (J, c[1][b % 2 == 0], c[2][b % 2 == 0])
        oe = f(ev)[0]
        up, lo = f(c, UP)[0], f(c, LO)[0]
        bo = []
        for k in range(nb):
            m = blk == k
            m = np.where(m)[0][:: max(1, m.sum() // 300)]
            bo.append((float(t[m].mean()), f((J, t[m], u[m]))[0], k % 2))
        B = np.array(bo)
        ok = np.isfinite(B[:, 1])
        sl = np.polyfit(B[ok, 0], B[ok, 1], 1)[0] * 16000 if ok.sum() >= 6 else np.nan
        he = B[(B[:, 2] == 0) & ok, 1]
        return dict(
            s=s,
            cam=cam,
            act=act,
            mocap=mo,
            status="ok",
            src=src,
            view=v,
            off=o,
            err=e,
            off_even=oe,
            up=up,
            lo=lo,
            nblk=nb,
            blk_ok=ok.mean(),
            blk_spread=float(np.median(np.abs(he - o))) if len(he) else np.nan,
            blk_p95=float(np.percentile(np.abs(he - o), 95)) if len(he) else np.nan,
            drift16k=sl,
            th=q.tolist(),
            blocks=B.ravel().tolist(),
        )
    except Exception as e:
        return dict(s=s, cam=cam, act=act, mocap=mo, status=repr(e)[:100])


if __name__ == "__main__":
    S = [int(x) for x in sys.argv[1:]] or list(range(2, 26))
    D = O[O.mocap.notna() & (O.act != "walk") & O.subject.isin(S)]
    J = [
        (int(k[0]), k[1], k[2], k[3], list(dict.fromkeys(zip(g.file, g.params))))
        for k, g in D.groupby(["subject", "cam", "act", "mocap"])
    ]
    with ProcessPoolExecutor(int(os.environ.get("NP", "10"))) as P:
        R = pd.DataFrame(list(P.map(job, J)))
    tag = "all" if len(S) > 5 else "_".join(map(str, S))
    R.to_pickle(W + f"sync_long_{tag}.pkl")
    print(R.groupby(["act", "status"]).size().to_string())
    R = R[R.status == "ok"].copy()
    R["ul"] = (R.up - R.lo).abs()
    print(
        R.groupby(["act", "src"])
        .agg(
            n=("err", "size"),
            err=("err", "median"),
            ul=("ul", "median"),
            ul95=("ul", lambda x: x.quantile(0.95)),
            blk=("blk_spread", "median"),
            blk95=("blk_p95", "median"),
            drift=("drift16k", "median"),
        )
        .round(2)
        .to_string()
    )
    # cameras are independent recordings: does each follow the rate?
    if len(S) <= 5:
        print(
            R[["s", "cam", "act", "mocap", "src", "view", "off", "err", "ul", "blk_spread", "blk_p95", "drift16k"]]
            .round(2)
            .to_string()
        )
