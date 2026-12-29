"""Match videos to mocap recordings from three fingerprints: stop time (.add file vs GoPro clock),
duration, and activity name. The clock offset is estimated per subject, camera and activity block."""

import os
import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment
from paths import WORK as W, RAW

M = RAW + "mts/"
RATE = 60 / (60000 / 1001)
V = pd.read_parquet(W + "videos.parquet")
A = pd.read_parquet(W + "segments.parquet")
T = pd.read_parquet(W + "mocap.parquet")
T["base"] = T.file.str.replace("-Unnamed", "").str.replace(".trc", "")
B = T.groupby("base").agg(n=("nframes", "max"), subject=("subject", "first")).reset_index()
add = {f[:-4].lower(): os.path.getmtime(M + f) for f in os.listdir(M) if f.endswith(".add")}
B["stop"] = B.base.str.lower().map(add)


def mk(b):
    g = b.lower()
    if "lift" in g:
        return "lift"
    if "pul" in g:
        return "pull"
    if "pus" in g:
        return "push"
    if "sit" in g:
        return "sit"
    if "stand" in g:
        return "stand"
    if "gait" in g:
        return "walk"
    return "other"


B["kind"] = B.base.map(mk)
I = (
    A.groupby(["cam", "file", "subject"])
    .agg(act=("activity", "first"), params=("params", "first"), nseg=("seg", "size"))
    .reset_index()
)
I = I.merge(V[["cam", "file", "frames", "created"]], on=["cam", "file"], how="left")
I["t0"] = (pd.to_datetime(I.created).dt.tz_localize(None) - pd.Timestamp("1970-01-01")).dt.total_seconds()
I["stop"] = I.t0 + I.frames / 59.94
out = []
for (s, c), v in I[I.frames.notna()].groupby(["subject", "cam"]):
    m = B[(B.subject == s) & B.stop.notna()].reset_index(drop=True)
    v = v.reset_index(drop=True)
    if not len(m):
        continue
    dt = m.stop.values[None] - v.stop.values[:, None]
    dn = m.n.values[None] - v.frames.values[:, None] * RATE
    name = np.array([[a == b for b in m.kind] for a in v.act])
    # vote for clock offsets using pairs with plausible duration difference and matching activity
    good = (dn > -20) & (dn < 110) & name
    offs = []
    used = np.zeros(len(v), bool)
    for _ in range(4):  # several offsets if a clock was reset or sessions fell on other days
        g = good & ~used[:, None]
        x = np.sort(dt[g])
        if len(x) < 4:
            break
        cnt = np.searchsorted(x, x + 8) - np.arange(len(x))
        k = cnt.argmax()
        if cnt[k] < 3:
            break
        o = np.median(x[k : k + cnt[k]])
        offs.append(o)
        used |= ((np.abs(dt - o) < 8) & good).any(1)
    if not offs:
        for a in v.itertuples():
            out.append((c, a.file, s, a.act, a.params, None, a.frames, *[np.nan] * 4, 0))
        continue
    o = np.array(offs)
    rt = dt[:, :, None] - o
    best = np.abs(rt).argmin(2)
    res = np.take_along_axis(rt, best[:, :, None], 2)[:, :, 0]
    cost = (
        (np.abs(res) / 2.0) ** 2 + (np.maximum(0, np.maximum(-10 - dn, dn - 90)) / 15.0) ** 2 + np.where(name, 0, 2.0)
    )
    cost = np.minimum(cost, 1e4)
    SK = 16.0
    F = np.c_[cost, np.full((len(v), len(v)), SK)]
    r, cc = linear_sum_assignment(F)
    for i, j in zip(r, cc):
        a = v.iloc[i]
        alt = np.sort(np.delete(F[i, : len(m)], j))[0] if j < len(m) else np.nan
        if j >= len(m):
            out.append((c, a.file, s, a.act, a.params, None, a.frames, *[np.nan] * 4, len(offs)))
        else:
            out.append(
                (
                    c,
                    a.file,
                    s,
                    a.act,
                    a.params,
                    m.base[j],
                    a.frames,
                    m.n[j],
                    dn[i, j],
                    res[i, j],
                    alt - F[i, j],
                    len(offs),
                )
            )
O = pd.DataFrame(out, columns="cam file subject act params mocap vframes mframes dframes dt margin noff".split())
O.to_parquet(W + "match.parquet")
P = O[O.subject != 1].copy()
P["ok"] = P.mocap.notna()
print(
    P.groupby("act")
    .agg(
        videos=("ok", "size"),
        matched=("ok", "mean"),
        margin_med=("margin", "median"),
        margin_lt4=("margin", lambda x: (x < 4).mean()),
        dt_absmed=("dt", lambda x: np.nanmedian(abs(x))),
        df_med=("dframes", "median"),
        df_p5=("dframes", lambda x: np.nanpercentile(x, 5)),
        df_p95=("dframes", lambda x: np.nanpercentile(x, 95)),
    )
    .round(2)
)
Q = P[P.ok]
q = Q.groupby("mocap").agg(cams=("cam", "nunique"), n=("cam", "size"), a=("act", "nunique"), p=("params", "nunique"))
print(
    "recordings matched",
    len(q),
    "cams per recording",
    q.cams.value_counts().sort_index().to_dict(),
    "| cameras disagree on activity",
    (q.a > 1).sum(),
    "on parameters",
    (q.p > 1).sum(),
)
Q = Q.assign(mk=Q.mocap.map(mk))
print("mocap file name disagrees with annotation:", (Q.mk != Q.act).sum(), "of", len(Q))
print(Q[Q.mk != Q.act].groupby(["subject", "act", "mk"]).size().head(15))
z = P[~P.ok].groupby(["subject", "act"]).size().unstack(fill_value=0)
print("unmatched videos")
print(z.to_string())
