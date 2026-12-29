"""Paired differences between models on the same lift views (participant bootstrap), and the NLF result
when it only gets the two frames per window that SAM 3D Body used. -> work/model_compare.json"""

import json
import numpy as np
import pandas as pd
from synclib import W, VIEW
from decisions import *

D = table(verbose=False)
av, q = common(D)
F = {m: flips(q, RW(q, m))[0] for m in av}
OUT = {"n": len(q)}
view = q.cam.map(VIEW)
E = pd.read_parquet(W + "rnle_same.parquet")
key = ["s", "mocap", "cam", "start", "end"]
e = q[key].merge(E, on=key, how="left", validate="1:1")
e.index = q.index
rescale(e, "nlf", "nlfK", e.s.map((E["ref_Lo"] / E["nlf_Lo"]).groupby(E.s).median()))
e["rw"] = q.rw
for m in ("nlf", "nlfK"):
    F[m + "_2f"] = flips(e, RW(e, m))[0]
    print(m, "2 frames", F[m + "_2f"].mean().round(4), "usual", F[m].mean().round(4), "missing", int((~ok(e, m)).sum()))
sid = q.s.values
u = np.unique(sid)
cnt = np.array([(sid == k).sum() for k in u])
i = np.random.default_rng(1).integers(0, len(u), (2000, len(u)))
for a, b in (
    ("sam", "nlf"),
    ("samS", "nlfS"),
    ("samS", "samK"),
    ("nlfS", "nlfK"),
    ("bp", "bpS"),
    ("nlf", "nlfS"),
    ("sam", "samS"),
    ("sam", "nlf_2f"),
    ("samK", "nlfK"),
    ("samK", "nlfK_2f"),
    ("mv", "nlf"),
    ("mv", "sam"),
    ("bp", "sam"),
    ("bp", "nlf"),
    ("sam", "samK"),
    ("nlf", "nlfK"),
):
    x = F[a] - F[b]
    g = np.array([x[sid == k].sum() for k in u])
    v = g[i].sum(1) / cnt[i].sum(1)
    c = np.percentile(v, [2.5, 97.5])
    OUT[f"{a}-{b}"] = dict(diff=100 * float(x.mean()), ci=(100 * c).tolist())
    print(f"{a}-{b}: {x.mean():+.4f} [{c[0]:+.4f}, {c[1]:+.4f}] | participants with a worse: {(g>0).sum()} of {len(u)}")
for w in ("end", "diag", "side"):
    k = (view == w).values
    print(
        w,
        {
            m: (
                round(float(np.median(q[m + "_Vo"][k] - q.ref_Vo[k])), 1),
                round(float(np.nanmedian(q[m + "_Lo"][k] / q.ref_Lo[k])), 3),
            )
            for m in ("bp", "nlf", "sam")
        },
        "(V bias cm, size ratio)",
    )
OUT["nlf_2f"] = float(F["nlf_2f"].mean())
json.dump(OUT, open(W + "model_compare.json", "w"), indent=1)
