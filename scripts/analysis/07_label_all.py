"""Label every matched recording that has no names. Output: joint centres + markers + flags, one file each."""

import os
import time
import pickle
import numpy as np
import pandas as pd
from concurrent.futures import ProcessPoolExecutor, as_completed
from synclib import *
from label import *
from label_stats import lists, T as NT

OUT = W + "labelled/"
os.makedirs(OUT, exist_ok=True)
ST = pickle.load(open(W + "label_stats.pkl", "rb"))


def cloud(b):
    A = []
    for l in open(TRC + b + "-Unnamed.trc", encoding="latin1").read().split("\n")[5:]:
        q = l.rstrip("\r").split("\t")
        if len(q) < 3 or not q[0].strip().isdigit():
            continue
        q = q[2:]
        A.append(np.array([float(x) if x.strip() else np.nan for x in q[: len(q) // 3 * 3]]).reshape(-1, 3))
    w = max(map(len, A))
    X = np.full((len(A), w, 3), np.nan)
    for i, a in enumerate(A):
        X[i, : len(a)] = a
    return X / 1000


def job(a):
    s, b = a
    f = OUT + b + ".npz"
    if os.path.exists(f):
        return b, "cached", 0, 0, 0
    t = time.time()
    try:
        w = [load_named(x) for x in lists(s)[0]]
        ref = np.concatenate(w)
        X = cloud(b)
        L, sc = run(Model(w, stats=ST), X)
        J = qc(centres(L), centres(ref))
        tmp = f + ".tmp.npz"
        np.savez_compressed(
            tmp,
            markers=L.astype(np.float32),
            joints_qc=J.astype(np.float32),
            joints_raw=centres(L).astype(np.float32),
            score=sc.astype(np.float32),
        )
        os.replace(tmp, f)
        return b, "ok", len(X), np.isfinite(J[..., 0]).mean(), time.time() - t
    except Exception as e:
        return b, repr(e)[:120], 0, 0, time.time() - t


if __name__ == "__main__":
    O = pd.read_parquet(W + "match.parquet")
    lab = set(NT.base)
    M = (
        O[O.mocap.notna() & (O.subject != 1)]
        .groupby("mocap")
        .agg(s=("subject", "first"), n=("mframes", "first"))
        .reset_index()
    )
    M = M[~M.mocap.isin(lab)]
    pilot = [25, 12, 10]
    M["p"] = ~M.s.isin(pilot)
    no = [s for s in M.s.unique() if len(lists(s)[0]) < 4]
    print("to label", len(M), "frames", int(M.n.sum()), "participants without enough labelled walking", no, flush=True)
    M = M[~M.s.isin(no)].sort_values(["p", "n"], ascending=[True, False])
    with ProcessPoolExecutor(17) as P:
        F = [P.submit(job, (int(r.s), r.mocap)) for r in M.itertuples()]
        for i, x in enumerate(as_completed(F)):
            r = x.result()
            if r[1] not in ("ok", "cached") or i % 25 == 0:
                print(i, *r, flush=True)
    print("DONE", flush=True)
