"""Which marker pairs stay at a constant distance during lifting, and how far lengths move from the walking value.
Stored per participant so that a participant under test can be left out."""

import numpy as np
import pandas as pd
import pickle
from concurrent.futures import ProcessPoolExecutor
from synclib import *
from label import yaw_to

T = pd.read_parquet(W + "mocap.parquet")
T = T[(~T.unnamed.astype(bool)) & (T.markers_med >= 30)]
T["base"] = T.file.str[:-4]


def lists(s):
    q = T[T.subject == s]
    w = q[q.base.str.contains("gait", case=False) & ~q.base.str.contains("follow") & (q.nframes < 900)].base.tolist()
    return w, q[q.base.str.contains("lift", case=False)].base.tolist()


def job(s):
    w, l = lists(s)
    if len(w) < 4 or not l:
        return None
    D = lambda X: np.linalg.norm(X[:, :, None] - X[:, None], axis=-1)
    dm = np.nanmedian(np.concatenate([D(load_named(b)[::6]) for b in w]), 0)
    X = np.concatenate([load_named(b)[::20] for b in l])
    E = np.abs(D(X) - dm)
    q = np.nanpercentile(E, [50, 90], axis=0)
    F = X[np.isfinite(X).all((1, 2))]
    F = F[np.random.default_rng(0).permutation(len(F))[:400]]
    h = np.nanmedian(np.concatenate([load_named(b)[:, 0, 1] for b in w]))
    L = []
    for f in F:
        f = f @ yaw_to(f).T
        L.append((f - [f[:, 0].mean(), 0, f[:, 2].mean()]) / h)
    return s, dict(e50=q[0], e90=q[1], lib=np.array(L, np.float32), height=h, n=len(X))


if __name__ == "__main__":
    with ProcessPoolExecutor(18) as P:
        R = dict(r for r in P.map(job, range(2, 26)) if r)
    pickle.dump(R, open(W + "label_stats.pkl", "wb"))
    print("participants with labelled lifts", {k: (v["n"], len(v["lib"])) for k, v in R.items()})
    t = np.nanmedian([v["e90"] for v in R.values()], 0)
    iu = np.triu_indices(37, 1)
    print("pairs with 90%% length change under 20/30/45 mm:", [(t[iu] < x).sum() for x in (0.02, 0.03, 0.045)])
