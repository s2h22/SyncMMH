"""Second attempt for recordings that failed the grouped synchronization (10_sync_group.py): each failed recording gets its
own camera position, started from the group's camera, the accepted cameras of the same participant and camera, and the
direct solution. Same held-out and arm/leg checks, same tiers. Writes work/sync_rescue.pkl; changes no other file.
Usage: 43_sync_rescue.py [activities]   (run from repo/release_code, SYNCMMH_WORK set)"""

import sys, os, importlib
import numpy as np, pandas as pd
from concurrent.futures import ProcessPoolExecutor
from synclib import *

g = importlib.import_module("10_sync_group")
ACTS = sys.argv[1:] or ["lift", "push", "pull", "stand"]
A = sync_checks(pd.read_pickle(W + "sync_group_all.pkl"))
L = sync_checks(pd.read_pickle(W + "sync_group_all_split.pkl"))
OLD = pd.concat([L, A[A.act != "lift"]], ignore_index=True)
OLD = OLD[OLD.act.isin(ACTS)]
GOOD = {}
for (s, cam), q in OLD[OLD.accepted].groupby(["s", "cam"]):
    t = np.unique(np.round(np.array(q.th.tolist()), 3), axis=0)
    GOOD[int(s), cam] = [(f"acc{i}", x) for i, x in enumerate(t[:6])]
OWN = {}
base = g.sl.cands
g.sl.cands = lambda s, cam: OWN.get((s, cam), []) + GOOD.get((s, cam), []) + base(s, cam)


def one(a):
    s, cam, grp, rec, th = a
    OWN[s, cam] = [("group", np.asarray(th))] if th is not None else []
    return g.job((s, cam, grp, [rec]))


if __name__ == "__main__":
    D = g.O[g.O.mocap.notna() & g.O.act.isin(ACTS)]
    F = {(int(k[0]), k[1], k[2], k[3]): list(dict.fromkeys(zip(x.file, x.params))) for k, x in D.groupby(["subject", "cam", "act", "mocap"])}
    done = {(int(r.s), r.cam, r.act, r.mocap): r for r in OLD.itertuples()}
    J = []
    for k, files in F.items():
        r = done.get(k)
        if r is not None and r.accepted:
            continue
        th = r.th if r is not None and isinstance(r.th, list) else None
        J.append((k[0], k[1], "single", (k[2], k[3], files), th))
    print("recordings to retry", len(J), pd.Series([j[3][0] for j in J]).value_counts().to_dict(), flush=True)
    with ProcessPoolExecutor(int(os.environ.get("NP", "6"))) as P:
        R = pd.DataFrame(sum(P.map(one, J, chunksize=2), []))
    R.to_pickle(W + "sync_rescue.pkl")
    if "status" in R:
        print("errors", R.status.notna().sum())
        R = R[R.status.isna()]
    R = sync_checks(R)
    print(R.groupby("act").agg(n=("off", "size"), A=("tier_A", "sum"), AB=("accepted", "sum"), err=("err_even", "median"), ho=("ho", "median")).round(2).to_string())
