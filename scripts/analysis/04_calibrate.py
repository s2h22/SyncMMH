"""Camera position and lens of every participant and camera, estimated from the named walking recordings.
Usage: 04_calibrate.py 2 3 ... 25"""

import sys
import numpy as np
import pandas as pd
import pickle
from concurrent.futures import ProcessPoolExecutor
from synclib import *

O = pd.read_parquet(W + "match.parquet")
# view from the mocap file name: participant 25 camera 1 close-up trials are mislabelled 'rv' in the annotations
O["view"] = np.where(O.mocap.fillna("").str.contains(r"1\.5"), "cv", "rv")


def job(a):
    s, cam, view = a
    q = O[(O.subject == s) & (O.cam == cam) & (O.act == "walk") & O.mocap.notna() & (O["view"] == view)]
    C = []
    N = []
    for x in q.itertuples():
        X = load_named(x.mocap)
        p = load_pose(cam, s, x.params, x.file)
        if X is None or p is None or len(X) < 100 or len(p[0]) < 60:
            continue
        J = joints(X)
        if np.isfinite(J).mean() < 0.5:
            continue
        C.append((J, p[0], p[1][:, PJ]))
        N.append((x.file, x.params, x.mocap))
    if len(C) < 4:
        return a, None
    o0 = [scan(c) for c in C]
    o = np.array([k for _, k in o0], float)
    try:
        th, o = fit(C, o)
    except Exception as ex:
        return a, repr(ex)
    # drop clips that do not fit the shared camera, refit
    m = np.array([np.nanmedian(errs(c, k, th)) for c, k in zip(C, o)])
    keep = m < max(15, 2 * np.median(m))
    if keep.sum() >= 4:
        th, ok = fit([c for c, k in zip(C, keep) if k], o[keep], th)
        o[keep] = ok
    R = []
    for c, k, n in zip(C, o, N):
        up = offset_only(c, th, k, UP)[0]
        lo = offset_only(c, th, k, LO)[0]
        R.append((s, cam, view, *n, k, np.nanmedian(errs(c, k, th)), up, lo))
    # held-out clip error: fit on even clips, test on odd ones with only the offset free
    th2, _ = fit(C[::2], o[::2], th)
    ho = [offset_only(c, th2, k, UP + LO) for c, k in zip(C[1::2], o[1::2])]
    hoe = (
        np.median([np.nanmedian(errs(c, h[0], th2)) for c, h in zip(C[1::2], ho) if np.isfinite(h[0])])
        if ho
        else np.nan
    )
    return a, (th, R, hoe)


if __name__ == "__main__":
    S = list(map(int, sys.argv[1:]))
    TAG = "_".join(map(str, S)) if len(S) < 5 else "all"
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    J = [(s, c, v) for s in S for c in ("c1", "c2", "c3", "c4", "c5") for v in ("rv", "cv")]
    with ProcessPoolExecutor(20) as P:
        Z = dict(P.map(job, J))
    rows = []
    for a, z in Z.items():
        if z is None or isinstance(z, str):
            print(a, z)
            continue
        th, R, hoe = z
        rows += R
        D = pd.DataFrame(R, columns="s cam view file params mocap off err up lo".split())
        d = D.up - D.lo
        pos = camera_centre(th)
        print(
            a,
            "clips",
            len(D),
            "err %.1f px, held-out %.1f px | f %.0f k %.3f %.3f | cam xyz %s | upper-lower offset med %.2f, spread(p95 abs) %.2f"
            % (D.err.median(), hoe, th[0], th[3], th[4], np.round(pos, 2), d.median(), np.nanpercentile(abs(d), 95)),
        )
    pickle.dump(Z, open(W + "calib_%s.pkl" % TAG, "wb"))
    D = pd.DataFrame(rows, columns="s cam view file params mocap off err up lo".split())
    D.to_parquet(W + "calib_%s.parquet" % TAG)
