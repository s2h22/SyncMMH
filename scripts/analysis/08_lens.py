"""One lens for all GoPros (same model and mode): average radial curve of the good setups, then refit positions."""

import pickle
import numpy as np
import pandas as pd
from concurrent.futures import ProcessPoolExecutor
from synclib import *

O = pd.read_parquet(W + "match.parquet")
O["view"] = np.where(O.mocap.fillna("").str.contains(r"1\.5"), "cv", "rv")
WALK = "s cam view file params mocap off err up lo".split()


def clips(s, cam, view):
    C = []
    N = []
    for x in O[
        (O.subject == s) & (O.cam == cam) & (O.act == "walk") & O.mocap.notna() & (O["view"] == view)
    ].itertuples():
        X = load_named(x.mocap)
        p = load_pose(cam, s, x.params, x.file)
        if X is None or p is None or len(X) < 100 or len(p[0]) < 60:
            continue
        J = joints(X)
        if np.isfinite(J).mean() >= 0.5:
            C.append((J, p[0], p[1][:, PJ]))
            N.append((x.file, x.params, x.mocap))
    return C, N


def job(a):
    (s, cam, view), lens, start = a
    C, N = clips(s, cam, view)
    if len(C) < 4:
        return a[0], None
    best = None
    # several starts: this camera's position for other participants is a good first guess
    for th0 in start[:8]:
        o = []
        for c in C:
            g = np.arange(-40, 115, 4)
            e = [
                np.nanmean(np.minimum(d, 200)) if np.isfinite(d).mean() > 0.4 else 999
                for d in (errs(c, k, th0) for k in g)
            ]
            o.append((g[int(np.argmin(e))], min(e)))
        off = np.array([x[0] for x in o], float)
        try:
            th, of = fit(C, off, th0, intr=lens, free_intr=False)
        except Exception:
            continue
        m = np.array([np.nanmedian(errs(c, k, th)) for c, k in zip(C, of)])
        q = np.median(m)
        if best is None or q < best[0]:
            best = (q, th, of, m)
        if q < 9:
            break
    if best is None:
        return a[0], None
    q, th, of, m = best
    k = m < max(12, 2 * q)
    if k.sum() >= 4:
        th, o2 = fit([c for c, z in zip(C, k) if z], of[k], th, intr=lens, free_intr=False)
        of[k] = o2
    R = [
        (s, cam, view, *n, o, np.nanmedian(errs(c, o, th)), offset_only(c, th, o, UP)[0], offset_only(c, th, o, LO)[0])
        for c, o, n in zip(C, of, N)
    ]
    return a[0], (th, R)


if __name__ == "__main__":
    Z = pickle.load(open(W + "calib_all.pkl", "rb"))
    G = {k: v[0] for k, v in Z.items() if isinstance(v, tuple) and np.median([r[7] for r in v[1]]) < 9}
    a = np.linspace(0.03, 0.95, 60)
    curve = np.array([t[0] * (a + t[3] * a**3 + t[4] * a**5) for t in G.values()])
    med = np.median(curve, 0)
    print(
        "setups used",
        len(G),
        "spread of radius at 20/35/50 deg (px, robust sd):",
        [
            (
                round(float(np.interp(np.radians(d), a, med)), 1),
                round(float(1.48 * np.median(abs(curve - med), 0)[np.argmin(abs(a - np.radians(d)))]), 1),
            )
            for d in (20, 35, 50)
        ],
    )
    A = np.c_[a, a**3, a**5]
    c = np.linalg.lstsq(A, med, rcond=None)[0]
    lens = np.array(
        [c[0], np.median([t[1] for t in G.values()]), np.median([t[2] for t in G.values()]), c[1] / c[0], c[2] / c[0]]
    )
    print("lens f,cx,cy,k1,k2", lens.round(3))
    J = []
    for s in range(2, 26):
        for cam in ("c1", "c2", "c3", "c4", "c5"):
            for v in ("rv", "cv"):
                st = [G[(q, cam, v)] for q in sorted(range(2, 26), key=lambda q: abs(q - s)) if (q, cam, v) in G]
                J.append(((s, cam, v), lens, [np.r_[lens, t[5:]] for t in st]))
    with ProcessPoolExecutor(12) as P:
        R = dict(P.map(job, J))
    # 11_superview.py reads cams.pkl; 12_cameras.py starts from cams_radial.pkl and replaces cams.pkl
    for n in ("cams.pkl", "cams_radial.pkl"):
        pickle.dump((lens, {k: v for k, v in R.items() if v}), open(W + n, "wb"))
    D = pd.DataFrame(sum([v[1] for v in R.values() if v], []), columns=WALK)
    D.to_parquet(W + "sync_walk.parquet")
    g = D.groupby(["s", "cam", "view"]).err.median()
    u = D.up - D.lo
    print(
        "setups",
        len(g),
        "err median %.1f p90 %.1f" % (g.median(), g.quantile(0.9)),
        "| upper-lower |med| %.2f p95 %.2f, <=1: %.2f <=3: %.2f"
        % (u.abs().median(), u.abs().quantile(0.95), (u.abs() <= 1).mean(), (u.abs() <= 3).mean()),
    )
    print("weak", g[g > 12].round(1).to_dict())
    print("missing", [k for k, v in R.items() if not v])
