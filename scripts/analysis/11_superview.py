"""One SuperView lens for all cameras: global bundle adjustment over walking trials (Schur complement).
Global: f,cx,cy,k1,k2,stretch(3). Local: position (6) and one time offset per clip. A third of the setups is held out.
"""

import pickle
import importlib
import numpy as np
import pandas as pd
from concurrent.futures import ProcessPoolExecutor
import synclib
from synclib import *

L8 = importlib.import_module("08_lens")
S0 = np.array([700, 960, 540, 0.1, 0.1, 1, 0.1, 0.1])


def pred(g, l, D):
    synclib.SV = g[5:8]
    th = np.r_[g[:5], l[:6]]
    return np.concatenate(
        [
            (project(np.nan_to_num(at(c[0], o + RATE * c[1]).reshape(-1, 3)), th).reshape(-1, 8, 2) - c[2]).ravel()
            for c, o in zip(D, l[6:])
        ]
    )


def mask(D, l):
    return np.concatenate(
        [np.repeat(np.isfinite(at(c[0], o + RATE * c[1])).all(2).ravel(), 2) for c, o in zip(D, l[6:])]
    )


def local(a):
    g, l, D, full = a
    base = pred(g, l, D)
    m = mask(D, l)
    r = np.where(m, base, 0)
    n = np.hypot(r[::2], r[1::2])
    w = np.repeat(1 / np.sqrt(1 + (n / 8) ** 2), 2) * m
    hl = np.r_[np.full(3, 1e-4), np.full(3, 1e-3)]
    Jl = np.stack([(pred(g, l + np.eye(len(l))[i] * hl[i], D) - base) / hl[i] for i in range(6)], 1)
    Jo = np.zeros((len(r), len(l) - 6))
    k = 0
    p2 = l.copy()
    p2[6:] += 0.05
    q = (pred(g, p2, D) - base) / 0.05
    for i, c in enumerate(D):
        z = c[2].size
        Jo[k : k + z, i] = q[k : k + z]
        k += z
    Jl = np.nan_to_num(np.c_[Jl, Jo]) * w[:, None]
    r = r * w
    e = np.median(n[m[::2]])
    Jg = (
        np.nan_to_num(np.stack([(pred(g + np.eye(8)[i] * S0[i] * 1e-4, l, D) - base) / 1e-4 for i in range(8)], 1))
        * w[:, None]
        if full
        else None
    )
    return Jl, Jg, r, e


def step_local(a):
    g, l, D, n = a
    for _ in range(n):
        J, _, r, e = local((g, l, D, False))
        H = J.T @ J
        l = l - np.linalg.solve(H + 1e-3 * np.diag(np.diag(H)) + 1e-9 * np.eye(len(H)), J.T @ r)
    return l, local((g, l, D, False))[3]


def schur(a):
    g, l, D = a
    Jl, Jg, r, e = local((g, l, D, True))
    H = Jl.T @ Jl
    H = H + 1e-3 * np.diag(np.diag(H)) + 1e-9 * np.eye(len(H))
    B = Jl.T @ Jg
    X = np.linalg.solve(H, np.c_[B, Jl.T @ r])
    return Jg.T @ Jg - B.T @ X[:, :8], Jg.T @ r - B.T @ X[:, 8], X, e


def load(k):
    C, N = L8.clips(*k)
    return [(c[0], c[1][::6], c[2][::6]) for c in C], N


if __name__ == "__main__":
    md = pd.read_parquet(W + "camera_mode.parquet")
    wide = set(map(tuple, md[md["mode"] != "S"][["cam", "file"]].values))
    lens, CS = pickle.load(open(W + "cams.pkl", "rb"))
    Dw = pd.read_parquet(W + "sync_walk.parquet")
    er = Dw.groupby(["s", "cam", "view"]).err.median()
    keys = [k for k in CS if er[k] < 13]
    P = ProcessPoolExecutor(10)
    data = dict(zip(keys, P.map(load, keys)))
    T = []
    for k in keys:
        D, N = data[k]
        off = {(r[3], r[5]): r[6] for r in CS[k][1]}
        j = [i for i, n in enumerate(N) if (n[0], n[2]) in off and (k[1], n[0]) not in wide]
        if len(j) >= 4:
            T.append([k, [D[i] for i in j], np.r_[CS[k][0][5:11], [off[N[i][0], N[i][2]] for i in j]]])
    ix = np.random.default_rng(0).permutation(len(T))
    hold = set(ix[: len(T) // 3])
    tr = [t for i, t in enumerate(T) if i not in hold]
    te = [t for i, t in enumerate(T) if i in hold]
    print("train", len(tr), "held-out setups", len(te))
    g0 = np.r_[lens, 1.0, 0, 0]

    def run(g, free, it=25):
        ls = [t[2].copy() for t in tr]
        mask_ = np.array(free)
        for n in range(it):
            R = list(P.map(schur, [(g, l, t[1]) for l, t in zip(ls, tr)]))
            H = sum(r[0] for r in R)
            b = sum(r[1] for r in R)
            d = np.zeros(8)
            H = H[np.ix_(mask_, mask_)]
            d[mask_] = np.linalg.solve(H + 1e-6 * np.diag(np.diag(H)), b[mask_])
            d = np.clip(d, -0.3, 0.3)
            g = g - d * S0
            ls = [l - (r[2][:, 8] - r[2][:, :8] @ d) for l, r in zip(ls, R)]
            if n % 6 == 0:
                print(n, "median err %.2f" % np.median([r[3] for r in R]), g.round(3), flush=True)
        H = list(P.map(step_local, [(g, t[2], t[1], 10) for t in te]))
        return g, np.array([h[1] for h in H])

    a, ea = run(g0, [0, 1, 2, 3, 4])
    print("RADIAL only, held-out setups: median %.2f px" % np.median(ea))
    b, eb = run(np.r_[a[:5], 1.0, 0, 0], list(range(8)))
    print("SUPERVIEW, held-out setups: median %.2f px; better in %d of %d" % (np.median(eb), (eb < ea).sum(), len(eb)))
    np.save(W + "superview.npy", b)
    x = np.radians([10, 20, 30, 40, 50, 60])
    r = b[0] * x * (1 + b[3] * x**2 + b[4] * x**4)
    v = (r / 960) ** 2
    print(
        "angle 10..60 deg: vertical px",
        r.round(0),
        "horizontal px",
        (r * b[5] * (1 + b[6] * v + b[7] * v * v)).round(0),
    )
