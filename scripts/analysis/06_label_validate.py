"""Hide the names of labelled recordings, relabel them, and count mistakes."""

import sys
import pickle
import numpy as np
from concurrent.futures import ProcessPoolExecutor
from synclib import *
from label import *
from label_stats import lists


def job(a):
    s, b, train = a
    X = load_named(b)[:3000]
    M = Model([load_named(x) for x in train], stats=pickle.load(open(W + "label_stats.pkl", "rb")), skip=s)
    r = np.random.default_rng(1)
    Y = np.full_like(X, np.nan)
    for t in range(len(X)):
        Y[t] = X[t][r.permutation(37)]  # new random order in every frame: harder than reality
    L, sc = run(M, Y)
    ref = np.concatenate([load_named(x) for x in train])
    _, swaps = vote(X, ref)
    g = np.isfinite(L[..., 0])
    has = np.isfinite(X[..., 0])
    right = g & has & (np.linalg.norm(np.nan_to_num(L) - np.nan_to_num(X), axis=-1) < 1e-4)
    ct, cl = centres(X), qc(centres(L), centres(ref))
    e = np.linalg.norm(ct - cl, axis=2) * 1000
    ok = np.isfinite(e)
    return (
        b,
        g.sum() / has.sum(),
        right.sum() / max(1, g.sum()),
        ok.sum() / np.isfinite(ct[..., 0]).sum(),
        (e[ok] < 10).mean(),
        [
            (k, round(float((x[np.isfinite(x)] < 10).mean()), 2))
            for k, x in zip(CENT, e.T)
            if np.isfinite(x).any() and (x[np.isfinite(x)] < 10).mean() < 0.97
        ],
        swaps,
    )


if __name__ == "__main__":
    J = []
    for s in map(int, sys.argv[1:]):
        g, l = lists(s)
        J += [(s, b, g[2:]) for b in g[:2]] + [(s, b, g) for b in l[:3]]
    with ProcessPoolExecutor(18) as P:
        R = list(P.map(job, J))
    print(
        "recording | marker coverage, marker correct | joint-centre coverage, joint-centre within 10 mm | weak joints | swaps in human labels"
    )
    for r in R:
        print(f"{r[0][:50]:50s} {r[1]:.3f} {r[2]:.3f} | {r[3]:.3f} {r[4]:.4f} | {r[5]} | {r[6]}")
    Z = np.array([[r[3], r[4]] for r in R if "lift" in r[0].lower()])
    print("LIFTS mean joint coverage %.3f correct %.4f" % tuple(Z.mean(0)))
