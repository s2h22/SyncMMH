"""Decision analysis shared by 15_decisions.py and 25_model_compare.py: lift table with body-size conditions, weight limits, flips."""

import importlib
import json
import numpy as np
import pandas as pd
from synclib import W

r = importlib.import_module("14_rnle")
LOADS = np.arange(1, 23.01, 0.5)
LI_EDGES = np.r_[0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1, 1.1, 1.25, 1.5, 1.75, 2, 2.5, 3]
# one camera (S: stature entered, K: body size measured by mocap), then the same models triangulated over all cameras
MODELS = (*(m + x for m in r.ONE for x in ("", "S", "K")), *r.MULTI.values())


def rescale(T, m, new, z, source=None):
    """columns of model m scaled by z; hand height is scaled without the 8 cm ankle allowance"""
    q = T if source is None else source
    for t in "od":
        T[f"{new}_H{t}"] = q[f"{m}_H{t}"] * z
        T[f"{new}_V{t}"] = (q[f"{m}_V{t}"] - 8) * z + 8
        T[f"{new}_A{t}"] = q[f"{m}_A{t}"]


def table(verbose=True):
    """rnle.parquet plus the two body-size conditions, one scale per participant and model"""
    D = pd.read_parquet(W + "rnle.parquet")
    have = [m for m in r.ONE if m + "_Lo" in D]
    say = print if verbose else (lambda *a: None)
    for m in have:
        z = (D["ref_Lo"] / D[m + "_Lo"]).groupby(D.s).transform("median")
        rescale(D, m, m + "K", z)
        say(m, "scale needed: median %.2f, range %.2f-%.2f" % (z.median(), z.min(), z.max()))
    # stature: expected trunk-plus-leg length = stature x median length-to-stature ratio of the OTHER participants,
    # so the motion capture of the person being assessed is never used
    ST = D.s.map({int(k): v for k, v in json.load(open(W + "stature.json")).items()})
    kr = D.ref_Lo.groupby(D.s).median() / ST.groupby(D.s).first()
    kk = D.s.map({s: kr.drop(s).median() for s in kr.index})
    say("length / stature: median %.3f, sd %.3f, range %.3f-%.3f" % (kr.median(), kr.std(), kr.min(), kr.max()))
    for m in have:
        z = ST * kk / D[m + "_Lo"].groupby(D.s).transform("median")
        rescale(D, m, m + "S", z)
        say(m, "stature scale: median %.2f, range %.2f-%.2f" % (z.median(), z.min(), z.max()))
    D["rw"] = RW(D, "ref")
    D["valid"] = ok(D, "ref")
    return D


def common(D):
    """models with enough results, and the lift views for which all of them have one"""
    av = [m for m in MODELS if m + "_Ho" in D and ok(D, m).sum() > 5000]
    return av, D[D.valid & np.logical_and.reduce([ok(D, m) for m in av])]


def RW(D, m, sub=None):
    g = lambda v, t: D[f"{m}_{v}{t}"] if sub is None or v in sub else D[f"ref_{v}{t}"]
    dist = (g("V", "d") - g("V", "o")).abs()
    return np.minimum(
        r.rwl(g("H", "o"), g("V", "o"), dist, g("A", "o")), r.rwl(g("H", "d"), g("V", "d"), dist, g("A", "d"))
    )


def ok(D, m):
    return D[[f"{m}_{v}{t}" for v in "HVA" for t in "od"]].notna().all(axis=1)


def flips(q, e):
    """share of loads for which the decision changes, misses a risk, raises a false alarm (per lift view)"""
    a = q.rw.values[:, None] < LOADS
    b = e[:, None] < LOADS
    return (a != b).mean(1), (a & ~b).mean(1), (~a & b).mean(1)


def attribution(q, m):
    """decisions changed when only one variable comes from the model"""
    return {v: float(flips(q, RW(q, m, v))[0].mean()) for v in "HVA"}


def flip_by_li(t, e):
    """share of wrong decisions in bins of the true lifting index"""
    mg = np.concatenate([l / np.maximum(t, 0.01) for l in LOADS])
    fl = np.concatenate([(t < l) != (e < l) for l in LOADS])
    return [float(fl[(mg >= x) & (mg < y)].mean()) for x, y in zip(LI_EDGES[:-1], LI_EDGES[1:])]
