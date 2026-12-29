"""Lifting kinematics from video pose against the same kinematics from motion capture.
Posture at the origin and destination of every lift: trunk, shoulder, elbow and knee angles, hand height, reach.
Usage: 28_kinematics.py         compute the variables (kinematics.parquet) and the summary (kinematics.json)
       28_kinematics.py stats   summary only"""

import importlib
from itertools import combinations
import json
import os
import sys
import numpy as np
import pandas as pd
from concurrent.futures import ProcessPoolExecutor
from synclib import *

r14 = importlib.import_module("14_rnle")
ONE, MULTI = r14.ONE, r14.MULTI
METHODS = (*ONE, *MULTI.values())  # one camera; the same models triangulated over all cameras
ANGLES = ("trunk", "shoulder", "elbow", "knee")
DIST = ("height", "reach")
VARS = ANGLES + DIST
SHIFTS = (1, 3, 6, 15, 30)
HEIGHTS = {"low": (-np.inf, 75), "middle": (75, 125), "high": (125, np.inf)}  # hand height by mocap, cm
VIEW3 = {"c1": "end", "c2": "diag", "c3": "diag", "c4": "side", "c5": "side"}


def angle(a, b):
    c = (a * b).sum(-1) / (np.linalg.norm(a, axis=-1) * np.linalg.norm(b, axis=-1))
    return np.degrees(np.arccos(np.clip(c, -1, 1)))


def kinematics(P, up):
    """P: (16,3) joints in metres (order of 14_rnle.NAMES), up: vertical. Angles in degrees, distances in cm"""
    up = r14.unit(up)
    wri, ank, hip, sho, elb, kne = P[:2], P[2:4], P[8:10], P[10:12], P[12:14], P[14:16]
    trunk = sho.mean(0) - hip.mean(0)
    H, V, _ = r14.variables(P, up)
    return dict(
        trunk=angle(trunk, up),  # inclination from the vertical
        shoulder=angle(elb - sho, -trunk[None]).mean(),  # upper arm away from the trunk
        elbow=180 - angle(sho - elb, wri - elb).mean(),  # flexion, 0 = straight
        knee=180 - angle(hip - kne, ank - kne).mean(),
        height=V,
        reach=H,
    )


def facing(P, th):
    """angle (deg, horizontal plane) between the way the pelvis faces and the camera: 0 = seen from the front, 180 = back"""
    hip = P[8:10].mean(0)
    f = np.cross(P[8] - P[9], r14.UPW)  # left minus right hip, crossed with the vertical
    c = camera_centre(th) - hip
    f, c = (v - r14.UPW * (v @ r14.UPW) for v in (f, c))
    return float(angle(f, c))


def job(a):
    rows, M = r14.lift_views(a)
    out = []
    for r in rows:
        for tag, (a0, a1) in dict(o=(r["start"], r["start"] + r14.WIN), d=(r["end"] - r14.WIN, r["end"])).items():
            k = {q: r[q] for q in ("s", "mocap", "src", "cam", "params", "file", "start", "end")}
            k["event"] = tag
            k["facing"] = facing(r["ref_" + tag], np.asarray(r["th"]))
            for m, up in r14.verticals(r):
                k.update({f"{m}_{v}": x for v, x in kinematics(r[f"{m}_{tag}"], up).items()})
            for sh in SHIFTS:  # the mocap itself read too late: cost of imperfect synchronisation
                P = r14.med(at(M, r["off"] + sh + r14.R2 * np.arange(a0, a1 + 1)))
                k.update({f"sh{sh}_{v}": x for v, x in kinematics(P, r14.UPW).items()})
            out.append(k)
    return out


def with_stature(D):
    """hand height and reach scaled by the participant's stature, as in decisions.py"""
    T = importlib.import_module("decisions").table(verbose=False)
    for m in ONE:
        z = (T[m + "S_Ho"] / T[m + "_Ho"]).groupby(T.s).median()
        D[m + "S_reach"] = D[m + "_reach"] * D.s.map(z)
        D[m + "S_height"] = (D[m + "_height"] - 8) * D.s.map(z) + 8
    return D


def summary(D):
    complete = D[[f"{m}_{v}" for m in ("ref", *METHODS) for v in VARS]].notna().all(axis=1)
    Q = D[complete].reset_index(drop=True)
    people = Q.s.unique()
    rows = {p: np.where(Q.s == p)[0] for p in people}
    rng = np.random.default_rng(0)
    draws = [np.concatenate([rows[p] for p in rng.choice(people, len(people))]) for _ in range(500)]
    N = dict(n=len(Q), p=len(people), views=int(len(Q[["mocap", "cam", "start"]].drop_duplicates())))
    N["range"] = {v: [float(x) for x in Q["ref_" + v].quantile([0.05, 0.5, 0.95])] for v in VARS}
    E = {}
    for m in METHODS:
        for v in VARS:
            E[m, v] = (Q[f"{m}_{v}"] - Q[f"ref_{v}"]).to_numpy()
            if v in DIST and m in ONE:
                E[m + "S", v] = (Q[f"{m}S_{v}"] - Q[f"ref_{v}"]).to_numpy()
    # offset learned from the other participants: removes constant differences such as marker versus joint centre
    subject = Q.s.to_numpy()
    C = {}
    for k, e in E.items():
        C[k] = e.copy()
        for p in people:
            C[k][subject == p] -= np.median(e[subject != p])
    for (m, v), e in E.items():
        a = np.abs(e)
        c = np.abs(C[m, v])
        ci = np.percentile([np.median(a[i]) for i in draws], [2.5, 97.5])
        est = Q[f"{m}_{v}"]
        N.setdefault(m, {})[v] = dict(
            bias=float(np.median(e)),
            mae=float(np.median(a)),
            ci=[float(x) for x in ci],
            p95=float(np.percentile(a, 95)),
            r=float(np.corrcoef(est, Q["ref_" + v])[0, 1]),
            in10=float((a <= 10).mean()),
            cor=float(np.median(c)),
            cor_ci=[float(x) for x in np.percentile([np.median(c[i]) for i in draws], [2.5, 97.5])],
            cor_in10=float((c <= 10).mean()),
            cor_height={
                h: float(np.median(c[(Q.ref_height >= x) & (Q.ref_height < y)])) for h, (x, y) in HEIGHTS.items()
            },
            height={h: float(np.median(a[(Q.ref_height >= x) & (Q.ref_height < y)])) for h, (x, y) in HEIGHTS.items()},
            view={w: float(np.median(a[Q.cam.map(VIEW3) == w])) for w in ("end", "diag", "side")},
            human=float(np.median(a[Q.src == "human"])),
        )
    N["height_n"] = {h: int(((Q.ref_height >= x) & (Q.ref_height < y)).sum()) for h, (x, y) in HEIGHTS.items()}
    N["human_n"] = int((Q.src == "human").sum())
    N["diff"] = {}
    for x, y in (*combinations(ONE, 2), *MULTI.items(), *combinations(MULTI.values(), 2)):
        for v in VARS:
            a, b = np.abs(E[x, v]), np.abs(E[y, v])
            d = [np.median(a[i]) - np.median(b[i]) for i in draws]
            N["diff"][f"{x}-{y}_{v}"] = [float(np.median(a) - np.median(b)), *map(float, np.percentile(d, [2.5, 97.5]))]
    N["shift"] = {
        str(sh): {v: [float(x) for x in (Q[f"sh{sh}_{v}"] - Q[f"ref_{v}"]).abs().quantile([0.5, 0.95])] for v in VARS}
        for sh in SHIFTS
    }
    N["pairs"] = {}
    for x, y in ((m, m + "S") for m in ONE):
        for v in DIST:
            a, b = np.abs(E[x, v]), np.abs(E[y, v])
            d = [np.median(a[i]) - np.median(b[i]) for i in draws]
            N["pairs"][f"{x}_{v}"] = [float(np.median(a) - np.median(b)), *map(float, np.percentile(d, [2.5, 97.5]))]
    ref = D[[f"ref_{v}" for v in VARS]].notna().all(axis=1)
    N["ref_n"] = int(ref.sum())
    # share of the hand heights among all postures with a height, and the errors after weighting the compared postures to it
    edges = [-np.inf, 75, 100, 125, 150, 175, np.inf]
    bins = lambda x: pd.cut(x, edges, labels=False, right=False)
    full = bins(D.ref_height.dropna()).value_counts(normalize=True).sort_index()
    used = bins(Q.ref_height).value_counts(normalize=True).sort_index()
    weight = bins(Q.ref_height).map(full / used).to_numpy()

    def weighted(e):
        i = np.argsort(e)
        c = np.cumsum(weight[i])
        return float(e[i][np.searchsorted(c, c[-1] / 2)])

    N["all_postures"] = len(D)
    N["share_height"] = dict(all=full.tolist(), used=used.tolist())
    N["median_height"] = [float(D.ref_height.median()), float(Q.ref_height.median())]
    N["weighted"] = {m: {v: weighted(np.abs(E[m, v])) for v in VARS} for m in METHODS}
    N["avail"] = {m: float(D[ref][[f"{m}_{v}" for v in VARS]].notna().all(axis=1).mean()) for m in METHODS}
    return N


if __name__ == "__main__":
    if "stats" not in sys.argv:
        with ProcessPoolExecutor(int(os.environ.get("NP", "16"))) as P:
            D = pd.DataFrame(sum(P.map(job, r14.recordings(SUBJECTS)), []))
        D.to_parquet(W + "kinematics.parquet")
    N = summary(with_stature(pd.read_parquet(W + "kinematics.parquet")))
    json.dump(N, open(W + "kinematics.json", "w"), indent=1)
    print({k: N[k] for k in ("n", "p", "views", "ref_n", "avail", "height_n", "human_n")})
    print("mocap 5th, 50th, 95th percentile", {v: [round(x) for x in N["range"][v]] for v in VARS})
    for m in (*(m + x for m in ONE for x in ("", "S")), *MULTI.values()):
        for v, x in N[m].items():
            print(
                f"{m:5s}{v:9s} bias {x['bias']:+6.1f} error {x['mae']:5.1f} [{x['ci'][0]:.1f}, {x['ci'][1]:.1f}] p95 {x['p95']:5.1f}"
                f" r {x['r']:.2f} within 10: {x['in10']:.0%} | low/mid/high {[round(y, 1) for y in x['height'].values()]}"
                f" end/diag/side {[round(y, 1) for y in x['view'].values()]} hand-labelled {x['human']:.1f}"
                f" | offset removed {x['cor']:.1f} within 10: {x['cor_in10']:.0%} by height {[round(y, 1) for y in x['cor_height'].values()]}"
            )
    print({k: [round(y, 1) for y in v] for k, v in N["diff"].items()})
    print("hand heights", N["all_postures"], N["share_height"], N["median_height"])
    print("weighted to all hand heights", {m: {v: round(y, 1) for v, y in x.items()} for m, x in N["weighted"].items()})
    for sh, x in N["shift"].items():
        print("late by", sh, {v: [round(z, 1) for z in y] for v, y in x.items()})
