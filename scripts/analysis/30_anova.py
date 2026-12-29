"""Repeated-measures ANOVA and post hoc tests on the participants' errors -> anova.json
Kinematics: median absolute error per participant and condition (log scale): model by number of cameras, and for one camera model by
hand height and model by viewing direction. Lifting equation: share of changed decisions
per participant (arcsine square-root scale). Greenhouse-Geisser corrected; paired t tests with Holm correction."""

import importlib
import json
import numpy as np
import pandas as pd
import pingouin as pg
from scipy.stats import ttest_rel
from decisions import table, common, flips, RW
from synclib import W

k28 = importlib.import_module("28_kinematics")
MIN = 3  # postures a participant needs in every condition
VIEWS = ["front", "side", "back"]
ONE, MULTI = k28.ONE, k28.MULTI


def anova(T, within):
    """T: participant s, factors, value y (already transformed)"""
    A = pg.rm_anova(
        T, dv="y", within=within if len(within) > 1 else within[0], subject="s", correction=True, effsize="np2"
    )
    return {
        r["Source"].replace(" ", ""): dict(
            F=float(r["F"]),
            df=[float(r["ddof1"] * r["eps"]), float(r["ddof2"] * r["eps"])],
            p=float(r["p_GG_corr"]) if np.isfinite(r["p_GG_corr"]) else float(r["p_unc"]),
            np2=float(r["np2"]),
        )
        for _, r in A.iterrows()
    }


def posthoc(T, factor):
    P = pg.pairwise_tests(T, dv="y", within=factor, subject="s", padjust="holm", effsize="cohen")
    p = P["p_corr"] if "p_corr" in P else P["p_unc"]
    return {f"{a}-{b}": dict(t=float(t), p=float(q), d=float(d)) for a, b, t, q, d in zip(P.A, P.B, P["T"], p, P.cohen)}


def cells(Q, v, methods, by=None):
    """median absolute error of every participant, method (and condition); only participants with all conditions"""
    keys = ["s"] + ([by] if by else [])
    n = Q.groupby(keys, observed=False).size()
    if by:
        n = n.unstack()
        Q = Q[Q.s.isin(n.index[(n >= MIN).all(axis=1)])]
    L = []
    for m in methods:
        e = (Q[f"{m}_{v}"] - Q[f"ref_{v}"]).abs().groupby([Q[k] for k in keys], observed=True).median()
        L.append(e.rename("e").reset_index().assign(method=m))
    T = pd.concat(L, ignore_index=True)
    T["y"] = np.log(T.e)
    return T


def geometric(T, by):
    g = np.exp(T.groupby(by, observed=True).y.mean())
    return {"/".join(k) if isinstance(k, tuple) else k: float(x) for k, x in g.items()}


def cross(T):
    """model x number of cameras, with simple effects. T has one row per participant and method"""
    back = {v: k for k, v in MULTI.items()}
    T = T.assign(cameras=np.where(T.method.isin(ONE), "one", "several"), method=T.method.replace(back))
    P = {m: posthoc(T[T.method == m], "cameras")["one-several"] for m in ONE}
    p = pg.multicomp([P[m]["p"] for m in ONE], method="holm")[1]
    return dict(
        n=int(T.s.nunique()),
        anova=anova(T, ["method", "cameras"]),
        models={c: posthoc(T[T.cameras == c], "method") for c in ("one", "several")},
        cameras={m: dict(P[m], p=float(q)) for m, q in zip(ONE, p)},
    )


def kinematic_tests():
    D = pd.read_parquet(W + "kinematics.parquet")
    Q = D[D[[f"{m}_{v}" for m in ("ref", *k28.METHODS) for v in k28.VARS]].notna().all(axis=1)].copy()
    Q["height"] = pd.cut(Q.ref_height, [-np.inf, 75, 125, np.inf], labels=list(k28.HEIGHTS), right=False).astype(str)
    Q["view"] = pd.cut(Q.facing, [-1, 60, 120, 181], labels=VIEWS).astype(str)
    out = {}
    for v in k28.VARS:
        T = cells(Q, v, ONE + tuple(MULTI.values()))
        out[v] = dict(cameras=cross(T))
        for by in ("height", "view"):
            T = cells(Q, v, ONE, by)
            out[v][by] = dict(
                n=int(T.s.nunique()),
                anova=anova(T, ["method", by]),
                mean=geometric(T, ["method", by]),
                posthoc={m: posthoc(T[T.method == m], by) for m in ONE},  # simple effects within every model
                models={c: posthoc(T[T[by] == c], "method") for c in T[by].unique()},
            )
    out["postures"] = {x: int((Q.view == x).sum()) for x in VIEWS}
    return out


def against_fixed(q, pool):
    """every method against one weight limit for all lifts (median of the other participants), paired over participants"""
    y = lambda e: np.arcsin(np.sqrt(pd.Series(flips(q, e)[0], index=q.index).groupby(q.s).mean()))
    base = y(q.s.map({s: pool.rw[pool.s != s].median() for s in q.s.unique()}).values)
    M = [m + x for m in ONE for x in ("", "S")] + list(MULTI.values())
    T = {m: ttest_rel(y(RW(q, m)), base) for m in M}
    out = {}
    for G in (list(ONE), [m + "S" for m in ONE], list(MULTI.values())):
        for m, p in zip(G, pg.multicomp([T[m].pvalue for m in G], method="holm")[1]):
            out[m] = dict(t=float(T[m].statistic), p=float(p))
    return out


def stature_tests(S):
    """effect of stature within every model, Holm corrected over the six models"""
    P = {m: posthoc(S[S.method == m], "stature") for m in ONE}
    p = pg.multicomp([next(iter(P[m].values()))["p"] for m in ONE], method="holm")[1]
    return {m: {k: dict(x, p=float(q)) for k, x in P[m].items()} for m, q in zip(ONE, p)}


def decision_tests():
    D = table(verbose=False)
    _, q = common(D)
    ref = D[D.valid]
    extra = dict(fixed=against_fixed(q, ref), fixed_within=against_fixed(q[q.rw > 0], ref[ref.rw > 0]))
    w = q[q.rw > 0]
    W_ = [pd.Series(flips(w, RW(w, m))[0], index=w.index).groupby(w.s).mean().rename("e").reset_index().assign(method=m) for m in ONE + tuple(MULTI.values())]
    W_ = pd.concat(W_, ignore_index=True)
    W_["y"] = np.arcsin(np.sqrt(W_.e))
    extra["within"] = cross(W_)
    rate = lambda m: pd.Series(flips(q, RW(q, m))[0], index=q.index).groupby(q.s).mean()
    f = lambda x: np.arcsin(np.sqrt(x))
    T = pd.concat(
        [rate(m).rename("e").reset_index().assign(method=m) for m in ONE + tuple(MULTI.values())], ignore_index=True
    )
    T["y"] = f(T.e)
    S = [
        rate(m + x).rename("e").reset_index().assign(method=m, stature=n)
        for m in ONE
        for x, n in (("", "no"), ("S", "yes"))
    ]
    S = pd.concat(S, ignore_index=True)
    S["y"] = f(S.e)
    return dict(
        **extra,
        n=int(T.s.nunique()),
        mean=T.groupby("method").e.mean().to_dict(),
        cameras=cross(T),
        stature=dict(
            anova=anova(S, ["method", "stature"]),
            posthoc=stature_tests(S),
            models_with_stature=posthoc(S[S.stature == "yes"], "method"),
        ),
    )


def show(A):
    return "; ".join(
        f"{k}: F({x['df'][0]:.1f},{x['df'][1]:.1f})={x['F']:.1f} p={x['p']:.2g} np2={x['np2']:.2f}"
        for k, x in A.items()
    )


if __name__ == "__main__":
    N = dict(kin=kinematic_tests(), dec=decision_tests())
    json.dump(N, open(W + "anova.json", "w"), indent=1)
    short = lambda P: {k: f"p={x['p']:.2g} d={x['d']:.2f}" for k, x in P.items()}
    for v in (*k28.VARS, "dec"):
        C = N["dec"]["cameras"] if v == "dec" else N["kin"][v]["cameras"]
        print(f"\n{v} model x cameras (n={C['n']})", show(C["anova"]), "\n   one vs several", short(C["cameras"]))
        print("   one", short(C["models"]["one"]), "\n   several", short(C["models"]["several"]))
        for by in () if v == "dec" else ("height", "view"):
            R = N["kin"][v][by]
            print(f"  {by} (n={R['n']})", show(R["anova"]))
            for m, P in R["posthoc"].items():
                print("    ", m, short(P))
    d = N["dec"]
    print("\nagainst one fixed limit: all", {m: (round(x["t"], 1), f"{x['p']:.2g}") for m, x in d["fixed"].items()})
    print("within the limits", {m: (round(x["t"], 1), f"{x['p']:.2g}") for m, x in d["fixed_within"].items()})
    print("within the limits", show(d["within"]["anova"]), short(d["within"]["cameras"]), short(d["within"]["models"]["one"]))
    print("\nstature", show(d["stature"]["anova"]), {m: short(P) for m, P in d["stature"]["posthoc"].items()})
