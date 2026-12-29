"""Joint sync: all recordings of one participant, camera and activity group share ONE camera position.
Fit on odd time blocks, measure offsets on even blocks (held out). Many starting positions, incl. direct linear solution.
"""

import sys
import os
import importlib
import numpy as np
import pandas as pd
from concurrent.futures import ProcessPoolExecutor
from synclib import *
import synclib

sl = importlib.import_module("09_sync_lift")
O, CS, LENS = sl.O, sl.CS, sl.LENS
GRP = {"lift": "lift", "push": "pushpull", "pull": "pushpull", "sit": "chair", "stand": "chair"}
synclib.RATE = RATE_MEASURED  # at(), errs(), fit() and scan() in synclib now use the measured clock rate
G4 = np.arange(-60, 140, 4.0)


def thin(c, n):
    k = np.unique(np.linspace(0, len(c[1]) - 1, min(n, len(c[1]))).astype(int))
    return c[0], c[1][k], c[2][k]


def refine(c, th, o, h=8, js=slice(None)):
    return sl.best(c, np.arange(o - h, o + h + 0.1, 0.5), th, js)


def solve(C, starts):
    S = [thin(c, 120) for c in C]
    M = [thin(c, 400) for c in C]
    R = []
    for name, th in starts:
        o = []
        e = []
        for c in S:
            y = sl.curve(c, G4, th)
            k = int(np.nanargmin(y)) if np.isfinite(y).any() else len(G4) // 2
            o.append(G4[k])
            e.append(np.nanmin(y) if np.isfinite(y).any() else 80)
        R.append((np.mean(e), name, th, np.array(o)))
    best = None
    for e0, name, th, o in sorted(R, key=lambda r: r[0])[:3]:
        try:
            for _ in range(2):
                m = np.array([np.nanmedian(errs(c, a, th)) for c, a in zip(S, o)])
                k = m <= np.nanmedian(m) * 1.5 + 3
                th, o2 = fit([c for c, z in zip(M, k) if z], o[k], th, intr=th[:5], free_intr=False)
                o = o.copy()
                o[k] = o2
                for i, c in enumerate(S):
                    y = sl.curve(c, G4, th)
                    if np.isfinite(y).any():
                        g = G4[int(np.nanargmin(y))]
                        if abs(g - o[i]) > 6:
                            o[i] = g
            q = np.nanmedian([np.nanmedian(errs(c, a, th)) for c, a in zip(M, o)])
        except Exception:
            continue
        if best is None or q < best[0]:
            best = (q, name, th, o)
        if q < 6:
            break
    return best


def job(a):
    s, cam, grp, recs = a
    C = []
    N = []
    try:
        for act, mo, files in recs:
            J, src = sl.mocap(mo)
            P = load_pose_joined(cam, s, files)
            if J is None or P is None or np.isfinite(J).mean() < 0.3:
                continue
            t, u = P
            if len(t) < 60:
                continue
            nb = int(np.clip(len(t) // 250, 4, 16))
            C.append(((J, t, u), np.arange(len(t)) * nb // len(t), nb))
            N.append((act, mo, src))
        if not C:
            return []
        sub = lambda c, m: (c[0], c[1][m], c[2][m])
        odd = [sub(c, b % 2 == 1) for c, b, _ in C]
        ev = [sub(c, b % 2 == 0) for c, b, _ in C]
        st = sl.cands(s, cam)
        for q in sorted(range(2, 26), key=lambda q: abs(q - s)):
            for v in ("rv", "cv"):
                if q != s and (q, cam, v) in CS and len(st) < 14:
                    st.append((f"{v}@{q}", CS[(q, cam, v)][0]))
        for c in sorted(odd, key=lambda c: -len(c[1]))[:3]:
            z = thin(c, 300)
            e, o = scan(z)
            try:
                th, _ = fit([z], np.array([float(o)]), None, intr=LENS, free_intr=False)
                st.append(("direct", np.r_[LENS, th[5:]]))
            except Exception:
                pass
        r = solve(odd, st)
        if r is None:
            return []
        q, name, th, o = r
        out = []
        for (c, b, nb), e, oi, n in zip(C, ev, o, N):
            e_ = thin(e, 600)
            f = thin(c, 900)
            he = refine(e_, th, oi)[0]
            bl = []
            for k in range(nb):
                m = np.where(b == k)[0]
                z = thin((c[0], c[1][m], c[2][m]), 200)
                bl.append((float(c[1][m].mean()), refine(z, th, oi)[0], k % 2))
            B = np.array(bl)
            w = np.isfinite(B[:, 1])
            out.append(
                dict(
                    s=s,
                    cam=cam,
                    grp=grp,
                    act=n[0],
                    mocap=n[1],
                    src=n[2],
                    start=name,
                    off=float(refine(f, th, oi)[0]),
                    off_odd=float(oi),
                    off_even=float(he),
                    err_even=float(np.nanmedian(errs(e_, oi, th))),
                    up=refine(f, th, oi, js=UP)[0],
                    lo=refine(f, th, oi, js=LO)[0],
                    blk_ok=w.mean(),
                    frames=len(c[1]),
                    th=th.tolist(),
                    blocks=B.ravel().tolist(),
                )
            )
        return out
    except Exception as e:
        return [dict(s=s, cam=cam, grp=grp, status=repr(e)[:150])]


if __name__ == "__main__":
    S = [int(x) for x in sys.argv[1:]] or list(range(2, 26))
    D = O[O.mocap.notna() & (O.act != "walk") & O.subject.isin(S)].copy()
    D["grp"] = D.act.map(GRP)
    J = []
    SPLIT = bool(
        os.environ.get("SPLIT")
    )  # cameras were moved between box sizes / shelf layouts: one position per size and layout
    if SPLIT:
        D = D[D.act == "lift"]
        D["grp"] = "lift_" + D.params.str[0] + D.params.str[-2]
    for k, g in D.groupby(["subject", "cam", "grp"]):
        J.append(
            (
                int(k[0]),
                k[1],
                k[2],
                [(a, m, list(dict.fromkeys(zip(x.file, x.params)))) for (a, m), x in g.groupby(["act", "mocap"])],
            )
        )
    with ProcessPoolExecutor(int(os.environ.get("NP", "10"))) as P:
        R = pd.DataFrame(sum(P.map(job, J), []))
    tag = "all" if len(S) > 5 else "_".join(map(str, S))
    R.to_pickle(W + f"sync_group_{tag}" + ("_split" if SPLIT else "") + ".pkl")
    if "status" in R:
        print(R[R.status.notna()][["s", "cam", "grp", "status"]].to_string())
        R = R[R.status.isna()]
    R = sync_checks(R)
    print(
        R.groupby("act")
        .agg(
            n=("off", "size"),
            err=("err_even", "median"),
            ho=("ho", "median"),
            ho95=("ho", lambda x: x.quantile(0.95)),
            undet=("ho", lambda x: x.isna().mean()),
            ul=("ul", "median"),
            ul95=("ul", lambda x: x.quantile(0.95)),
            A=("ho", lambda x: (x <= 1).mean()),
            B=("ho", lambda x: (x <= 3).mean()),
        )
        .round(2)
        .to_string()
    )
    print(
        R.groupby(["s", "cam", "grp"])
        .agg(
            n=("off", "size"),
            err=("err_even", "median"),
            ho=("ho", "median"),
            ul=("ul", "median"),
            start=("start", "first"),
        )
        .round(2)
        .to_string()
    )
    # cameras are separate clocks, so compare nothing across them here; see 21_audio_lift.py for sound
