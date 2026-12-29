"""Larger synchronized set: (1) recordings rescued with their own camera position (43), checked against sound;
(2) offsets carried by SOUND from a verified camera of the same recording to cameras whose pose-based checks failed.
The precision of (2) is measured by leaving out each verified camera in turn and predicting its offset from the others.
-> work/sync_extended_base.pkl (tiers A and B; S for a recording refitted alone and confirmed by sound) and work/sync_sound_candidates.pkl (offsets carried by sound), then 46_sync_extend_check.py
Usage: 45_sync_extend.py"""

import os
import numpy as np, pandas as pd
from synclib import *

Q = RATE_MEASURED
KEY = ["s", "cam", "act", "mocap"]
ACTS = ["lift", "push", "pull", "stand", "walk"]
LIM = 3.0  # frames: agreement required between sound and movement, and between several source cameras


def load():
    A = sync_checks(pd.read_pickle(W + "sync_group_all.pkl"))
    L = sync_checks(pd.read_pickle(W + "sync_group_all_split.pkl"))
    G = pd.concat([L, A[~A.act.isin(["lift", "sit"])]], ignore_index=True)
    G["tier"] = np.where(G.tier_A, "A", "B")
    w = pd.read_parquet(W + "sync_walk.parquet").assign(act="walk")
    u = (w.up - w.lo).abs()
    w["accepted"] = (w.err < 10) & (u <= 3)
    w["tier"] = np.where((w.err < 10) & (u <= 1), "A", "B")
    G = pd.concat([G, w.assign(th=None)], ignore_index=True)
    R = pd.read_pickle(W + "sync_rescue.pkl")
    R = sync_checks(R[R.status.isna()] if "status" in R else R)
    D = pd.read_parquet(W + "audio_pairs.parquet")
    D = D[D.sound.notna()]
    D = pd.concat([D, D.rename(columns=dict(a="b", b="a")).assign(sound=-D.sound)], ignore_index=True)  # both directions
    return G, R, D, w[~w.accepted]


def bias(D, off):
    """sound minus movement per participant and camera pair, from pairs where both cameras are verified (audio delay of a unit)"""
    d = D.assign(oa=[off.get((m, a)) for m, a in zip(D.mocap, D.a)], ob=[off.get((m, b)) for m, b in zip(D.mocap, D.b)]).dropna(subset=["oa", "ob"])
    d["res"] = d.sound - (d.ob - d.oa) / Q
    g = d.groupby(["s", "a", "b"]).res
    B = g.median()[g.size() >= 3]
    return d, B


def predict(D, off, B, target, exclude=()):
    """offset of camera `cam` in recording `mocap` from every verified camera with a sound lag: list of estimates"""
    out = {}
    for r in D.itertuples():
        k = (r.mocap, r.a)
        if k in target and (r.mocap, r.b) in off and (r.mocap, r.b) not in exclude:
            b = B.get((r.s, r.a, r.b), np.nan)
            if np.isfinite(b):
                out.setdefault(k, []).append(off[r.mocap, r.b] - Q * (r.sound - b))
    return out


if __name__ == "__main__":
    G, R, D, WK = load()
    acc = G[G.accepted]
    off = {(m, c): o for m, c, o in zip(acc.mocap, acc.cam, acc.off)}
    d, B = bias(D, off)
    print("verified pairs with sound", len(d) // 2, "| |sound - movement| median %.2f p95 %.2f frames" % (d.res.abs().median(), d.res.abs().quantile(0.95)))
    print("pair bias (frames): |median| %.2f, max %.2f, pairs with |bias|>2: %d of %d" % (B.abs().median(), B.abs().max(), (B.abs() > 2).sum() // 2, len(B) // 2))
    # leave one verified camera out: precision of an offset carried by sound
    loo = []
    for (m, c), o in off.items():
        p = predict(D[(D.mocap == m) & (D.a == c)], off, B, {(m, c)})
        if (m, c) in p:
            e = np.array(p[m, c])
            loo.append((m, c, np.median(e) - o, np.ptp(e), len(e)))
    T = pd.DataFrame(loo, columns=["mocap", "cam", "err", "spread", "n"]).merge(acc[["mocap", "cam", "act"]], on=["mocap", "cam"])
    a = T.err.abs()
    print("leave-one-out, sound-carried offset against movement: n %d, median %.2f, p95 %.2f, within 1: %.3f, within 3: %.3f" % (len(T), a.median(), a.quantile(0.95), (a <= 1).mean(), (a <= 3).mean()))
    print(T.assign(a=a, ok3=a <= 3).groupby("act").agg(n=("a", "size"), med=("a", "median"), p95=("a", lambda x: x.quantile(0.95)), within3=("ok3", "mean")).round(2).to_string())
    t2 = T[T.n >= 2]
    print("with >=2 source cameras: n %d; sources agree within %.0f frames: %.3f; then |err| p95 %.2f, within 3: %.3f" % (len(t2), LIM, (t2.spread <= LIM).mean(), t2[t2.spread <= LIM].err.abs().quantile(0.95), (t2[t2.spread <= LIM].err.abs() <= 3).mean()))
    # (1) rescued recordings against sound
    res = R[R.accepted & ~pd.MultiIndex.from_frame(R[["mocap", "cam"]]).isin(list(off))]
    pr = predict(D, off, B, set(zip(res.mocap, res.cam)))
    res = res.assign(snd=[np.median(pr[k]) if k in pr else np.nan for k in zip(res.mocap, res.cam)])
    res["d"] = (res.off - res.snd).abs()
    c = res.dropna(subset=["d"])
    print("rescued", len(res), "checked by sound", len(c), "agree within 3 frames %.3f, median %.2f" % ((c.d <= LIM).mean(), c.d.median()))
    print(c.assign(ok=c.d <= LIM).groupby("act").agg(n=("ok", "size"), ok=("ok", "sum"), med=("d", "median")).round(2).to_string())
    keep = res[(res.d <= LIM)].assign(how="own camera, confirmed by sound")
    keep = keep.assign(tier=np.where(keep.tier_A, "A", "B"))
    off2 = {**off, **{(m, c): o for m, c, o in zip(keep.mocap, keep.cam, keep.off)}}
    # (2) every remaining camera of a recording with a verified camera: two independent estimates must agree
    M = pd.read_parquet(W + "match.parquet")
    M = M[M.mocap.notna() & M.act.isin(ACTS)].drop_duplicates(["act", "mocap", "cam"])
    todo = {(m, c) for m, c in zip(M.mocap, M.cam) if (m, c) not in off2}
    own = {}  # movement-based offsets that failed the checks: from the group fit and from the own-camera fit
    for T_ in (G, R, WK):
        for m, c, o in zip(T_.mocap, T_.cam, T_.off):
            if (m, c) in todo and np.isfinite(o):
                own.setdefault((m, c), []).append(o)
    pr = predict(D, off2, B, todo)
    rows = []
    for (m, c), e in pr.items():
        e = np.array(e)
        if len(e) == 1 or np.ptp(e) <= LIM:
            rows.append((m, c, float(np.median(e)), len(e)))
    S = pd.DataFrame(rows, columns=["mocap", "cam", "off", "sources"])
    print("remaining views", len(todo), "| with a sound path to a verified camera", len(pr), "| sound estimates usable", len(S))
    # (3) recordings without a verified camera: two cameras whose failed movement offsets agree with their sound lag
    truth = {k: float(np.median(v)) for k, v in pr.items()}
    best = {k: v for k, v in own.items()}
    pairs = []
    for r in D[D.a < D.b].itertuples():
        ka, kb = (r.mocap, r.a), (r.mocap, r.b)
        b = B.get((r.s, r.a, r.b), np.nan)
        if ka in best and kb in best and np.isfinite(b):
            for oa in best[ka]:
                for ob in best[kb]:
                    if abs((r.sound - b) - (ob - oa) / Q) <= 1.0:
                        pairs.append((ka, oa, kb, ob))
    chk = [abs(o - truth[k]) for ka, oa, kb, ob in pairs for k, o in ((ka, oa), (kb, ob)) if k in truth]
    chk = np.array(chk)
    print("failed pairs agreeing with sound within 1 frame:", len(pairs), "| of their offsets with a known value %d, within 3 frames %.3f" % (len(chk), (chk <= LIM).mean() if len(chk) else np.nan))
    done = set()
    P = {}
    for ka, oa, kb, ob in pairs:
        for k, o in ((ka, oa), (kb, ob)):
            if k not in done and k[0] not in {m for m, _ in off2}:
                P.setdefault(k, []).append(o)
    P = pd.DataFrame([(m, c, float(np.median(o)), "two cameras agree through sound") for (m, c), o in P.items() if np.ptp(o) <= LIM], columns=["mocap", "cam", "off", "how"])
    print("recordings without a verified camera: views that would be gained", len(P), "(not used: less reliable than the sound path)")
    S = S.merge(M[["mocap", "cam", "act", "subject"]].rename(columns=dict(subject="s")), on=["mocap", "cam"])
    gth = {(m, c): t for m, c, t in zip(G.mocap, G.cam, G.th)}
    S["th"] = [gth.get(k) for k in zip(S.mocap, S.cam)]
    wk = {(m, c): (o, e) for m, c, o, e in zip(WK.mocap, WK.cam, WK.off, WK.err)}
    S["walk_off"] = [wk.get(k, (np.nan, np.nan))[0] for k in zip(S.mocap, S.cam)]
    S["walk_err"] = [wk.get(k, (np.nan, np.nan))[1] for k in zip(S.mocap, S.cam)]
    base = acc.assign(how="movement")
    X = pd.concat([base, keep.assign(tier="S")], ignore_index=True)
    X["e"] = X.err_even.fillna(X.err)
    X = X[KEY + ["off", "th", "tier", "how", "e"]]
    assert not X.duplicated(["mocap", "cam"]).any()
    X.to_pickle(W + "sync_extended_base.pkl")
    S.to_pickle(W + "sync_sound_candidates.pkl")  # offsets carried by sound: 46_sync_extend_check.py decides
    print(X.groupby(["act", "how"]).size().unstack(fill_value=0).T.to_string())
    print("candidates", S.groupby("act").size().to_dict())
