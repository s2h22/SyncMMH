"""Time between the cameras of every recording from SOUND (GCC-PHAT), for all activities. Uses no pose and no sync result.
-> work/audio_pairs.parquet: one row per recording and camera pair; sound = frame of camera a minus frame of camera b
at the same instant (video frames), NaN when the windows disagree. Needs the videos.
Usage: 44_audio_pairs.py [activities]"""

import sys, os, importlib, itertools
import numpy as np, pandas as pd
from concurrent.futures import ProcessPoolExecutor
from synclib import *

au = importlib.import_module("21_audio_lift")
SR = au.SR


def windows(n):
    """start times and length (s) of the sound windows for a video of n seconds"""
    if n >= 70:
        return np.linspace(15, n - 45, 6), 25.0
    w = float(np.clip(n - 1.5, 3, 10))
    return np.linspace(0.5, max(0.6, n - w - 0.5), 4), w


def job(a):
    s, act, mo, C = a
    out = []
    try:
        T, w = windows(min(c[2] for c in C) / FPS)
        S = {c[0]: [au.sound(c[0], c[1], t, w) for t in T] for c in C}
        for x, y in itertools.combinations(C, 2):
            L = [au.lag(p, q, mx=min(3.0, w / 2)) for p, q in zip(S[x[0]], S[y[0]]) if min(len(p), len(q)) > 0.8 * w * SR]
            v = np.array([l[0] for l in L])
            ok = np.abs(v - np.median(v)) < 0.012 if len(v) else np.zeros(0, bool)
            good = len(v) >= 3 and ok.sum() >= max(3, len(v) - 2)
            out.append(dict(s=s, act=act, mocap=mo, a=x[0], b=y[0], sound=float(np.median(v[ok]) * FPS) if good else np.nan,
                            n=len(v), agree=int(ok.sum()), peak=float(np.median([l[1] for l in L])) if L else np.nan, window=w))
    except Exception as e:
        out.append(dict(s=s, act=act, mocap=mo, err=repr(e)[:100]))
    return out


if __name__ == "__main__":
    ACTS = sys.argv[1:] or ["lift", "push", "pull", "stand", "walk"]
    O = pd.read_parquet(W + "match.parquet")
    O = O[O.mocap.notna() & O.act.isin(ACTS)].drop_duplicates(["act", "mocap", "cam"])
    J = [(int(g.subject.iloc[0]), k[0], k[1], list(zip(g.cam, g.file, g.vframes))) for k, g in O.groupby(["act", "mocap"]) if len(g) >= 2]
    print("recordings", len(J), flush=True)
    with ProcessPoolExecutor(int(os.environ.get("NP", "6"))) as P:
        D = pd.DataFrame(sum(P.map(job, J, chunksize=4), []))
    D.to_parquet(W + "audio_pairs.parquet")
    if "err" in D:
        print("errors", D.err.notna().sum(), D.err.dropna().unique()[:3])
        D = D[D.err.isna()]
    print(D.groupby("act").agg(pairs=("sound", "size"), decided=("sound", lambda x: x.notna().mean())).round(2).to_string())
