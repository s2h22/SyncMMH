"""Independent check of the lift sync: camera-to-camera time from SOUND (GCC-PHAT) against the time implied by the mocap sync.
Sound search covers +-3 s and never uses the sync result. Several windows per pair must agree, else 'undecided'."""

import sys
import itertools
import numpy as np
import pandas as pd
import av
from concurrent.futures import ProcessPoolExecutor
from synclib import *

R2 = RATE_MEASURED
SR = 16000


def sound(cam, f, t0, dur):
    with av.open(f"{RAW}{cam}/{f}.MP4") as c:
        s = c.streams.audio[0]
        v = c.streams.video[0]
        v0 = float((v.start_time or 0) * v.time_base)
        c.seek(int((t0 - 0.5 + v0) / s.time_base), stream=s)
        rs = av.AudioResampler(format="flt", layout="mono", rate=SR)
        X = []
        b = None
        for fr in c.decode(s):
            t = float(fr.pts * s.time_base) - v0
            if b is None:
                b = t
            for q in rs.resample(fr):
                X.append(q.to_ndarray()[0])
            if t > t0 + dur + 0.5:
                break
    x = np.concatenate(X)
    i = int(round((t0 - b) * SR))
    return x[max(i, 0) : max(i, 0) + int(dur * SR)]


def lag(a, b, mx=3.0):
    n = 2 ** int(np.ceil(np.log2(len(a) + len(b))))
    A, B = np.fft.rfft(a * np.hanning(len(a)), n), np.fft.rfft(b * np.hanning(len(b)), n)
    f = np.fft.rfftfreq(n, 1 / SR)
    X = A * np.conj(B)
    X /= np.abs(X) + 1e-12
    X[(f < 300) | (f > 5000)] = 0
    r = np.fft.irfft(X, n)
    m = int(mx * SR)
    r = np.r_[r[-m:], r[: m + 1]]
    r = np.convolve(np.abs(r), np.hanning(33), "same")
    k = int(np.argmax(r))
    q = r.copy()
    q[max(0, k - 400) : k + 400] = 0
    return (k - m) / SR, r[k] / q.max()


def job(a):
    s, mo, C = a
    out = []
    try:
        n = min(c[2] for c in C) / FPS
        W_ = np.linspace(15, max(16, n - 45), 6)
        S = {c[0]: [sound(c[0], c[1], t, 25) for t in W_] for c in C}
        for x, y in itertools.combinations(C, 2):
            L = [lag(p, q) for p, q in zip(S[x[0]], S[y[0]]) if len(p) > 20 * SR and len(q) > 20 * SR]
            if len(L) < 4:
                continue
            v = np.array([l[0] for l in L])
            m = np.median(v)
            ok = np.abs(v - m) < 0.012
            snd = np.median(v[ok]) if ok.sum() >= 4 else np.nan
            # same moment T: off+R2*f equal in both cameras; near the middle of the recording
            T = x[3] + R2 * (W_.mean() + 12) * FPS
            out.append(dict(s=s, mocap=mo, a=x[0], b=y[0], sound=snd * FPS, sync=((T - x[3]) / R2 - (T - y[3]) / R2)))
    except Exception as e:
        out.append(dict(s=s, mocap=mo, err=repr(e)[:100]))
    return out


if __name__ == "__main__":
    R = pd.read_pickle(W + "sync_group_all_split.pkl")
    R = sync_checks(R)
    R = R[(R.act == "lift") & R.accepted]
    O = pd.read_parquet(W + "match.parquet")
    O = O[O.act == "lift"].set_index(["mocap", "cam"])
    O = O[~O.index.duplicated(keep=False)]
    J = []
    for (s, mo), g in R.groupby(["s", "mocap"]):
        C = [
            (r.cam, O.file[(mo, r.cam)], O.vframes[(mo, r.cam)], r.off)
            for r in g.itertuples()
            if (mo, r.cam) in O.index
        ]
        if len(C) >= 2:
            J.append((int(s), mo, C))
    J = [
        J[i] for i in np.random.default_rng(0).permutation(len(J))[: int(sys.argv[1]) if len(sys.argv) > 1 else len(J)]
    ]
    with ProcessPoolExecutor(6) as P:
        D = pd.DataFrame(sum(P.map(job, J), []))
    D.to_parquet(W + "audio_lift.parquet")
    if "err" in D:
        print("errors", D.err.notna().sum(), D.err.dropna().unique()[:3])
        D = D[D.err.isna()]
    q = D.dropna(subset=["sound"]).copy()
    q["d"] = q.sound - q.sync
    a = q.d.abs()
    print("recordings", len(J), "pairs", len(D), "decided by sound", len(q), "participants", q.s.nunique())
    if len(q):
        print(
            "sound minus sync (frames): median %+.2f, |median| %.2f, p95 %.2f, <=1 %.2f, <=2 %.2f, <=3 %.2f"
            % (q.d.median(), a.median(), a.quantile(0.95), (a <= 1).mean(), (a <= 2).mean(), (a <= 3).mean())
        )
        print("corr", np.corrcoef(q.sound, q.sync)[0, 1].round(4))
        print(q[a > 5].round(1).head(12).to_string())
