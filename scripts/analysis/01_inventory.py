"""Inventory of every video, annotation and mocap recording (the raw data are only read)."""

import os
import re
from concurrent.futures import ThreadPoolExecutor, ProcessPoolExecutor
import av
import numpy as np
import pandas as pd
from paths import WORK, RAW

M = RAW.rstrip("/")
W = WORK.rstrip("/")


def video(a):
    cam, f = a
    p = f"{M}/{cam}/{f}"
    try:
        with av.open(p) as c:
            v = c.streams.video[0]
            return dict(
                cam=cam,
                file=f[:-4],
                frames=v.frames,
                fps=float(v.average_rate),
                w=v.width,
                h=v.height,
                created=c.metadata.get("creation_time"),
                timecode=v.metadata.get("timecode"),
                mtime=os.path.getmtime(p),
                err="",
            )
    except Exception as e:
        return dict(cam=cam, file=f[:-4], err=repr(e)[:80])


def mocap(f):
    p = f"{M}/mts_trc/{f}"
    un = "Unnamed" in f
    try:
        with open(p, encoding="latin1") as h:
            L = [next(h) for _ in range(5)]
            n = int(L[2].split("\t")[2])
            fin = []
            cnt = []
            step = max(1, n // 400)
            for k, l in enumerate(h):
                c = l.rstrip("\n").split("\t")
                if len(c) < 3 or not c[0].strip().isdigit():
                    continue
                fin.append(int(c[0]))
                if k % step == 0:
                    x = c[2:]
                    x = x if un else x[:111]
                    cnt.append(sum(1 for q in x[::3] if q.strip()))
        return dict(
            file=f,
            unnamed=un,
            nframes=n,
            rows=len(fin),
            markers_med=float(np.median(cnt)) if cnt else 0,
            markers_p10=float(np.percentile(cnt, 10)) if cnt else 0,
            mtime=os.path.getmtime(p),
            err="",
        )
    except Exception as e:
        return dict(file=f, unnamed=un, err=repr(e)[:80])


def annotations():
    R = []
    cur = None
    for l in open(f"{M}/action_annotation_mts_included_0222.txt"):
        l = l.strip()
        if re.match("[a-z]", l):
            act, r = l.split("_", 1)
            q = r.split("-")
            cur = (act, q[0], int(q[1][1:]), q[2], q[3])
            k = 0
        elif "/" in l:
            s, e = map(int, l.split(";")[0].split("/"))
            R.append((*cur, k, s, e))
            k += 1
    return pd.DataFrame(R, columns="activity cam subject params file seg start end".split())


if __name__ == "__main__":
    A = annotations()
    A.to_parquet(f"{W}/segments.parquet")
    J = [(c, f) for c in ("c1", "c2", "c3", "c4", "c5") for f in sorted(os.listdir(f"{M}/{c}")) if f.endswith(".MP4")]
    with ThreadPoolExecutor(16) as P:
        V = pd.DataFrame(P.map(video, J))
    V.to_parquet(f"{W}/videos.parquet")
    F = [f for f in sorted(os.listdir(f"{M}/mts_trc")) if f.endswith(".trc")]
    with ProcessPoolExecutor(20) as P:
        T = pd.DataFrame(P.map(mocap, F, chunksize=8))
    T["subject"] = T.file.str.extract(r"(?i)^sub(\d+)")[0].astype(float)
    T.to_parquet(f"{W}/mocap.parquet")
    print(
        "segments",
        len(A),
        "videos",
        len(V),
        "video errors",
        (V.err != "").sum(),
        "mocap",
        len(T),
        "mocap errors",
        (T.err != "").sum(),
    )
