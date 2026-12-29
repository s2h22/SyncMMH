"""Convert the released BlazePose text (normalized + world) into one compact array file per video."""

import os
import numpy as np
from concurrent.futures import ProcessPoolExecutor
from paths import WORK, RAW

SRC = RAW + "niosh/stage1/estimated_poses_3d_%s.txt"
OUT = WORK + "blazepose"


def chunk(a):
    kind, lo, hi = a
    out = {}
    key = None
    with open(SRC % kind, "rb") as h:
        h.seek(lo)
        while True:
            pos = h.tell()
            l = h.readline()
            if not l:
                break
            if b"MP4" in l:
                if pos >= hi:
                    break
                key = l.decode().strip()
                q = key.split(";")[0][:-4].split("-")
                key = (q[0], int(q[1][1:]), q[2], q[3])
                out.setdefault(key, ([], []))
            elif key is not None and l.strip():
                i, p = l.split(b";")
                out[key][0].append(int(i))
                out[key][1].append(np.array(p.split(b","), np.float32))
    return {k: (np.array(i, np.int32), np.array(p, np.float32).reshape(-1, 22, 3)) for k, (i, p) in out.items() if i}


def run(kind):
    n = os.path.getsize(SRC % kind)
    b = np.linspace(0, n, 61).astype(int)
    D = {}
    # the first header at or after each boundary belongs to that chunk; start on a line boundary
    s = [0]
    with open(SRC % kind, "rb") as h:
        for x in b[1:-1]:
            h.seek(x)
            h.readline()
            s.append(h.tell())
    s.append(n)
    with ProcessPoolExecutor(18) as P:
        for d in P.map(chunk, [(kind, s[i], s[i + 1]) for i in range(60)]):
            for k, (i, p) in d.items():
                if k in D:
                    D[k] = (np.r_[D[k][0], i], np.r_[D[k][1], p])
                else:
                    D[k] = (i, p)
    return D


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    N = run("normalized")
    Wd = run("world")
    tot = 0
    bad = 0
    for k, (i, p) in N.items():
        j, w = Wd.get(k, (None, None))
        same = j is not None and len(i) == len(j) and (i == j).all()
        bad += not same
        np.savez(
            f"{OUT}/{k[0]}_s{k[1]}_{k[2]}_{k[3]}.npz",
            frame=i,
            norm=p,
            world=w if same else np.zeros(0),
            world_frame=j if j is not None else np.zeros(0),
        )
        tot += len(i)
    print("videos", len(N), "frames", tot, "normalized/world frame mismatch", bad)
