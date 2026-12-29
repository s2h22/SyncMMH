"""Which camera causes each disagreement between sound and sync: solve d(a,b) = e_a - e_b within every recording (robust, median 0),
then read the serial number of the camera from the video header. -> audio_cam.parquet"""

import struct
import re
import numpy as np
import pandas as pd
from synclib import W, RAW


def camera_errors(g):
    C = sorted(set(g.a) | set(g.b))
    A = np.zeros((len(g) + 1, len(C)))
    for i, (a, b) in enumerate(zip(g.a, g.b)):
        A[i, C.index(a)] = 1
        A[i, C.index(b)] = -1
    A[-1] = 1
    w = np.ones(len(g) + 1)
    y = np.r_[g.d, 0]
    for _ in range(20):
        x = np.linalg.lstsq(A * w[:, None], y * w, rcond=None)[0]
        w = 1 / np.sqrt(np.maximum(np.abs(A @ x - y), 0.2))
        w[-1] = 1
    return zip(C, x - np.median(x))


def header(p):
    """the moov atom of an MP4 file"""
    with open(p, "rb") as f:
        n = f.seek(0, 2)
        i = 0
        while i < n:
            f.seek(i)
            h = f.read(16)
            s, t = struct.unpack(">I4s", h[:8])
            s = struct.unpack(">Q", h[8:])[0] if s == 1 else s
            if t == b"moov":
                f.seek(i)
                return f.read(min(s, 40_000_000))
            i += s


def serial(b):
    for m in re.finditer(rb"CASN(.)(.)(..)", b, re.S):
        n = m[2][0] * struct.unpack(">H", m[3])[0]
        if n < 200:
            return b[m.end() : m.end() + n].decode("latin1").strip("\0")


if __name__ == "__main__":
    q = pd.read_parquet(W + "audio_lift.parquet").dropna(subset=["sound"]).copy()
    q["d"] = q.sound - q["sync"]
    o = []
    for (s, mo), g in q.groupby(["s", "mocap"]):
        if len(set(g.a) | set(g.b)) >= 3:
            o += [dict(s=s, mocap=mo, cam=c, e=v) for c, v in camera_errors(g)]
    O = pd.read_parquet(W + "match.parquet")
    O = O[O.act == "lift"].drop_duplicates(["mocap", "cam"])
    o = pd.DataFrame(o).merge(O[["mocap", "cam", "file"]], on=["mocap", "cam"])
    o["CASN"] = [serial(header(f"{RAW}{r.cam}/{r.file}.MP4")) for r in o.itertuples()]
    o.to_parquet(W + "audio_cam.parquet")
    o["late"] = o.e.abs() > 2.5
    print(
        o.assign(unit=o.CASN.astype(str).str[-4:])
        .groupby(["unit", "cam"])
        .agg(n=("e", "size"), late=("late", "mean"), median=("e", "median"))
        .round(2)
        .to_string()
    )
