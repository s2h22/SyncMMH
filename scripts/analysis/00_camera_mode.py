"""GoPro field-of-view setting of every video, read from the file header."""

import glob
import struct
import os
import pandas as pd
from paths import WORK, RAW
from concurrent.futures import ThreadPoolExecutor


def find(f, end, path):
    while f.tell() < end:
        p = f.tell()
        h = f.read(8)
        if len(h) < 8:
            return None
        n, t = struct.unpack(">I4s", h)
        hd = 8
        if n == 1:
            n = struct.unpack(">Q", f.read(8))[0]
            hd = 16
        if n < 8:
            return None
        if t == path[0]:
            return f.read(n - hd) if len(path) == 1 else find(f, p + n, path[1:])
        f.seek(p + n)


def one(fn):
    try:
        with open(fn, "rb") as f:
            u = find(f, os.path.getsize(fn), [b"moov", b"udta"]) or b""
        g = lambda k: (
            lambda i: None if i < 0 else u[i + 8 : i + 8 + u[i + 5] * struct.unpack(">H", u[i + 6 : i + 8])[0]]
        )(u.find(k))
        v, z, e = g(b"VFOV"), g(b"ZFOV"), g(b"EISA")
        return dict(
            cam=fn.split("/")[-2],
            file=os.path.basename(fn)[:-4],
            mode=v.decode("latin1").strip("\0") if v else None,
            zfov=struct.unpack(">f", z[:4])[0] if z else None,
            eis=e.decode("latin1").strip("\0") if e else None,
        )
    except Exception as x:
        return dict(cam=fn.split("/")[-2], file=os.path.basename(fn)[:-4], mode=repr(x)[:40])


if __name__ == "__main__":
    F = [f for c in ("c1", "c2", "c3", "c4", "c5") for f in glob.glob(f"{RAW}{c}/*.MP4")]
    with ThreadPoolExecutor(8) as P:
        D = pd.DataFrame(P.map(one, F))
    D.to_parquet(WORK + "camera_mode.parquet")
    print(D.groupby(["cam", "mode", "eis"], dropna=False).size().to_string())
    O = pd.read_parquet(WORK + "match.parquet").merge(D, on=["cam", "file"], how="left")
    print(O.groupby(["subject", "cam"])["mode"].agg(lambda x: "/".join(sorted(set(map(str, x))))).unstack().to_string())
