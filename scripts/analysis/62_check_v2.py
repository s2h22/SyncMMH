"""Check an exported SyncMMH 2.x folder: files, frame counts against metadata.xlsx, and the distance of every model
to the motion capture per tier.

Usage: 62_check_v2.py DATA   (env LOADER = folder of load_recording.py, NP processes)"""
import os
import sys
import warnings
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

sys.path[:0] = [os.environ.get("LOADER", os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")), os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "SyncMMH", "scripts")]
from load_recording import MODELS, Recording  # noqa: E402

KINDS = [(m, k) for m in MODELS for k in ("2d", "3d") if not (k == "2d" and m in ("nlf", "sam3d_body"))]


def one(a):
    root, name, T = a
    r, out = Recording(root, name), []
    for cam, t in T.groupby("camera"):
        for m, k in KINDS:
            p = r.pose(m, cam, k)
            want = int(t[f"{m}_{k}_frames"].sum())
            if p is None:
                out.append((name, cam, m, k, t.tier.iloc[0], 0, want, np.nan, 0.0))
                continue
            f = p["frame"][np.isfinite(p["keypoints" if k == "2d" else "joints"][..., 0]).any(1)]
            inside = sum(int(((f >= a) & (f <= b)).sum()) for a, b in zip(t.start_frame, t.end_frame))
            ref, est, _ = r.aligned(m, cam, k)
            d = np.linalg.norm(ref - est, axis=-1) * (1 if k == "2d" else 1000)
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                out.append((name, cam, m, k, t.tier.iloc[0], inside, want, float(np.nanmedian(d)), float(np.isfinite(est[..., 0]).mean())))
    return out


if __name__ == "__main__":
    root = sys.argv[1]
    X = pd.read_excel(root + "/metadata.xlsx", sheet_name=None)
    T = X["trials"]
    print("sheets", {k: v.shape for k, v in X.items()})
    print("rows", len(T), "trials", T.trial.nunique(), "recordings", T.recording.nunique(), T.drop_duplicates("trial").activity.value_counts().to_dict())
    print("views per tier", T.tier.value_counts().to_dict(), "hours %.2f" % ((T.end_frame - T.start_frame + 1).sum() / 59.94 / 3600))
    print("mocap files", sum(len(f) for _, _, f in os.walk(root + "/mocap")), "missing", [f for f in T.mocap_file.unique() if not os.path.exists(root + "/" + f)])
    with ProcessPoolExecutor(int(os.environ.get("NP", 8))) as p:
        R = [q for o in p.map(one, [(root, n, t) for n, t in T.groupby("recording")]) for q in o]
    R = pd.DataFrame(R, columns="recording camera model kind tier frames expected median present".split())
    bad = R[R.frames != R.expected]
    print("camera files whose frame count differs from metadata:", len(bad), "of", len(R))
    print(bad.head(10).to_string())
    R["unit"] = np.where(R.kind == "2d", "px", "mm")
    g = R.groupby(["kind", "model", "tier"]).agg(views=("frames", "size"), frames=("frames", "sum"), median=("median", "median"), p95=("median", lambda x: x.quantile(0.95)), present=("present", "mean"))
    print(g.round(2).to_string())
    print(R.groupby(["kind", "model"]).frames.sum().to_string())
