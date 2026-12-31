"""Re-inference check: model results of a second run (a few random videos in a scratch work folder) against the stored ones.
Runs differ by float noise that the person box passes on (measured 2026-12-31: median below 1 mm and 0.2 px), so the limits
are on the median and the 90th percentile; a result stored under a wrong frame or for another person exceeds them, which the
script shows on every call by comparing the stored arrays with themselves moved by one frame.
Usage: 66_compare_runs.py WORK SCRATCH   -> one line per folder and array; exit code 1 on any difference or missing array"""
import os
import sys

import numpy as np

A, B = (p.rstrip("/") + "/" for p in sys.argv[1:3])
# (median, 90th percentile) limits of the absolute difference: image positions in px, joints in the unit of the file (NLF mm, others m)
TOL = {"nlf_od_dense": dict(j3=(1.5, 8.0), box=(0.5, 1.5)), "kp_dense": dict(op=(0.3, 1.5), hr=(0.3, 1.5), vp=(0.3, 1.5)),
       "kp3d_dense": dict(op=(0.0015, 0.008), hr=(0.0015, 0.008), vp=(0.0015, 0.008)), "sam_od_dense": dict(j3=(0.0015, 0.008)),
       "bp_heavy": dict(kp=(0.3, 2.0), world=(0.0015, 0.008)), "bp_heavy_ctx": dict(kp=(0.3, 2.0), world=(0.0015, 0.008)), "bp3d_dense": dict(j3=(0.0015, 0.008))}
bad = 0
for folder, tol in TOL.items():
    if not os.path.isdir(B + folder) or not os.listdir(B + folder):
        if folder in os.environ.get("SKIP", "").split(","):
            print("skip", folder)
            continue
        print("FAIL", folder, "no second run")
        bad += 1
        continue
    files = sorted(f for f in os.listdir(B + folder) if f.endswith(".npz") and ".tmp" not in f)
    stat, shift = {k: [] for k in tol}, {k: [] for k in tol}
    for f in files:
        if not os.path.exists(A + folder + "/" + f):
            print("FAIL", folder, f, "not stored")
            bad += 1
            continue
        with np.load(A + folder + "/" + f) as a, np.load(B + folder + "/" + f) as b:
            if not np.array_equal(a["frame"], b["frame"]):
                print("FAIL", folder, f, "frames differ", len(a["frame"]), len(b["frame"]))
                bad += 1
                continue
            for k in tol:
                if k not in a.files or k not in b.files:
                    print("FAIL", folder, f, k, "array missing")
                    bad += 1
                    continue
                x, y = a[k].astype(float), b[k].astype(float)
                if x.shape != y.shape or (np.isfinite(x) != np.isfinite(y)).mean() > 0.002:
                    print("FAIL", folder, f, k, "shape or missing values differ", x.shape, y.shape)
                    bad += 1
                    continue
                stat[k].append(np.abs(x - y)[np.isfinite(x) & np.isfinite(y)])
                shift[k].append(np.abs(x[1:] - x[:-1])[np.isfinite(x[1:]) & np.isfinite(x[:-1])])
    for k, d in stat.items():
        if not d or not sum(map(len, d)):
            print("FAIL", folder, k, "nothing compared")
            bad += 1
            continue
        d, s = np.concatenate(d), np.concatenate(shift[k])
        m, p90, ms, p90s = float(np.median(d)), float(np.percentile(d, 90)), float(np.median(s)), float(np.percentile(s, 90))
        ok, sees = m <= tol[k][0] and p90 <= tol[k][1], ms > tol[k][0] or p90s > tol[k][1]
        bad += not (ok and sees)
        print("OK  " if ok and sees else "FAIL", f"{folder:13s} {k:6s} {len(files)} videos, {len(d):8d} values: identical {100 * (d == 0).mean():5.1f}%, median {m:.5f} (limit {tol[k][0]}), 90th {p90:.5f} (limit {tol[k][1]}), 99th {np.percentile(d, 99):.4f};"
              f" one frame off would give {ms:.4f} / {p90s:.4f}" + ("" if sees else " NOT SEEN"))
print("re-inference agrees" if not bad else f"{bad} differences")
sys.exit(bool(bad))
