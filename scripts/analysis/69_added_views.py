"""Views without an annotation (68_missing_views.py), checked one by one: distance between the image positions of a model and the
projected motion capture joints, against the annotated views of the same recording and camera. A wrong video, offset or person shows
here although the averages of 63_validate.py would hide it.
Usage: 69_added_views.py DATA     (LOADER = folder of load_recording.py)   -> table, exit code 1 if a view stands out"""
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [os.environ.get("LOADER", os.path.join(HERE, "..")), os.path.join(HERE, "..", "SyncMMH", "scripts")]
from load_recording import Recording  # noqa: E402

root = sys.argv[1]
T = pd.read_excel(root + "/metadata.xlsx", sheet_name="trials")
key = T[T.frames_from == "motion capture"][["recording", "camera"]].drop_duplicates()
rows = []
for rec, cam in key.itertuples(index=False):
    r = Recording(root, rec)
    for m in ("vitpose", "blazepose"):
        p = r.pose(m, cam, "2d")
        ref, x, _ = r.aligned(m, cam, "2d")
        e = np.linalg.norm(x - ref, axis=-1)
        for t in T[(T.recording == rec) & (T.camera == cam)].itertuples():
            k = (p["frame"] >= t.start_frame) & (p["frame"] <= t.end_frame)
            q = e[k]
            rows.append(dict(trial=t.trial, camera=cam, model=m, added=t.frames_from == "motion capture", frames=int(k.sum()), pairs=int(np.isfinite(q).sum()), px=float(np.nanmedian(q)) if np.isfinite(q).any() else np.nan))
R = pd.DataFrame(rows)
print(R.groupby(["model", "added"]).agg(views=("px", "size"), without_pairs=("px", lambda v: int(v.isna().sum())), median=("px", "median"), p95=("px", lambda v: v.quantile(0.95)), max=("px", "max")).round(1).to_string())
bad = R[R.added & ~(R.px <= 40)]  # the limit of a single view in 63_validate.py; a view that cannot be compared counts too
both = bad.groupby(["trial", "camera"]).size()
print("added views beyond 40 px or without a comparison:", len(both), "\n" + bad.round(1).to_string() if len(bad) else "")
sys.exit(bool(len(both)))
