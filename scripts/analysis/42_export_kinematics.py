"""Kinematics at the start and end of every synchronized lift, from motion capture and from every pose method, as one public table.
Usage: 42_export_kinematics.py DATA_FOLDER   (reads views.csv and motions.csv there, writes lift_kinematics.csv.gz)"""

import importlib
import sys
import pandas as pd
from synclib import W

k28 = importlib.import_module("28_kinematics")
NAME = dict(ref="mocap", bp="blazepose", op="openpose", hr="hrnet", vp="vitpose", nlf="nlf", sam="sam3d_body")
OUT = {"ref": "mocap", **{m: f"{NAME[m]}_one" for m in k28.ONE}, **{k28.MULTI[m]: f"{NAME[m]}_several" for m in k28.ONE}}
UNIT = {v: "cm" if v in k28.DIST else "deg" for v in k28.VARS}

data = sys.argv[1].rstrip("/") + "/"
V = pd.read_csv(data + "views.csv").merge(pd.read_csv(data + "motions.csv")[["motion", "activity", "participant"]])
V = V[V.activity.isin(["lift", "carry"])]
D = pd.read_parquet(W + "kinematics.parquet")
D["participant"] = "s" + D.s.astype(int).astype(str).str.zfill(2)
D = D.rename(columns=dict(cam="camera", params="task_parameters", file="video", start="start_frame"))
D["start_frame"] -= 1  # frames are counted from 0 in views.csv
keys = ["participant", "camera", "task_parameters", "video", "start_frame"]
D = D.merge(V[["motion", *keys]], on=keys, how="left", validate="many_to_one")
assert D.motion.notna().all(), f"{D.motion.isna().sum()} postures without a motion"
assert len(D) == 2 * len(V)
D["event"] = D.event.map(dict(o="start", d="end"))
T = D[["motion", "camera", "event"]].copy()
T["seen_from"] = pd.cut(D.facing, [-1, 60, 120, 181], labels=["front", "side", "back"])
for m, n in OUT.items():
    for v in k28.VARS:
        T[f"{n}_{v}_{UNIT[v]}"] = D[f"{m}_{v}"].round(2)
T = T.sort_values(["motion", "camera", "event"], ascending=[True, True, False])
T.to_csv(data + "lift_kinematics.csv.gz", index=False, compression=dict(method="gzip", mtime=0))
print(T.shape, T.columns[:8].tolist())
