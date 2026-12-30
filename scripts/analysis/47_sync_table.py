"""Add tier S (45, 46) to the public table of offsets. Tiers A and B are left exactly as they are.
Usage: 47_sync_table.py REPO/data/sync/sync_offsets.csv"""

import sys
import numpy as np, pandas as pd
from synclib import *

f = sys.argv[1]
T = pd.read_csv(f)
T = T.drop(columns=["aligned_with", "confirmed_by"], errors="ignore")
old = T.copy()
T.loc[T.tier == "S", "tier"] = "not verified"  # rerun: start from the movement-only table
X = pd.read_pickle(W + "sync_extended.pkl")
X = X[X.tier == "S"]
M = pd.read_parquet(W + "match.parquet").drop_duplicates(["act", "mocap", "cam"]).set_index(["mocap", "cam"])
i = {k: n for n, k in enumerate(zip(T.mocap_recording, T.cam))}
T["aligned_with"] = "BlazePose"  # image keypoints used for the alignment
T["confirmed_by"] = pd.Series(np.nan, index=T.index, dtype=object)  # second method of tier S
new = []
for r in X.itertuples():
    v = dict(aligned_with="ViTPose" if r.how.startswith("ViTPose") else "BlazePose", confirmed_by="3D pose" if r.how.endswith("3D pose") else "sound", offset_frames=round(r.off, 3), tier="S", reprojection_error_px=round(r.e, 2), held_out_difference_frames=np.nan, arm_leg_difference_frames=np.nan)
    if (r.mocap, r.cam) in i:
        n = i[r.mocap, r.cam]
        assert T.tier[n] == "not verified"
        for k, x in v.items():
            T.loc[n, k] = x
    else:
        m = M.loc[(r.mocap, r.cam)]
        new.append(dict(subject=int(r.s), cam=r.cam, activity=r.act, task_parameters=m.params, video=m.file, mocap_recording=r.mocap, rate=round(RATE if r.act == "walk" else RATE_MEASURED, 7), **v))
T = pd.concat([T, pd.DataFrame(new)], ignore_index=True).sort_values(["subject", "activity", "mocap_recording", "cam"])
k = old.tier.isin(["A", "B"])
assert old[k].reset_index(drop=True).equals(T[T.tier.isin(["A", "B"])][old.columns].reset_index(drop=True)), "tiers A and B must not change"
T.to_csv(f, index=False)
print(len(old), "->", len(T), "rows;", T.groupby(["activity", "tier"]).size().unstack(fill_value=0).to_string())
