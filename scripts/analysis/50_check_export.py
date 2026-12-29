"""Check of the exported recordings alone: project the motion capture joints with the published camera and offset,
shift the time axis, and see at which shift the distance to the image keypoints is smallest. Prints per tier.
Usage: 50_check_export.py DATA   (folder with views.csv and recordings/)"""

import sys
import numpy as np, pandas as pd
from synclib import project, at

D = sys.argv[1].rstrip("/") + "/"
SH = (-15, -6, -3, 0, 3, 6, 15)
V = pd.read_csv(D + "views.csv")


def check(rec, cam):
    z = np.load(f"{D}recordings/{rec[:3]}/{rec}.npz")
    if cam + "_camera" not in z.files:
        return None
    v = cam + "_vitpose_image" in z.files  # views aligned with ViTPose are checked with those keypoints
    jn, kn = list(z["joint_names"]), list(z["vitpose_keypoint_names" if v else "keypoint_names"])
    pairs = [(jn.index(n), kn.index(n)) for n in jn if n in kn and n.split("_")[1] in ("wrist", "elbow", "knee", "ankle")]
    J, t, th = z["joints"].astype(float), z[cam + ("_vitpose" if v else "") + "_mocap_sample"], z[cam + "_camera"]
    u = z[cam + ("_vitpose" if v else "") + "_image"][:, [k for _, k in pairs]] * [1920, 1080, 1]
    if v:
        u[u[..., 2] < 0.3] = np.nan
    u = u[..., :2]
    out = []
    for s in SH:
        P = at(J, t + s)[:, [j for j, _ in pairs]]
        d = np.linalg.norm(project(np.nan_to_num(P.reshape(-1, 3)), th).reshape(len(t), -1, 2) - u, axis=2)
        d[~np.isfinite(P).all(2)] = np.nan
        out.append(np.nanmedian(d) if np.isfinite(d).any() else np.nan)  # NaN keypoints drop out of the median
    return out


V["group"] = "tier " + V.tier + np.where(V.tier == "S", ", aligned with " + V.aligned_with, "")
for name, q in V[~V.motion.str.contains("walk")].drop_duplicates(["recording", "camera"]).groupby("group"):
    q = q.sample(min(400, len(q)), random_state=0)
    R = np.array([r for r in (check(x.recording, x.camera) for x in q.itertuples()) if r is not None and np.isfinite(r).all()])
    best = np.array(SH)[np.argmin(R, 1)]
    print(f"{name}: {len(R)} recording-cameras | median px at shift 0: {np.median(R[:, 3]):.1f} | lowest error at shift 0: {(best == 0).mean():.2f}, within 3 frames: {(np.abs(best) <= 3).mean():.2f}")
