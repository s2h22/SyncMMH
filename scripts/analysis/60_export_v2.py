"""SyncMMH 2.0: lifts and carries only, one motion capture file per recording, and for each of six pose models separate files
with its image positions (2d) and its three-dimensional joints (3d), all on the same video frames (every sixth frame, 10 Hz).
metadata.xlsx (sheet trials) has one row per trial and camera and links the files.

SRC (the earlier release made by 39_export_dataset.py) supplies the motion capture, the camera fits and the tables;
the model results come from the work folders written with DENSE=1 (17, 19, 36, 37, 58, 59).
-> OUT/metadata.xlsx, OUT/mocap/sNN/<recording>.npz, OUT/pose/<model>/2d|3d/sNN/<recording>.npz
Usage: 60_export_v2.py SRC OUT [participant ...]     (SYNC = sync_offsets.csv of the repository)"""

import os
import sys
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import pandas as pd
from synclib import W, rays

STEP = int(os.environ.get("STEP", "6"))
F = 620.0
SUF = os.environ.get("SUFFIX", "_dense")
COCO = "nose left_eye right_eye left_ear right_ear left_shoulder right_shoulder left_elbow right_elbow left_wrist right_wrist left_hip right_hip left_knee right_knee left_ankle right_ankle".split()
H36M = "pelvis right_hip right_knee right_ankle left_hip left_knee left_ankle spine thorax neck head left_shoulder left_elbow left_wrist right_shoulder right_elbow right_wrist".split()
BLAZE = (
    "nose left_eye_inner left_eye left_eye_outer right_eye_inner right_eye right_eye_outer left_ear right_ear mouth_left "
    "mouth_right left_shoulder right_shoulder left_elbow right_elbow left_wrist right_wrist left_pinky right_pinky left_index "
    "right_index left_thumb right_thumb left_hip right_hip left_knee right_knee left_ankle right_ankle left_heel right_heel "
    "left_foot_index right_foot_index"
).split()
SMPL = (
    "pelvis left_hip right_hip spine1 left_knee right_knee spine2 left_ankle right_ankle spine3 left_foot right_foot "
    "neck left_collar right_collar head left_shoulder right_shoulder left_elbow right_elbow left_wrist right_wrist "
    "left_hand right_hand"
).split()
_H = [f"{f}_{j}" for f in ("thumb", "index", "middle", "ring", "pinky") for j in ("tip", "first_joint", "second_joint", "third_joint")] + ["wrist"]
MHR70 = (
    "nose left_eye right_eye left_ear right_ear left_shoulder right_shoulder left_elbow right_elbow left_hip right_hip "
    "left_knee right_knee left_ankle right_ankle left_big_toe_tip left_small_toe_tip left_heel right_big_toe_tip "
    "right_small_toe_tip right_heel"
).split()
MHR70 += [f"right_{j}" for j in _H] + [f"left_{j}" for j in _H]
MHR70 += "left_olecranon right_olecranon left_cubital_fossa right_cubital_fossa left_acromion right_acromion neck".split()
MODELS = ["blazepose", "openpose", "hrnet", "vitpose", "nlf", "sam3d_body"]
TWO_D = dict(blazepose=BLAZE, openpose=COCO, hrnet=COCO, vitpose=COCO)
THREE_D = dict(blazepose=H36M, openpose=H36M, hrnet=H36M, vitpose=H36M, nlf=SMPL, sam3d_body=MHR70)
SHORT = dict(openpose="op", hrnet="hr", vitpose="vp")


# as described by the author: box sizes, shelf surfaces above the floor (cm), and the estimated level of the hands
BOXES = dict(small=(40.6, 26.3, 26.5), medium=(45.6, 36.5, 31.5), large=(51.2, 51.0, 38.9))
SHELVES = {"five levels": (14.1, 59.8, 103.1, 143.8, 182.1), "four levels": (19.7, 73.0, 126.4, 182.3)}
UNIT = dict(small="five levels", medium="five levels", large="four levels")
LEVEL = dict(small=(70, 105, 137, 170), medium=(72, 107, 139, 172), large=(82, 122, 167))  # hand heights that separate the levels, cm
WIN = 12


def unit(v):
    return v / (np.linalg.norm(v) + 1e-9)


def variables(P):
    """lifting equation variables as in 14_rnle.py. P: 16 joints (m, Y up) -> H, V (cm), asymmetry angle (deg)"""
    up = np.array([0, 1.0, 0])
    w, a = P[:2].mean(0), P[2:4].mean(0)
    h = w - a
    hh = h - up * (h @ up)
    f = unit(P[6] - P[4]) + unit(P[7] - P[5])
    f = f - up * (f @ up)
    fh = np.cross(P[8] - P[9], up)
    if np.linalg.norm(f) < 0.3 and np.isfinite(fh).all():
        f = fh  # feet unusable: pelvis facing
    return np.linalg.norm(hh) * 100, ((w @ up) - min(P[2] @ up, P[3] @ up) + 0.08) * 100, np.degrees(np.arccos(np.clip(unit(f) @ unit(hh), -1, 1)))


def rwl(H, V, D, A):
    """recommended weight limit, kg: frequency multiplier 1, fair coupling (0.95 below 75 cm, else 1); 0 outside the limits of the equation"""
    hm = 1 if H <= 25 else 0 if H > 63 else 25 / H
    vm = 0 if V < 0 or V > 175 else 1 - 0.003 * abs(V - 75)
    dm = 1 if D <= 25 else 0.82 + 4.5 / D
    return 23 * hm * vm * dm * (0 if A > 135 else 1 - 0.0032 * A) * (0.95 if V < 75 else 1.0)


def lifting_equation(J, a, b):
    """origin (first 0.2 s) and destination (last 0.2 s) of a motion from the motion capture joints"""
    r = {}
    with np.errstate(all="ignore"):
        for tag, (i, j) in dict(origin=(a, a + WIN), destination=(b - WIN, b)).items():
            P = np.nanmedian(J[max(0, int(round(i))) : max(0, int(round(j))) + 1], 0) if j > 0 else np.full((16, 3), np.nan)
            r[tag] = variables(P)
    D = abs(r["destination"][1] - r["origin"][1])
    out = {}
    for tag, (H, V, A) in r.items():
        out.update({f"H_{tag}_cm": H, f"V_{tag}_cm": V, f"A_{tag}_deg": A})
        out[f"RWL_{tag}_kg"] = rwl(H, V, D, A) if np.isfinite([H, V, D, A]).all() else np.nan
    out["D_cm"] = D
    return {k: (np.round(v, 2) if k.startswith("RWL") else np.round(v, 1)) for k, v in out.items()}


def load(folder, name):
    f = f"{W}{folder}/{name}"
    if not os.path.exists(f):
        return None
    with np.load(f) as z:
        return {k: z[k] for k in z.files}


def track(fr, bx):
    """the person followed in a video, as in 36_kp_models.py and 58_blazepose_heavy.py: index of the box, -1 = none"""
    slot, last = np.full(len(fr), -1), None
    for i in range(len(fr)):
        q = np.where(np.isfinite(bx[i, :, 0]))[0]
        if not len(q):
            continue
        c = bx[i, q, :2] + bx[i, q, 2:4] / 2
        j = 0 if last is None else int(np.argmin(np.linalg.norm(c - last, axis=1)))
        last = c[j]
        slot[i] = q[j]
    return slot


def at(z, key, frames, shape):
    """rows of z[key] at the given frames, NaN where the frame is missing"""
    out = np.full((len(frames), *shape), np.nan, np.float32)
    if z is not None and key in z and len(z["frame"]):
        f, i = np.unique(z["frame"], return_index=True)
        k = np.searchsorted(f, frames).clip(0, len(f) - 1)
        ok = f[k] == frames
        out[ok] = z[key][i[k[ok]]]
    return out


def recording(a):
    src, out, rec, V = a
    s = rec[:3]
    with np.load(f"{src}/recordings/{s}/{rec}.npz") as z:
        Z = {k: z[k] for k in z.files}
    mocap = dict(markers=Z["markers"], joints=Z["joints"], marker_names=Z["marker_names"], joint_names=Z["joint_names"], rate_hz=np.float32(60))
    D = {(m, d): {} for m in MODELS for d in ("2d", "3d") if (m in TWO_D or d == "3d")}
    rows, wrong = [], 0
    for (cam, video), v in V.groupby(["camera", "video"]):
        if f"{cam}_camera" in Z:
            mocap[f"{cam}_camera"] = Z[f"{cam}_camera"]
        name = f"{cam}_s{int(s[1:])}_{video}.npz"
        nlf = load("nlf_od" + SUF, name)
        if nlf is None:
            continue
        slot = track(nlf["frame"], nlf["box"])
        want = np.zeros(len(slot), bool)
        for x in v.itertuples():
            want |= (nlf["frame"] >= x.start_frame) & (nlf["frame"] <= x.end_frame)
        k = np.where(want & (slot >= 0) & (nlf["frame"] % STEP == 0))[0]
        if f"{cam}_image" in Z and len(k):
            # the earlier BlazePose result followed the participant: leave out frames in which the tracked person is someone else
            u = rays(Z[f"{cam}_image"][..., :2] * [1920, 1080]) * F + [960, 540]
            c = np.nanmedian(u, 1)
            j = np.searchsorted(Z[f"{cam}_frame"], nlf["frame"][k]).clip(0, len(c) - 1)
            near = np.abs(Z[f"{cam}_frame"][j] - nlf["frame"][k]) <= 3
            b = nlf["box"][k, slot[k]]
            far = near & (np.linalg.norm(b[:, :2] + b[:, 2:4] / 2 - c[j], axis=1) > 0.6 * b[:, 3])
            wrong += int(far.sum())
            k = k[~far]
        if not len(k):
            continue
        fr, sl = nlf["frame"][k].astype(np.int32), slot[k]
        off, rate = v.offset_frames.iloc[0], v.rate.iloc[0]
        assert v.offset_frames.nunique() == 1
        base = {f"{cam}_frame": fr, f"{cam}_mocap_sample": np.round(off + rate * fr, 3)}
        P = {}
        P["nlf", "3d"] = dict(joints=np.round(nlf["j3"][k, sl] / 1000, 4), uncertainty=np.round(nlf["unc"][k, sl], 4))
        sam = load("sam_od" + SUF, name)
        j = np.full((len(k), 70, 3), np.nan, np.float32)
        if sam is not None:
            q = at(sam, "j3", fr, (3, 70, 3))
            ok = sl < 3
            j[ok] = q[ok, sl[ok]]
        P["sam3d_body", "3d"] = dict(joints=np.round(j, 4))
        kp, k3 = load("kp" + SUF, name), load("kp3d" + SUF, name)
        for m, n in SHORT.items():
            P[m, "2d"] = dict(keypoints=np.round(at(kp, n, fr, (17, 3)), 2))
            P[m, "3d"] = dict(joints=np.round(at(k3, n, fr, (17, 3)), 4))
        bp, b3 = (load("bp_heavy_ctx", name) or load("bp_heavy", name)), load("bp3d" + SUF, name)
        P["blazepose", "2d"] = dict(keypoints=np.round(at(bp, "kp", fr, (33, 5))[..., [0, 1, 3]], 2))
        P["blazepose", "3d"] = dict(joints=np.round(at(b3, "j3", fr, (17, 3)), 4), joints_blazepose=np.round(at(bp, "world", fr, (33, 3)), 4))
        for key, d in P.items():
            D[key].update(base)
            D[key].update({f"{cam}_{n}": x.astype(np.float32) for n, x in d.items()})
        for x in v.itertuples():
            t = (fr >= x.start_frame) & (fr <= x.end_frame)
            r = dict(motion=x.motion, camera=cam, frames=int(t.sum()))
            for (m, d), q in P.items():
                y = q["keypoints" if d == "2d" else "joints"][t]
                r[f"{m}_{d}_frames"] = int(np.isfinite(y[..., 0]).any(1).sum())
            rows.append(r)
    os.makedirs(f"{out}/mocap/{s}", exist_ok=True)
    np.savez_compressed(f"{out}/mocap/{s}/{rec}.npz", **mocap)
    for (m, d), q in D.items():
        if not q:
            continue
        q["keypoint_names" if d == "2d" else "joint_names"] = np.array(TWO_D[m] if d == "2d" else THREE_D[m])
        if (m, d) == ("blazepose", "3d"):
            q["blazepose_joint_names"] = np.array(BLAZE)
        os.makedirs(f"{out}/pose/{m}/{d}/{s}", exist_ok=True)
        np.savez_compressed(f"{out}/pose/{m}/{d}/{s}/{rec}.npz", **q)
    J = Z["joints"]
    per = {}
    for m, a, b in V[["motion", "start_sample", "end_sample"]].drop_duplicates().itertuples(index=False):
        per[m] = dict(mocap_joints_present=round(float(np.isfinite(J[max(0, int(a)) : int(b) + 1, :, 0]).mean()), 3), **lifting_equation(J, a, b))
    return rows, wrong, rec, per


if __name__ == "__main__":
    src, out = sys.argv[1:3]
    only = sys.argv[3:]
    M = pd.read_csv(src + "/motions.csv")
    M = M[M.activity.isin(["lift", "carry"])]
    V = pd.read_csv(src + "/views.csv").merge(M[["motion", "start_sample", "end_sample"]], on="motion")
    if only:
        V = V[V.motion.str[:3].isin(only)]
    S = pd.read_csv(os.environ["SYNC"])
    S["participant"] = ["s%02d" % s for s in S.subject]
    with ProcessPoolExecutor(int(os.environ.get("NP", 8))) as p:
        R = list(p.map(recording, [(src, out, r, v) for r, v in V.groupby("recording")]))
    C = pd.DataFrame([r for q in R for r in q[0]])
    present = {m: x for q in R for m, x in q[3].items()}  # per motion: completeness and lifting equation
    T = V.merge(C, on=["motion", "camera"], how="left").merge(M.drop(columns=["start_sample", "end_sample", "cameras", "recording", "start_hand_height_cm", "end_hand_height_cm", "layout"], errors="ignore"), on="motion")
    T = T.merge(
        S[["participant", "cam", "video", "confirmed_by"]].drop_duplicates(["participant", "cam", "video"]).rename(columns=dict(cam="camera")),
        on=["participant", "camera", "video"], how="left",
    )
    T = T.merge(pd.DataFrame.from_dict(present, orient="index").rename_axis("motion").reset_index(), on="motion")
    for tag in ("origin", "destination"):
        v = T[f"V_{tag}_cm"]
        lv = pd.Series([np.searchsorted(LEVEL[b], x) + 1 if np.isfinite(x) else np.nan for b, x in zip(T.box, v)], index=T.index)
        T[f"shelf_level_{tag}"] = lv.astype("Int64")
    people = pd.read_csv(os.environ.get("PARTICIPANTS", W + "participants.csv"))
    boxes = pd.DataFrame([dict(box=b, box_length_cm=d[0], box_width_cm=d[1], box_height_cm=d[2], shelf_unit=UNIT[b], mass="empty box, below 1 kg (not weighed)", handles="cut-out handholds", coupling="fair", CM="0.95 with the hands below 75 cm, 1.00 from 75 cm") for b, d in BOXES.items()])
    shelves = pd.DataFrame([dict(shelf_unit=u, level=i + 1, surface_height_cm=h) for u, hs in SHELVES.items() for i, h in enumerate(hs)])
    T["mocap_file"] = "mocap/" + T.participant + "/" + T.recording + ".npz"
    counts = [c for c in C.columns if c.endswith("_frames")]
    T[["frames"] + counts] = T[["frames"] + counts].fillna(0).astype(int)
    T = T.rename(columns=dict(motion="trial", start_sample="mocap_start_sample", end_sample="mocap_end_sample", frames="pose_frames"))
    cols = (
        "trial participant activity box direction shelves "
        "shelf_level_origin shelf_level_destination duration_s "
        "H_origin_cm V_origin_cm A_origin_deg H_destination_cm V_destination_cm A_destination_deg D_cm "
        "RWL_origin_kg RWL_destination_kg recording mocap_file mocap_start_sample mocap_end_sample mocap_joints_present "
        "camera video start_frame end_frame offset_frames rate tier aligned_with confirmed_by pose_frames"
    ).split() + counts
    T = T[T.pose_frames > 0][cols].sort_values(["trial", "camera"])
    # one workbook; a value is stored in one sheet only (trials refer to the other sheets by participant, box and shelf level)
    with pd.ExcelWriter(out + "/metadata.xlsx") as x:
        for name, t in (("trials", T), ("participants", people), ("boxes", boxes), ("shelves", shelves)):
            t.to_excel(x, sheet_name=name, index=False)
    print("recordings", len(R), "rows", len(T), "trials", T.trial.nunique(), "frames left out as another person", sum(q[1] for q in R))
    print(T[counts].gt(0).mean().round(3).to_string())
