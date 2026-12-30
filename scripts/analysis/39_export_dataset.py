"""Pack the recordings with verified timing for release: one file per motion capture recording with the markers, the joint
centers used in the analysis, and the BlazePose result of every accepted camera on the same time axis.
-> OUT/recordings/sNN/<recording>.npz, OUT/recordings.csv, OUT/motions.csv, OUT/views.csv
Usage: 39_export_dataset.py OUT  (needs data/sync/sync_offsets.csv of the repository in SYNC; PREV = recordings.csv of the
earlier release, so that its recording names are kept)"""

import importlib
import os
import sys
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import pandas as pd
from synclib import *

r14 = importlib.import_module("14_rnle")
MARKERS = (
    "forehead right_temple left_temple right_acromion left_acromion c7 suprasternal_notch t8 xiphoid_process "
    "right_lateral_epicondyle left_lateral_epicondyle right_medial_epicondyle left_medial_epicondyle "
    "right_radial_styloid left_radial_styloid right_ulnar_styloid left_ulnar_styloid right_asis left_asis "
    "right_psis left_psis right_patella left_patella right_lateral_tibial_condyle left_lateral_tibial_condyle "
    "right_medial_tibial_condyle left_medial_tibial_condyle right_lateral_malleolus left_lateral_malleolus "
    "right_medial_malleolus left_medial_malleolus right_big_toe left_big_toe right_heel left_heel "
    "right_side_identifier_1 right_side_identifier_2"
).split()
JOINTS = (
    "left_wrist right_wrist left_ankle right_ankle left_heel right_heel left_toe right_toe left_hip right_hip "
    "left_shoulder right_shoulder left_elbow right_elbow left_knee right_knee"
).split()
KEYPOINTS = [
    f"{s}_{p}"
    for p in (
        "shoulder elbow wrist pinky_knuckle index_knuckle thumb_knuckle hip knee ankle heel index_toe".split()
    )
    for s in ("left", "right")
]
COCO = (
    "nose left_eye right_eye left_ear right_ear left_shoulder right_shoulder left_elbow right_elbow left_wrist right_wrist "
    "left_hip right_hip left_knee right_knee left_ankle right_ankle"
).split()
SIZE = dict(s="small", m="medium", l="large")
DIRECTION = dict(r2l="right to left", l2r="left to right")


def describe(p):
    """task parameters in words"""
    if p[0] in "sml" and p[1:4] in DIRECTION:
        return dict(box=SIZE[p[0]], direction=DIRECTION[p[1:4]], shelves=dict(a="adjacent", d="distant")[p[4]])
    if p[:2] in ("gc", "gf"):
        d = dict(direction=dict(gc="toward camera 1", gf="away from camera 1")[p[:2]])
        return d | (dict(layout=dict(cv="close-up", rv="regular")[p[2:]]) if p[2:] else {})
    return {}


def group(v):
    """number the motions of one recording: views of different cameras that overlap in time are the same motion"""
    # tiers A and B first, so that their motion numbers do not depend on the views added later as tier S
    v = v.assign(late=v.tier == "S").sort_values(["late", "start_sample"]).drop(columns="late").reset_index(drop=True)
    ids, spans = [], []
    for a, b, cam in zip(v.start_sample, v.end_sample, v.camera):
        best, share = None, 0.5
        for i, (x, y, cams) in enumerate(spans):
            o = (min(b, y) - max(a, x)) / min(b - a, y - x)
            if o > share and cam not in cams:
                best, share = i, o
        if best is None:
            spans.append((a, b, {cam}))
            best = len(spans) - 1
        else:
            spans[best][2].add(cam)
        ids.append(best)
    v["m"] = ids
    return v


def job(a):
    out, rec, mocap, views, cams = a
    X, src = load_markers(mocap)
    with np.errstate(all="ignore"):
        J = np.stack([r14.pairmid(X, m) for m in r14.MC], 1)
        J[:, 8], J[:, 9] = r14.hips(X)
    d = dict(markers=np.round(X, 4).astype(np.float32), joints=np.round(J, 4).astype(np.float32))
    d.update(marker_names=np.array(MARKERS), joint_names=np.array(JOINTS), keypoint_names=np.array(KEYPOINTS))
    n = {}
    for cam, q in views.groupby("camera"):
        P = []
        for r in q.drop_duplicates("video").itertuples():
            with np.load(f"{W}blazepose/{cam}_s{r.subject}_{r.file_params}_{r.video}.npz") as z:
                f, w, u = z["frame"], z["world"], z["norm"]
                assert np.array_equal(f, z["world_frame"])
            k = np.zeros(len(f), bool)
            for x in q[q.video == r.video].itertuples():
                k |= (f >= x.start - 1) & (f <= x.end - 1)
            P.append((f[k], r.offset + r.rate * f[k], w[k], u[k], np.full(k.sum(), r.video)))
        f, t, w, u, v = (np.concatenate(x) for x in zip(*P))
        n[cam] = len(f)
        d[cam + "_frame"] = f.astype(np.int32)
        d[cam + "_mocap_sample"] = np.round(t, 3)
        d[cam + "_world"] = np.round(w, 4).astype(np.float32)
        d[cam + "_image"] = np.round(u, 5).astype(np.float32)
        if cam in cams:
            d[cam + "_camera"] = np.array(cams[cam])
        if (q.aligned_with == "ViTPose").any():  # BlazePose was too poor to align this view: add the keypoints that were used
            P = []
            for r in q.drop_duplicates("video").itertuples():
                with np.load(f"{W}kp_sync/{cam}_s{r.subject}_{r.video}.npz") as z:
                    f, u = z["frame"], z["kp"] / [1920, 1080, 1]
                k = np.zeros(len(f), bool)
                for x in q[q.video == r.video].itertuples():
                    k |= (f >= x.start - 1) & (f <= x.end - 1)
                P.append((f[k], r.offset + r.rate * f[k], u[k]))
            f, t, u = (np.concatenate(x) for x in zip(*P))
            d[cam + "_vitpose_frame"] = f.astype(np.int32)
            d[cam + "_vitpose_mocap_sample"] = np.round(t, 3)
            d[cam + "_vitpose_image"] = np.round(u, 5).astype(np.float32)
            d["vitpose_keypoint_names"] = np.array(COCO)
    os.makedirs(f"{out}/recordings/{rec[:3]}", exist_ok=True)
    np.savez_compressed(f"{out}/recordings/{rec[:3]}/{rec}.npz", **d)
    h = []
    for m in views.drop_duplicates("motion").itertuples():
        P0, P1 = (r14.med(J[max(0, int(z)) : max(0, int(z) + 13)]) for z in (m.start_sample, m.end_sample - 12))
        h.append((m.motion, *[round(r14.variables(P, r14.UPW)[1], 1) if np.isfinite(P[:4]).all() else np.nan for P in (P0, P1)]))
    return rec, len(X), src, round(float(np.isnan(X[..., 0]).mean()), 4), h


if __name__ == "__main__":
    out = sys.argv[1]
    S = pd.read_csv(os.environ["SYNC"])
    S = S[S.tier.isin(["A", "B", "S"])]
    G = pd.read_parquet(W + "segments.parquet")
    G = G[G.subject != 1].rename(columns=dict(params="file_params", file="video", cam="camera"))
    S = S.rename(columns=dict(cam="camera", offset_frames="offset"))
    V = G.merge(S, on=["subject", "camera", "activity", "video"], validate="many_to_one")
    assert (V.file_params.str[:2] == V.task_parameters.str[:2])[V.activity != "stand"].all()
    fix = pd.read_csv(os.path.join(os.path.dirname(os.environ["SYNC"]), "label_corrections.csv"))
    fix = {k: (a, p) for k, a, p in zip(fix.identifier, fix.corrected_activity, fix.corrected_task_parameters)}
    V.loc[V.activity == "stand", "task_parameters"] = "na"  # standing has no parameters; one video carries a walking label
    carry = (V.activity == "lift") & (V.task_parameters.str[4] == "d")
    V["kind"] = np.where(carry, "carry", V.activity)
    key = V.kind + "_" + V.camera + "-s" + V.subject.astype(str) + "-" + V.task_parameters + "-" + V.video
    V["kind"], V["described"] = zip(*[fix.get(*k) for k in zip(key, zip(V.kind, V.task_parameters))])
    assert (V.groupby("mocap_recording")[["kind", "described"]].nunique() == 1).all().all()
    V["start_sample"] = V.offset + V.rate * (V.start - 1)
    V["end_sample"] = V.offset + V.rate * (V.end - 1)
    rows = []
    # names of an earlier release stay as they are (PREV = its recordings.csv); new recordings get the next free number
    prev = dict(pd.read_csv(os.environ["PREV"])[["original_name", "recording"]].values) if os.environ.get("PREV") else {}
    for (s, act), q in V.groupby(["subject", "kind"]):
        last = max([int(r[-2:]) for r in prev.values() if r.startswith(f"s{s:02d}_{act}_")], default=0) if prev else 0
        for i, (mo, v) in enumerate(q.groupby("mocap_recording"), 1):
            v = group(v)
            if prev and mo not in prev:
                last += 1
            rec = prev.get(mo, f"s{s:02d}_{act}_{last:02d}") if prev else f"s{s:02d}_{act}_{i:02d}"
            v["recording"] = rec
            v["motion"] = [f"{rec}_{m + 1:03d}" for m in v.m]
            rows.append(v)
    V = pd.concat(rows, ignore_index=True)
    assert not V.duplicated(["motion", "camera"]).any()
    T = pd.concat([pd.read_pickle(W + "sync_group_all.pkl").query("act != 'lift'"), pd.read_pickle(W + "sync_group_all_split.pkl")])
    C = {m: dict(zip(q.cam, q.th)) for m, q in T.groupby("mocap")}
    for r in pd.read_pickle(W + "sync_extended.pkl").query("tier == 'S'").itertuples():  # tier S has its own camera fit
        C.setdefault(r.mocap, {}).pop(r.cam, None)
        if isinstance(r.th, list):
            C[r.mocap][r.cam] = r.th
    A = [(out, r, v.mocap_recording.iloc[0], v, C.get(v.mocap_recording.iloc[0], {})) for r, v in V.groupby("recording")]
    with ProcessPoolExecutor(int(os.environ.get("NP", 10))) as p:
        R = list(p.map(job, A, chunksize=4))
    H = pd.DataFrame([h for r in R for h in r[4]], columns=["motion", "start_hand_height_cm", "end_hand_height_cm"]).set_index("motion")
    info = {r[0]: r for r in R}
    one = V.drop_duplicates("motion")
    D = pd.DataFrame([describe(p) for p in one.described], index=one.motion, columns=["box", "direction", "shelves", "layout"])
    g = V.groupby("motion")
    core = V[V.tier != "S"].groupby("motion")  # times of a motion come from tiers A and B where it has such views
    M = pd.DataFrame(dict(recording=g.recording.first(), participant="s" + g.subject.first().map("{:02d}".format), activity=g.kind.first()))
    M = M.join(D).assign(start_sample=core.start_sample.median().combine_first(g.start_sample.median()).round(1), end_sample=core.end_sample.median().combine_first(g.end_sample.median()).round(1))
    M["duration_s"] = ((M.end_sample - M.start_sample) / 60).round(2)
    lift = M.activity.isin(["lift", "carry"])
    M = M.join(H[H.index.isin(M.index[lift])])
    M["cameras"] = g.camera.apply(lambda x: " ".join(sorted(x)))
    M.reset_index().to_csv(out + "/motions.csv", index=False)
    e = V.drop(columns="task_parameters").rename(columns=dict(described="task_parameters", start="start_frame", end="end_frame", offset="offset_frames"))
    e[["start_frame", "end_frame"]] -= 1
    e.sort_values(["motion", "camera"])[
        ["motion", "recording", "camera", "tier", "video", "task_parameters", "start_frame", "end_frame", "offset_frames", "rate", "aligned_with"]
    ].to_csv(out + "/views.csv", index=False)
    g = V.groupby("recording")
    pd.DataFrame(dict(
        participant="s" + g.subject.first().map("{:02d}".format), activity=g.kind.first(), motions=g.motion.nunique(),
        samples=[info[r][1] for r in g.groups], marker_names=[dict(human="by hand", auto="automatic")[info[r][2]] for r in g.groups],
        missing_markers=[info[r][3] for r in g.groups], cameras=g.camera.apply(lambda x: " ".join(sorted(set(x)))),
        original_name=g.mocap_recording.first(),
    )).to_csv(out + "/recordings.csv")
    print(len(M), "motions", len(V), "views", V.recording.nunique(), "recordings")
    print(M.activity.value_counts().to_dict(), V.kind.value_counts().to_dict())
