"""RNLE task variables (H, V, D, A) per lift from mocap and from every pose model with one and with several cameras, same definitions for all.
Hands: midpoint of the wrists. Feet: midpoint of the ankles. Height: wrists above the lower ankle + 8 cm.
Origin / destination: median over the first / last 0.2 s of the annotated lift."""

import sys
import os
import numpy as np
import pandas as pd
from concurrent.futures import ProcessPoolExecutor
from synclib import *

R2 = RATE_MEASURED
ONE = ("bp", "op", "hr", "vp", "nlf", "sam")  # one camera: BlazePose, OpenPose, HRNet, ViTPose, NLF, SAM 3D Body
KP = (
    "op",
    "hr",
    "vp",
)  # models that return image positions only (36_kp_models.py), lifted to 3D by VideoPose3D (37_lift3d.py)
MULTI = dict(
    bp="mv", op="opM", hr="hrM", vp="vpM", nlf="nlfM", sam="samM"
)  # the same models triangulated over all cameras
WIN = 12
UPW = np.array([0, 1.0, 0])  # vertical axis of the mocap
SAME = bool(os.environ.get("SAME"))  # SAME=1: NLF limited to the frames SAM 3D Body used (check only)
NAMES = ["Lwri", "Rwri", "Lank", "Rank", "Lheel", "Rheel", "Ltoe", "Rtoe", "Lhip", "Rhip", "Lsho", "Rsho"]
NAMES += ["Lelb", "Relb", "Lkne", "Rkne"]  # only for the joint angles in 28_kinematics.py
MC = [[14, 16], [13, 15], [28, 30], [27, 29], [34], [33], [32], [31], [18, 20], [17, 19], [4], [3]]
MC += [[10, 12], [9, 11], [24, 26], [23, 25]]
BP = [4, 5, 16, 17, 18, 19, 20, 21, 12, 13, 0, 1, 2, 3, 14, 15]  # columns of the 22-joint BlazePose release
SM = [
    20,
    21,
    7,
    8,
    7,
    8,
    10,
    11,
    1,
    2,
    16,
    17,
    18,
    19,
    4,
    5,
]  # SMPL joints; no heel joint: ankle -> foot gives the direction
C2 = [
    9,
    10,
    15,
    16,
    15,
    16,
    15,
    16,
    11,
    12,
    5,
    6,
    7,
    8,
    13,
    14,
]  # COCO joints; no feet: heel and toe = ankle, so the pelvis gives the direction
H3 = [13, 16, 6, 3, 6, 3, 6, 3, 4, 1, 11, 14, 12, 15, 5, 2]  # Human3.6M joints of VideoPose3D
S3 = [62, 41, 13, 14, 17, 20, 15, 18, 9, 10, 5, 6, 7, 8, 11, 12]  # SAM 3D Body (MHR-70) joints


def unit(v):
    return v / (np.linalg.norm(v) + 1e-9)


def variables(P, up):
    """P: (12,3) metres, up: unit vector. Returns H, V (cm), asymmetry (deg)"""
    up = unit(up)
    w = P[:2].mean(0)
    a = P[2:4].mean(0)
    h = w - a
    hh = h - up * (h @ up)
    H = np.linalg.norm(hh) * 100
    V = ((w @ up) - min(P[2] @ up, P[3] @ up) + 0.08) * 100
    f = unit(P[6] - P[4]) + unit(P[7] - P[5])
    f = f - up * (f @ up)
    hip = P[8] - P[9]
    fh = np.cross(hip, up)
    if np.linalg.norm(f) < 0.3 and np.isfinite(fh).all():
        f = fh  # feet unusable: pelvis facing
    A = np.degrees(np.arccos(np.clip(unit(f) @ unit(hh), -1, 1)))
    return H, V, A


# multipliers of the revised NIOSH lifting equation; 0 outside its limits
def HM(H):
    return np.where(H <= 25, 1, np.where(H > 63, 0, 25 / np.maximum(H, 1)))


def VM(V):
    return np.where((V < 0) | (V > 175), 0, 1 - 0.003 * np.abs(V - 75))


def DM(D):
    return np.where(D <= 25, 1, 0.82 + 4.5 / np.maximum(D, 25))


def AM(A):
    return np.where(A > 135, 0, 1 - 0.0032 * A)


def CM(V):
    """coupling multiplier for fair coupling (boxes with cut-out handholds, larger than the optimal container)"""
    return np.where(V < 75, 0.95, 1.0)


def rwl(H, V, D, A):
    return 23 * HM(H) * VM(V) * DM(D) * AM(A) * CM(V)


def fill(x, gap):
    """linear interpolation of (n,3) over gaps up to `gap` frames; longer gaps stay missing"""
    ok = np.isfinite(x[:, 0])
    k = np.where(ok)[0]
    if len(k) < 2:
        return x
    i = np.arange(len(x))
    y = np.stack([np.interp(i, k, x[k, c], left=np.nan, right=np.nan) for c in range(3)], 1)
    j = np.searchsorted(k, i).clip(1, len(k) - 1)
    y[((k[j] - k[j - 1]) > gap + 1) & ~ok] = np.nan
    return y


def pairmid(X, m):
    """joint centre from a marker pair; when one marker is hidden, use the other plus the interpolated pair vector (gap <=1 s);
    then bridge gaps <=0.2 s where both are hidden"""
    if len(m) == 1:
        return fill(X[:, m[0]], 12)
    a, b = X[:, m[0]], X[:, m[1]]
    d = fill(b - a, 60)
    c = (a + b) / 2
    q = np.isfinite(c[:, 0])
    u = np.where(np.isfinite(a), a + d / 2, b - d / 2)
    c = np.where(q[:, None], c, u)
    return fill(c, 12)


def hips(X):
    """hip joint centres from the four pelvis markers (Harrington et al., 2007, regression on pelvis depth and width)"""
    ra, la, rp, lp = X[:, 17], X[:, 18], X[:, 19], X[:, 20]
    ma, mp = (ra + la) / 2, (rp + lp) / 2
    n = lambda v: v / np.linalg.norm(v, axis=1, keepdims=True)
    z = n(ra - la)
    x = ma - mp
    PD = np.linalg.norm(x, axis=1, keepdims=True)
    x = n(x - z * (x * z).sum(1, keepdims=True))
    y = np.cross(z, x)
    PWd = np.linalg.norm(ra - la, axis=1, keepdims=True)
    y = np.where((y[:, 1:2] < 0), -y, y)
    b = ma + x * (-0.24 * PD - 0.0099) + y * (-0.30 * PWd - 0.0109)
    return b - z * (0.33 * PWd + 0.0073), b + z * (0.33 * PWd + 0.0073)


def med(P):
    with np.errstate(all="ignore"):
        return np.nanmedian(P, 0) if len(P) else np.full((len(BP), 3), np.nan)


def load_od(f):
    """frames and joints of a single-camera model (3 people per frame), or None"""
    if not os.path.exists(f):
        return None
    z = np.load(f)
    return z["frame"], z["j3"]


def load_kp(name):
    """image positions (undistorted, 620 px focal length) and lifted 3D joints of the image-only models, or None"""
    out = []
    for d in ("kp/", "kp3d/"):
        out.append({})
        if os.path.exists(W + d + name):
            with np.load(W + d + name) as z:
                out[-1] = {k: z[k] for k in z.files}
    return out if out[0] else None  # the 3D part is empty for videos in which no lift enters the comparison


def keypoints(d, m, st, a0, a1, ref):
    """median 3D joints (camera axes, root-relative) and image positions of model m in one window; missing if another person was tracked"""
    none = np.full((len(BP), 3), np.nan), np.full((len(BP), 2), np.nan)
    if not d:
        return none
    A, B = d
    k = A["own"] & (A["frame"] >= a0 - 3) & (A["frame"] <= a1 + 3)
    if not k.any():
        return none
    p = med(A[m][k][:, C2, :2].astype(float))
    uv = project(np.c_[(p - [960, 540]) / 620, np.ones(len(p))], np.r_[GLENS, np.zeros(6)])
    if np.isfinite(ref).any() and np.nanmean(np.linalg.norm(uv[:12] - ref[:12], axis=1)) >= 200:
        return none
    i = np.where(B["start"] == st)[0] if "start" in B else []
    if not len(i):
        return none[0], uv
    k = (B["lift"] == i[0]) & (B["frame"] >= a0) & (B["frame"] <= a1)
    return med(B[m][k][:, H3].astype(float)), uv


def nearest(J, ix, th, Rm, ref, alone):
    """the person whose projected joints lie closest to the BlazePose track (never to the mocap): (index, distance in px)"""
    g = []
    for p in range(3):
        u = (
            project(Rm.inv().apply(J[p][ix[:12]] - th[8:11]), th)
            if np.isfinite(J[p]).all()
            else np.full((12, 2), np.nan)
        )
        if not np.isfinite(u).any():
            g.append(1e9)
        elif np.isfinite(ref).any():
            g.append(np.nanmean(np.linalg.norm(u - ref[:12], axis=1)))
        else:
            g.append(0 if alone else 1e9)
    p = int(np.argmin(g))
    return p, g[p]


def triangulate(V, tag):
    """robust intersection of the viewing rays of every joint; V: lift views of the same moment"""
    R = [Rot.from_rotvec(q["th"][5:8]).inv() for q in V]
    O = np.stack([r.apply(-q["th"][8:11]) for r, q in zip(R, V)])[:, None]  # camera centres (views, 1, 3)
    D = np.stack([r.apply(np.c_[rays(q["uv_" + tag]), np.ones(len(BP))]) for r, q in zip(R, V)])
    D /= np.linalg.norm(D, axis=2, keepdims=True) + 1e-9  # viewing directions (views, joints, 3)
    Q = np.eye(3) - D[..., None] * D[..., None, :]
    w = np.ones(D.shape[:2])
    for _ in range(5):
        A = (w[..., None, None] * Q).sum(0) + 1e-9 * np.eye(3)
        b = (w[..., None] * (Q @ O[..., None])[..., 0]).sum(0)
        x = np.linalg.solve(A, b[..., None])[..., 0]
        e = np.linalg.norm(np.cross(x - O, D), axis=2)
        w = 1 / np.sqrt(1 + (e / 0.03) ** 2)
    return x


def recordings(S):
    """lift recordings with verified sync: (participant, mocap file, cameras, annotated lifts per camera)"""
    Y = sync_checks(pd.read_pickle(W + "sync_group_all_split.pkl"))
    Y = Y[(Y.act == "lift") & Y.s.isin(S) & Y.accepted]
    O = pd.read_parquet(W + "match.parquet")
    G = pd.read_parquet(W + "segments.parquet")
    J = []
    for (s, mo), g in Y.groupby(["s", "mocap"]):
        C = []
        sg = {}
        for r in g.itertuples():
            m = O[(O.mocap == mo) & (O.cam == r.cam) & (O.act == "lift")]
            if len(m) != 1:
                continue
            m = m.iloc[0]
            q = G[
                (G.cam == r.cam)
                & (G.file == m.file)
                & (G.subject == s)
                & (G.params == m.params)
                & (G.activity == "lift")
            ]
            C.append(dict(cam=r.cam, file=m.file, params=m.params, th=r.th, off=r.off, err=r.err_even))
            sg[r.cam] = list(zip(q.start, q.end))
        if C:
            J.append((int(s), mo, C, sg))
    return J


V2 = os.environ.get("V2")  # folder of SyncMMH 2.x: every model is read from the released files (10 Hz), not from the work folders
BH = [15, 16, 27, 28, 29, 30, 31, 32, 23, 24, 11, 12, 13, 14, 25, 26]  # the 33 BlazePose landmarks
V2SETS = dict(
    bp=("blazepose", BH, H3), op=("openpose", C2, H3), hr=("hrnet", C2, H3), vp=("vitpose", C2, H3), nlf=("nlf", None, SM), sam=("sam3d_body", None, S3)
)


def raw_pixels(p):
    """undistorted image of the released 2D files (620 px focal length) -> pixels of the video"""
    return project(np.c_[(p - [960, 540]) / 620, np.ones(len(p))], np.r_[GLENS, np.zeros(6)])


def load_v2(mo, cam):
    """released pose of one recording in one camera: {(model, '2d' or '3d'): (frame, values)}"""
    if not hasattr(load_v2, "names"):
        R = pd.read_csv(W + "release/recordings.csv")
        load_v2.names = dict(zip(R.original_name, R.recording))
    rec, out = load_v2.names[mo], {}
    for m, i2, _ in V2SETS.values():
        for kind, key in (("2d", "keypoints"), ("3d", "joints")):
            f = f"{V2}/pose/{m}/{kind}/{rec[:3]}/{rec}.npz"
            if (kind == "2d" and i2 is None) or not os.path.exists(f):
                continue
            with np.load(f) as z:
                if f"{cam}_frame" in z.files:
                    out[m, kind] = z[f"{cam}_frame"], z[f"{cam}_{key}"].astype(float)
                    if (m, kind) == ("blazepose", "3d") and os.environ.get("BP3D") == "own":  # BlazePose's own 3D output, not the lifted one
                        out[m, kind] = z[f"{cam}_frame"], z[f"{cam}_joints_blazepose"].astype(float)
    return out


def window_v2(d, a0, a1, th, Rm):
    """median joints of every method in one window of the released frames; the same checks as for the work folders"""
    none3, none2, out = np.full((len(BP), 3), np.nan), np.full((len(BP), 2), np.nan), {}

    def win(key, ix):
        if key not in d:
            return np.zeros((0, len(ix), 3))
        fr, x = d[key]
        return x[(fr >= a0 - 3) & (fr <= a1 + 3)][:, ix]

    q = win(("blazepose", "2d"), BH)
    ref = out["uv"] = raw_pixels(med(q[..., :2])) if len(q) else none2
    seen = np.isfinite(ref).any()
    for m, (name, i2, i3) in V2SETS.items():
        q = win((name, "3d"), BH if m == "bp" and os.environ.get("BP3D") == "own" else i3)
        if i2 is None:  # 3D models: leave out frames in which the joints fall far from the BlazePose track
            Q = []
            for J in q:
                if np.isfinite(J).all():
                    u = project(Rm.inv().apply(J[:12] - th[8:11]), th)
                    if not seen or np.nanmean(np.linalg.norm(u - ref[:12], axis=1)) < 200:
                        Q.append(J)
            out[m] = med(np.array(Q)) if Q else none3
            continue
        out[m] = med(q) if len(q) else none3
        if m == "bp":
            continue
        q = win((name, "2d"), i2)
        uv = raw_pixels(med(q[..., :2])) if len(q) else none2
        if seen and np.isfinite(uv).any() and np.nanmean(np.linalg.norm(uv[:12] - ref[:12], axis=1)) >= 200:
            out[m], uv = none3, none2
        out[m + "uv"] = uv
    return out


def image_median(fr, uv, a0, a1):
    """median BlazePose image position of the joints between two frames"""
    k = (fr >= a0) & (fr <= a1)
    return med(uv[k][:, BP]) if k.sum() >= 3 else np.full((len(BP), 2), np.nan)


def lift_views(a):
    """joint positions at origin and destination of every lift view of one recording, for every method, and the mocap joints"""
    s, mo, C, segs = a
    X, src = load_markers(mo)
    M = np.stack([pairmid(X, m) for m in MC], 1)
    M[:, 8], M[:, 9] = hips(X)
    rows = []
    cams = {}
    for c in C:
        if V2:
            cams[c["cam"]] = load_v2(mo, c["cam"])
            continue
        z = np.load(f"{W}blazepose/{c['cam']}_s{s}_{c['params']}_{c['file']}.npz")
        f = f"{c['cam']}_s{s}_{c['file']}.npz"
        d = dict(
            z=(z["frame"], z["norm"][..., :2] * [1920, 1080], z["world"]),
            n=load_od(W + "nlf_od/" + f),
            s=load_od(W + "sam_od/" + f),
            k=load_kp(f),
        )
        cams[c["cam"]] = d
    for c in C:
        d = cams[c["cam"]]
        th = np.array(c["th"])
        Rm = Rot.from_rotvec(th[5:8])
        upc = Rm.apply(UPW)
        for st, en in segs[c["cam"]]:
            row = dict(
                s=s,
                mocap=mo,
                src=src,
                cam=c["cam"],
                params=c["params"],
                file=c["file"],
                start=st,
                end=en,
                cerr=c["err"],
                off=c["off"],
            )
            for tag, (a0, a1) in dict(o=(st, st + WIN), d=(en - WIN, en)).items():
                t = c["off"] + R2 * np.arange(a0, a1 + 1)
                P = med(at(M, t))
                row["ref_" + tag] = P
                row["refn_" + tag] = float(np.isfinite(at(M, t)[:, :12]).all((1, 2)).mean())
                if V2:
                    row.update({f"{k}_{tag}": x for k, x in window_v2(d, a0, a1, th, Rm).items()})
                    continue
                fr, uv, wo = d["z"]
                k = (fr >= a0) & (fr <= a1)
                row["bp_" + tag] = med(wo[k][:, BP]) if k.sum() >= 3 else np.full((len(BP), 3), np.nan)
                row["uv_" + tag] = image_median(fr, uv, a0, a1)
                for nm, key, ix, sc in (("nlf", "n", SM, 1000.0), ("sam", "s", S3, 1.0)):
                    if not d[key]:
                        row[f"{nm}_{tag}"] = np.full((len(BP), 3), np.nan)
                        continue
                    nf, j3 = d[key][:2]
                    Q = []
                    if SAME and nm == "nlf" and d["s"]:
                        u = np.isin(nf, d["s"][0])
                        nf, j3 = nf[u], j3[u]
                    for i in np.where((nf >= a0 - 3) & (nf <= a1 + 3))[0]:
                        J = j3[i] / sc
                        p, g = nearest(J, ix, th, Rm, row["uv_" + tag], np.isfinite(j3[i][:, 0, 0]).sum() == 1)
                        if g < 200:
                            Q.append(J[p][ix])
                    row[f"{nm}_{tag}"] = med(np.array(Q)) if Q else np.full((len(BP), 3), np.nan)
                for m in KP:
                    row[f"{m}_{tag}"], row[f"{m}uv_{tag}"] = keypoints(d["k"], m, st, a0, a1, row["uv_" + tag])
            row["up"] = upc
            row["th"] = th
            rows.append(row)
    # multi-camera 3D: the image positions of every model, from the cameras that saw the same moment (matched by the mocap clock)
    for r in rows:
        for tag in "od":
            for m in ("nlf", "sam"):
                P = r[f"{m}_{tag}"]
                r[f"{m}uv_{tag}"] = (
                    project(Rot.from_rotvec(r["th"][5:8]).inv().apply(P - r["th"][8:11]), r["th"])
                    if np.isfinite(P).all()
                    else np.full((len(BP), 2), np.nan)
                )
    for r in rows:
        for tag, f in (("o", "start"), ("d", "end")):
            t = r["off"] + R2 * r[f]
            same = [r] + [q for q in rows if q["cam"] != r["cam"] and abs(q["off"] + R2 * q[f] - t) < 20]
            for name, uv in ((MULTI[m], "uv" if m == "bp" else m + "uv") for m in ONE):
                V = [
                    {"th": q["th"], "uv_" + tag: q[f"{uv}_{tag}"]} for q in same if np.isfinite(q[f"{uv}_{tag}"]).all()
                ]
                r[f"{name}_{tag}"] = triangulate(V, tag) if len(V) >= 2 else np.full((len(BP), 3), np.nan)
                if name == "mv":
                    r["mvn_" + tag] = len(V)
    return rows, M


def verticals(r):
    """every method with its vertical direction: the world axis, or the calibrated vertical in the axes of the camera"""
    return [("ref", UPW)] + [(m, r["up"]) for m in ONE] + [(m, UPW) for m in MULTI.values()]


def job(a):
    rows, M = lift_views(a)
    keep = []
    for r in rows:
        k = {
            q: r[q]
            for q in (
                "s",
                "mocap",
                "src",
                "cam",
                "params",
                "file",
                "start",
                "end",
                "cerr",
                "refn_o",
                "refn_d",
                "mvn_o",
                "mvn_d",
            )
        }
        for sh in (1, 3, 6, 15, 30):  # the mocap itself read at the wrong time: cost of imperfect synchronisation
            for tag, (a0, a1) in dict(o=(r["start"], r["start"] + WIN), d=(r["end"] - WIN, r["end"])).items():
                P = med(at(M, r["off"] + sh + R2 * np.arange(a0, a1 + 1)))
                k[f"sh{sh}_H{tag}"], k[f"sh{sh}_V{tag}"], k[f"sh{sh}_A{tag}"] = (
                    variables(P, UPW) if np.isfinite(P[:8]).all() else (np.nan,) * 3
                )
        for m, up in verticals(r):
            for tag in "od":
                P = r[f"{m}_{tag}"][:12]
                k[f"{m}_H{tag}"], k[f"{m}_V{tag}"], k[f"{m}_A{tag}"] = (
                    variables(P, up) if np.isfinite(P[:8]).all() else (np.nan,) * 3
                )
            for tag in "od":  # body size: trunk plus mean leg length, used for the known-stature condition
                P = r[f"{m}_{tag}"][:12]
                k[f"{m}_L{tag}"] = (
                    (
                        np.linalg.norm(P[10:12].mean(0) - P[8:10].mean(0))
                        + (np.linalg.norm(P[8] - P[2]) + np.linalg.norm(P[9] - P[3])) / 2
                    )
                    * 100
                    if np.isfinite(P).all()
                    else np.nan
                )
            for tag in "od":  # joint error after removing translation (root = hip centre), camera frame -> world
                P, Q = r[f"{m}_{tag}"][:12], r[f"ref_{tag}"][:12]
                if m in ONE:
                    P = Rot.from_rotvec(r["th"][5:8]).inv().apply(P) if np.isfinite(P).all() else P
                e = (P - P[8:10].mean(0)) - (Q - Q[8:10].mean(0))
                jj = [0, 1, 2, 3]
                k[f"{m}_mpjpe_{tag}"] = np.linalg.norm(e[jj], axis=1).mean() * 100
                for g, ab in dict(wrist=[0, 1], ankle=[2, 3], shoulder=[10, 11]).items():
                    k[f"{m}_e_{g}_{tag}"] = np.linalg.norm(e[ab], axis=1).mean() * 100
        keep.append(k)
    return keep


if __name__ == "__main__":
    J = recordings([int(x) for x in sys.argv[1:]] or SUBJECTS)
    with ProcessPoolExecutor(int(os.environ.get("NP", "16"))) as P:
        D = pd.DataFrame(sum(P.map(job, J), []))
    # a comparison run with BlazePose's own 3D output must not replace the file the paper reads
    D.to_parquet(W + ("rnle_same.parquet" if SAME else "rnle_bp3d_own.parquet" if os.environ.get("BP3D") == "own" else "rnle.parquet"))
    print("lift views", len(D), "recordings", len(J))
    for m in (*ONE, *MULTI.values()):
        print(
            m,
            "available %.2f" % D[m + "_Ho"].notna().mean(),
            {
                v: "bias %.1f mae %.1f"
                % ((D[f"{m}_{v}o"] - D[f"ref_{v}o"]).median(), (D[f"{m}_{v}o"] - D[f"ref_{v}o"]).abs().median())
                for v in "HVA"
            },
            "joint err cm %.1f" % D[m + "_mpjpe_o"].median(),
        )
    print(
        "reference H,V,A quartiles",
        D[["ref_Ho", "ref_Vo", "ref_Ao"]].quantile([0.25, 0.5, 0.75]).round(0).to_dict("list"),
    )
