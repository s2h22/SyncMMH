"""Validation of a SyncMMH release folder (2.0 and later, any frame rate). Every check is independent of the export code.
Exit code 1 if any check fails. Writes DATA/../validation_<name>.json with all numbers.

Usage: 63_validate.py DATA [STEP]        STEP = distance between frames (6 at 10 Hz, 3 at 20 Hz, 2 at 30 Hz, 1 at 60 Hz)
Environment: PREV = folder of the previous release (frames kept, values unchanged, trials not lost)
             OLD  = folder of release 1.3 (its BlazePose result, an independent run on every frame, checks the frame numbers)
             NAMES = text file with words that must not appear anywhere (one per line; never printed); NONAMES=1 to run without
             ACCEPT = text file with lines "recording camera": views whose warnings were read and explained (docs/validation)
             ALLOW_FIRST=1: release 2.0 only, the first grid frame of a trial may be missing (known, see docs/VERIFY.md)
             LIFT_TOL = accepted change (m) of the lifted 3D joints against PREV when frames were added (default 0.0001)
             LOADER = folder of load_recording.py, NP = processes

Checks (F = fails the release, W = reported):
 1 F  layout: sheets, columns, one file per recording and model, array names, shapes, joint names
 2 F  table: unique trial and camera, frames and samples ordered, timing model reproduces the stored samples
 3 F  frames: on the grid of STEP, increasing, inside a trial, identical for all models of a camera, counts equal the table
 4 F  values: finite or NaN only, image positions and scores in range, body segment lengths plausible
 5 F  timing: the delay that brings each model closest to the motion capture is near zero (scan of +-0.3 s)
 6 F  accuracy: median distance to motion capture per model and tier within fixed limits; no single view far outside (ACCEPT)
 7 F  sides: left and right joints not exchanged in any view
 8 F  lifting variables, weight limits, shelf levels and completeness of the table recomputed from the motion capture file
 9 F  frame numbers against the BlazePose result of release 1.3 (OLD)
10 F  previous release (PREV): no trial or frame lost, stored values unchanged
11 F  privacy: no forbidden word, home path, address or non-English text in any table, array of names or file name
"""
import json
import os
import re
import sys
import warnings
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [os.environ.get("LOADER", os.path.join(HERE, "..")), os.path.join(HERE, "..", "SyncMMH", "scripts")]
from load_recording import CENTER, COMMON, F, MODELS, Recording  # noqa: E402

KINDS = [(m, k) for m in MODELS for k in ("2d", "3d") if not (k == "2d" and m in ("nlf", "sam3d_body"))]
NJ = {("blazepose", "2d"): 33, ("openpose", "2d"): 17, ("hrnet", "2d"): 17, ("vitpose", "2d"): 17, ("blazepose", "3d"): 17,
      ("openpose", "3d"): 17, ("hrnet", "3d"): 17, ("vitpose", "3d"): 17, ("nlf", "3d"): 24, ("sam3d_body", "3d"): 70}
LIMIT = {"2d": 10.0, "3d": 110.0}  # median distance to motion capture per model and tier: px, mm
VIEW = {"2d": 40.0, "3d": 250.0}  # a single camera view beyond this is listed
LAGS = np.arange(-18, 19)  # motion capture samples (60 Hz)
SWAP = [i + 1 if i % 2 == 0 else i - 1 for i in range(12)]  # COMMON alternates left, right
SEG = [("left_shoulder", "left_elbow"), ("left_elbow", "left_wrist"), ("left_hip", "left_knee"), ("left_knee", "left_ankle"),
       ("right_shoulder", "right_elbow"), ("right_elbow", "right_wrist"), ("right_hip", "right_knee"), ("right_knee", "right_ankle")]


def med(x):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return float(np.nanmedian(x)) if np.size(x) else np.nan


def variables(P):
    """H, V (cm) and asymmetry angle (deg) from 16 joints, written from the definition in the paper, not imported"""
    up = np.array([0, 1.0, 0])
    hands, ankles = P[:2].mean(0), P[2:4].mean(0)
    h = hands - ankles
    hh = h - up * h[1]
    n = lambda v: v / (np.linalg.norm(v) + 1e-9)
    f = n(P[6] - P[4]) + n(P[7] - P[5])
    f[1] = 0
    fh = np.cross(P[8] - P[9], up)
    if np.linalg.norm(f) < 0.3 and np.isfinite(fh).all():
        f = fh
    return np.linalg.norm(hh) * 100, (hands[1] - min(P[2, 1], P[3, 1]) + 0.08) * 100, np.degrees(np.arccos(np.clip(n(f) @ n(hh), -1, 1)))


LEVEL = dict(small=(70, 105, 137, 170), medium=(72, 107, 139, 172), large=(82, 122, 167))  # hand heights between shelf levels, cm


def rwl(H, V, D, A):
    """recommended weight limit (Waters et al., 1993): frequency multiplier 1, fair coupling (0.95 below 75 cm, else 1)"""
    if not np.isfinite([H, V, D, A]).all():
        return np.nan
    hm = 1.0 if H <= 25 else 0.0 if H > 63 else 25 / H
    vm = 0.0 if not 0 <= V <= 175 else 1 - 0.003 * abs(V - 75)
    dm = 1.0 if D <= 25 else 0.82 + 4.5 / D
    am = 0.0 if A > 135 else 1 - 0.0032 * A
    return 23 * hm * vm * dm * am * (0.95 if V < 75 else 1.0)


def one(a):
    try:
        return _one(a)
    except Exception as e:  # a file the checks cannot read is a failure, not a crash
        return [(1, f"{a[1]}: check stopped with {e!r}")], []


def _one(a):
    root, name, T, step, prev, old = a
    E, S = [], []  # errors (check, text), statistics rows
    try:
        r = Recording(root, name)
    except Exception as e:
        return [(1, f"{name}: motion capture file unreadable {e!r}")], []
    if r.markers.shape[1:] != (37, 3) or r.joints.shape != (len(r.markers), 16, 3) or len(r.joint_names) != 16:
        E.append((1, f"{name}: motion capture shapes {r.markers.shape} {r.joints.shape}"))
    if not np.isfinite(r.joints[np.isfinite(r.joints)]).all() or np.nanmax(np.abs(r.markers)) > 20:
        E.append((4, f"{name}: motion capture values out of range"))
    # 8: lifting variables of each trial from the motion capture
    for t in T.drop_duplicates("trial").itertuples():
        pres = round(float(np.isfinite(r.joints[max(0, int(t.mocap_start_sample)) : int(t.mocap_end_sample) + 1, :, 0]).mean()), 3)
        if abs(pres - t.mocap_joints_present) > 0.0015:
            E.append((8, f"{t.trial}: mocap_joints_present table {t.mocap_joints_present} recomputed {pres}"))
        got = {}
        for tag, (i, j) in dict(origin=(t.mocap_start_sample, t.mocap_start_sample + 12), destination=(t.mocap_end_sample - 12, t.mocap_end_sample)).items():
            if j <= 0:
                continue
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                P = np.nanmedian(r.joints[max(0, int(round(i))) : max(0, int(round(j))) + 1], 0)
                H, V, A = variables(P)
            got[tag] = (H, V, A)
            lv = {int(np.searchsorted(LEVEL[t.box], V + e)) + 1 for e in (-0.06, 0.06)} if np.isfinite(V) else None  # the table rounds V to 0.1 cm
            have = getattr(t, f"shelf_level_{tag}")
            if (lv is None) != pd.isna(have) or (lv is not None and int(have) not in lv):
                E.append((8, f"{t.trial} {tag}: shelf level table {have} recomputed {lv}"))
            for val, want, tol in ((H, getattr(t, f"H_{tag}_cm"), 0.11), (V, getattr(t, f"V_{tag}_cm"), 0.11), (A, getattr(t, f"A_{tag}_deg"), 0.11)):
                if np.isfinite(val) != np.isfinite(want) or (np.isfinite(val) and abs(val - want) > tol):
                    E.append((8, f"{t.trial} {tag}: table {want} recomputed {val:.2f}"))
        if len(got) == 2:
            D = abs(got["destination"][1] - got["origin"][1])
            for tag in got:
                w, have = rwl(got[tag][0], got[tag][1], D, got[tag][2]), getattr(t, f"RWL_{tag}_kg")
                near = abs(got[tag][1] - 75) < 0.06 and np.isfinite(w) and np.isfinite(have) and min(abs(w - have), abs(w / 0.95 - have), abs(w * 0.95 - have)) <= 0.06  # table V is rounded: either side of 75 cm
                if not near and (np.isfinite(w) != np.isfinite(have) or (np.isfinite(w) and abs(w - have) > 0.06)):
                    E.append((8, f"{t.trial} {tag}: RWL table {have} recomputed {w:.2f}"))
    P0 = None
    if prev and os.path.exists(os.path.join(prev, "mocap", name[:3], name + ".npz")):
        P0 = Recording(prev, name)
        for k in P0.data:  # markers, joints, names and the fit of every camera
            if k not in r.data or not (np.array_equal(P0.data[k], r.data[k], equal_nan=True) if P0.data[k].dtype.kind == "f" else np.array_equal(P0.data[k], r.data[k])):
                E.append((10, f"{name}: motion capture file differs from the previous release in {k}"))
    O = None
    if old and os.path.exists(f"{old}/recordings/{name[:3]}/{name}.npz"):
        with np.load(f"{old}/recordings/{name[:3]}/{name}.npz") as z:
            O = {k: z[k] for k in z.files if k.endswith(("_frame", "_image"))}
    for cam, t in T.groupby("camera"):
        if cam not in r.cameras:
            E.append((1, f"{name} {cam}: no camera fit in the motion capture file"))
            continue
        base = None
        inside_any = None
        for m, k in KINDS:
            p = r.pose(m, cam, k)
            if p is None:
                E.append((1, f"{name} {cam}: {m} {k} missing"))
                continue
            key = "keypoints" if k == "2d" else "joints"
            x, f, ms = p[key].astype(float), p["frame"], p["mocap_sample"]
            if x.shape != (len(f), NJ[m, k], 3) or len(p["names"]) != NJ[m, k] or len(ms) != len(f):
                E.append((1, f"{name} {cam} {m} {k}: shape {x.shape}, {len(p['names'])} names"))
                continue
            if not set(COMMON) <= set(p["names"]) or (k == "3d" and not {q for pair in SEG for q in pair} <= set(p["names"])):
                E.append((1, f"{name} {cam} {m} {k}: joint names lack the shared joints"))
                continue
            # 3: frames
            if len(f) == 0 or (f % step).any() or (np.diff(f) <= 0).any():
                E.append((3, f"{name} {cam} {m} {k}: frames not on the grid of {step} or not increasing"))
            inside = np.zeros(len(f), bool)
            for q in t.itertuples():
                w = (f >= q.start_frame) & (f <= q.end_frame)
                inside |= w
                n = int(np.isfinite(x[w][..., 0]).any(1).sum())
                if n != getattr(q, f"{m}_{k}_frames"):
                    E.append((3, f"{q.trial} {cam} {m} {k}: {n} frames with values, table says {getattr(q, f'{m}_{k}_frames')}"))
            if not inside.all():
                E.append((3, f"{name} {cam} {m} {k}: {int((~inside).sum())} frames outside every trial"))
            if base is None:
                base = (f, ms)
                for q in t.itertuples():  # frames of the grid that the trial should have
                    want = len(range(-(-q.start_frame // step) * step, q.end_frame + 1, step))
                    S.append(dict(kind="cover", recording=name, camera=cam, tier=q.tier, trial=q.trial, have=int(((f >= q.start_frame) & (f <= q.end_frame)).sum()), want=want, table=q.pose_frames,
                                  first=bool(np.isin(-(-q.start_frame // step) * step, f)), last=bool(np.isin(q.end_frame // step * step, f))))
                if np.abs(ms - (t.offset_frames.iloc[0] + t.rate.iloc[0] * f)).max() > 0.002:
                    E.append((2, f"{name} {cam}: stored samples differ from offset + rate x frame"))
            elif not (np.array_equal(base[0], f) and np.array_equal(base[1], ms)):
                E.append((3, f"{name} {cam} {m} {k}: frames differ from the other models"))
            # 4: values
            fin = np.isfinite(x)
            if np.isinf(x).any() or (fin.any(2) != fin.all(2))[..., None].any() and k == "3d":
                E.append((4, f"{name} {cam} {m} {k}: infinite or half-missing values"))
            present = float(fin[..., 0].any(1).mean()) if len(f) else 0.0
            if k == "2d":
                xy, sc = x[..., :2][fin[..., 0]], x[..., 2][fin[..., 2]]
                if len(xy) and (np.abs(xy - CENTER).max() > 6000 or sc.min() < -0.01 or sc.max() > 1.5):
                    E.append((4, f"{name} {cam} {m} 2d: positions or scores out of range ({np.abs(xy - CENTER).max():.0f} px, {sc.min():.2f} to {sc.max():.2f})"))
            else:
                L = np.stack([np.linalg.norm(x[:, p["names"].index(a)] - x[:, p["names"].index(b)], axis=1) for a, b in SEG], 1)
                bad = float(((L < 0.12) | (L > 0.65)).mean()) if np.isfinite(L).any() else 0.0
                S.append(dict(kind="segments", recording=name, camera=cam, model=m, tier=t.tier.iloc[0], bad=bad, median=med(L)))
            # 5, 6, 7: distance to the motion capture at shifted times, and with the sides exchanged
            idx = [p["names"].index(n) for n in COMMON]
            est = x[:, idx, :2] if k == "2d" else x[:, idx]
            J = [r.joint_names.index(n) for n in COMMON]

            def dist(shift, swap=False):
                ref = r.at(ms + shift)[:, J]
                e = est[:, SWAP] if swap else est
                if k == "2d":
                    return med(np.linalg.norm(r.project(ref, cam) - e, axis=-1))
                ref = r.in_camera(ref, cam)
                both = np.isfinite(ref[..., :1]) & np.isfinite(e[..., :1])
                a, b = np.where(both, ref, np.nan), np.where(both, e, np.nan)
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    return med(np.linalg.norm((a - np.nanmean(a, 1, keepdims=True)) - (b - np.nanmean(b, 1, keepdims=True)), axis=-1)) * 1000

            if present > 0:
                c = np.array([dist(s) for s in LAGS])
                if np.isfinite(c).all():
                    i = int(np.argmin(c))
                    lag = float(LAGS[i])
                    if 0 < i < len(c) - 1 and c[i - 1] + c[i + 1] - 2 * c[i] > 0:  # parabola through the minimum
                        lag += 0.5 * (c[i - 1] - c[i + 1]) / (c[i - 1] + c[i + 1] - 2 * c[i])
                    S.append(dict(kind="view", recording=name, camera=cam, model=m, k=k, tier=t.tier.iloc[0], frames=len(f), present=present, error=float(c[len(c) // 2]),
                                  lag=lag, gain=float(c[len(c) // 2] - c[i]), contrast=float(c.max() - c.min()), swapped=dist(0, True)))
                else:
                    S.append(dict(kind="view", recording=name, camera=cam, model=m, k=k, tier=t.tier.iloc[0], frames=len(f), present=present, error=np.nan, lag=np.nan, gain=np.nan, contrast=np.nan, swapped=np.nan))
            else:
                E.append((1, f"{name} {cam} {m} {k}: no values"))
            # 9: BlazePose of release 1.3, which was run on every video frame
            if O is not None and (m, k) == ("blazepose", "2d") and cam + "_frame" in O:
                sys.path.insert(0, HERE)
                from synclib import rays

                u = rays(O[cam + "_image"][..., :2] * [1920, 1080]) * F + CENTER  # (n, 22, 2): landmarks 11 to 32
                best = []
                SH = (-12, -6, -2, -1, 0, 1, 2, 6, 12)
                for sh in SH:
                    j = np.searchsorted(O[cam + "_frame"], f + sh).clip(0, len(u) - 1)
                    ok = O[cam + "_frame"][j] == f + sh
                    best.append(med(np.linalg.norm(u[j[ok]][:, :16] - x[ok][:, 11:27, :2], axis=-1)) if ok.sum() > 20 else np.nan)
                if np.isfinite(best).all():
                    S.append(dict(kind="old", recording=name, camera=cam, tier=t.tier.iloc[0], shift=SH[int(np.argmin(best))], error=best[4], best=min(best)))
            # 10: previous release
            if P0 is not None:
                q = P0.pose(m, cam, k)
                if q is not None:
                    j = np.searchsorted(f, q["frame"]).clip(0, max(len(f) - 1, 0))
                    ok = len(f) > 0 and (f[j] == q["frame"]).all()
                    if not ok:
                        E.append((10, f"{name} {cam} {m} {k}: frames of the previous release are missing"))
                    else:
                        lifted = k == "3d" and m in ("blazepose", "openpose", "hrnet", "vitpose")  # VideoPose3D sees the added frames too
                        for kk in q:
                            if kk in ("names", "frame"):
                                continue
                            tol = float(os.environ.get("LIFT_TOL", 1e-4)) if lifted and kk == "joints" else 1e-4
                            if kk not in p or not np.allclose(np.asarray(p[kk], float)[j], np.asarray(q[kk], float), equal_nan=True, atol=tol):
                                E.append((10, f"{name} {cam} {m} {k}: {kk} differs from the previous release"))
    return E, S


def words(root, forbidden):
    """every text the release contains: table cells, names inside arrays, file names"""
    bad = []
    pat = re.compile(r"/home/|/media/|/Users/|[A-Za-z]:\\|@[a-z0-9.-]+\.[a-z]{2,}|Sub\d\d_|[^\x00-\x7f]", re.I)
    low = [w.lower() for w in forbidden]

    def scan(where, texts):
        for s in texts:
            s = str(s)
            if pat.search(s) or any(re.search(rf"(?<![a-z]){re.escape(w)}(?![a-z])", s.lower()) for w in low):
                bad.append(where)
                return

    X = pd.read_excel(root + "/metadata.xlsx", sheet_name=None)
    for n, t in X.items():
        scan(f"metadata.xlsx sheet {n}", list(t.columns) + [v for c in t.columns if not pd.api.types.is_numeric_dtype(t[c]) for v in t[c].dropna().unique()])
    import zipfile

    with zipfile.ZipFile(root + "/metadata.xlsx") as z:
        scan("metadata.xlsx properties", [z.read(n).decode("utf8", "ignore") for n in z.namelist() if n.startswith("docProps/")])
    for d, _, fs in os.walk(root):
        for f in fs:
            scan("file name " + f, [f])
            if f.endswith(".npz") and not os.path.abspath(d).startswith(os.path.join(os.path.abspath(root), "zip")):
                with np.load(os.path.join(d, f)) as z:
                    for k in z.files:
                        if z[k].dtype.kind in "USO":
                            scan(f"{f} {k}", z[k].ravel().tolist())
                        scan(f"{f} key", [k])
    return bad


if __name__ == "__main__":
    root, step = sys.argv[1].rstrip("/"), int(sys.argv[2]) if len(sys.argv) > 2 else 6
    prev, old = os.environ.get("PREV"), os.environ.get("OLD")
    fails, warns, N = [], [], {}
    accept = {tuple(x.split()[:2]) for x in open(os.environ["ACCEPT"]) if x.strip() and not x.startswith("#")} if os.environ.get("ACCEPT") else set()

    def check(n, ok, text, info="", warn=False):
        print(("OK  " if ok else "WARN" if warn else "FAIL"), f"{n:2d}", text, "" if ok else str(info)[:400], flush=True)
        if not ok:
            (warns if warn else fails).append(f"{n} {text}: {info}")

    def views(n, text, V_):
        """a fault in a single camera view fails the release unless the view is listed in ACCEPT (read and explained)"""
        new = V_[np.array([(a, b) not in accept for a, b in zip(V_.recording, V_.camera)], bool)]
        cols = [c for c in ("recording", "camera", "model", "k") if c in V_]
        check(n, new.empty, text + (f" ({len(V_) - len(new)} accepted)" if len(V_) != len(new) else ""), f"{len(new)}: {new[cols].drop_duplicates().head(12).values.tolist()}")

    X = pd.read_excel(root + "/metadata.xlsx", sheet_name=None)
    T = X.get("trials", pd.DataFrame())
    counts = [f"{m}_{k}_frames" for m, k in KINDS]
    need = "trial participant activity box direction shelves shelf_level_origin shelf_level_destination duration_s H_origin_cm V_origin_cm A_origin_deg H_destination_cm V_destination_cm A_destination_deg D_cm RWL_origin_kg RWL_destination_kg recording mocap_file mocap_start_sample mocap_end_sample mocap_joints_present camera video start_frame end_frame offset_frames rate tier aligned_with confirmed_by pose_frames".split() + counts
    check(1, list(X) == ["trials", "participants", "boxes", "shelves"] and set(need) == set(T.columns) - {"frames_from"}, "sheets and columns of metadata.xlsx", (list(X), set(need) ^ set(T.columns)))
    check(1, "frames_from" in T or step == 6, "origin of the frames given (column frames_from, since 2.1)")
    if "frames_from" in T:  # since 2.1: views without an annotation take their frames from the motion capture samples of the trial
        A = T[T.frames_from == "motion capture"]
        gap = [abs((A[f"mocap_{e}_sample"] - A.offset_frames) / A.rate - A[f"{e}_frame"]).max() if len(A) else 0 for e in ("start", "end")]
        check(2, T.frames_from.isin(["annotation", "motion capture"]).all() and max(gap) <= 0.51, "frames taken from the motion capture follow the timing of their camera", (len(A), gap))
    files = {(m, k): {f[:-4] for _, _, fs in os.walk(f"{root}/pose/{m}/{k}") for f in fs} for m, k in KINDS}
    files["mocap"] = {f[:-4] for _, _, fs in os.walk(root + "/mocap") for f in fs}
    check(1, all(v == set(T.recording) for v in files.values()), "one file per recording for the motion capture and every model", {str(k): len(v) for k, v in files.items() if v != set(T.recording)})
    extra = [d for d in os.listdir(root + "/pose") if d not in MODELS] + [d for m in ("nlf", "sam3d_body") if os.path.isdir(f"{root}/pose/{m}/2d") for d in [m + "/2d"]]
    check(1, not extra, "no unexpected folder", extra)
    P = X["participants"]
    check(1, set(T.participant) <= set(P.participant) and set(T.box) <= set(X["boxes"].box) and T.participant.eq(T.trial.str[:3]).all() and T.recording.eq(T.trial.str[:-4]).all(), "trials refer to participants, boxes and recordings")
    # 2
    check(2, not T.duplicated(["trial", "camera"]).any() and T.activity.isin(["lift", "carry"]).all() and T.tier.isin(list("ABS")).all() and T.camera.isin([f"c{i}" for i in range(1, 6)]).all(), "one row per trial and camera, known activities, tiers and cameras")
    g = T.groupby("trial")
    same = [c for c in need[: need.index("camera")] if g[c].nunique(dropna=False).max() > 1]
    check(2, not same, "values of a trial are the same in all its camera rows", same)
    check(2, (T.start_frame < T.end_frame).all() and (T.start_frame >= 0).all() and (T.mocap_start_sample < T.mocap_end_sample).all() and T.rate.between(0.999, 1.003).all(), "frames and samples ordered, rate near 1.001")
    # each camera was annotated separately, so its start differs from the start of the trial by the annotation, not by the timing
    d = T.offset_frames + T.rate * T.start_frame - T.mocap_start_sample
    N["start_sample_difference"] = dict(median=float(d.median()), p99=float(d.abs().quantile(0.99)), max=float(d.abs().max()))
    check(2, abs(d.median()) < 1 and d.abs().quantile(0.99) < 45 and d.abs().max() < 180, "start of a trial in each video maps to its start in the motion capture (median within 1 sample, 99% within 0.75 s)", N["start_sample_difference"])
    check(2, (g.offset_frames.nunique() <= g.camera.nunique()).all() and T.groupby(["recording", "camera"]).offset_frames.nunique().max() == 1, "one offset per recording and camera")
    check(2, ((T.mocap_end_sample - T.mocap_start_sample) / 60 - T.duration_s).abs().max() < 0.02, "duration equals the sample range")
    more = [m for m in ("blazepose", "openpose", "hrnet", "vitpose") if (T[f"{m}_3d_frames"] > T[f"{m}_2d_frames"]).any()]
    check(3, not more and (T[counts].max(axis=1) <= T.pose_frames).all(), "no 3D joints from a frame without image positions, no model with more frames than the view", more)
    D = (T.V_destination_cm - T.V_origin_cm).abs()
    check(8, ((D - T.D_cm).abs().dropna() < 0.15).all(), "vertical travel equals the difference of the two heights")
    # per recording
    with ProcessPoolExecutor(int(os.environ.get("NP", 8))) as p:
        R = list(p.map(one, [(root, n, t, step, prev, old) for n, t in T.groupby("recording")]))
    E = [e for r in R for e in r[0]]
    S = pd.DataFrame([s for r in R for s in r[1]])
    names = {1: "arrays, shapes and joint names of every file", 3: "frames on the grid, inside trials, shared by all models, counts equal the table", 4: "values in range",
             8: "lifting variables recomputed from the motion capture", 10: "previous release: nothing lost or changed", 2: "stored samples follow the timing model"}
    for n, text in names.items():
        if n == 10 and not prev:
            continue
        e = [x[1] for x in E if x[0] == n]
        check(n, not e, text, f"{len(e)} problems, first: {e[:3]}")
    C = S[S.kind == "cover"]
    N["coverage"] = dict(frames=int(C.have.sum()), expected=int(C.want.sum()), share=float(C.have.sum() / C.want.sum()), views_below_90=int((C.have < 0.9 * C.want).sum()), views=len(C))
    check(3, C.have.sum() / C.want.sum() > 0.98 and (C.have == C.table).all() and len(C) == len(T), "frames of the grid present (at least 98% of those the trials span)", N["coverage"])
    N["coverage"].update(without_first=float(1 - C["first"].mean()), without_last=float(1 - C["last"].mean()))
    check(3, C["first"].mean() > 0.98 and C["last"].mean() > 0.98, "every trial has its first and last frame of the grid (98% of views)", {k: round(N["coverage"][k], 4) for k in ("without_first", "without_last")}, warn=bool(os.environ.get("ALLOW_FIRST")))
    G = S[S.kind == "segments"]
    N["segments"] = G.groupby("model").agg(bad=("bad", "mean"), median=("median", "median")).round(4).to_dict("index")
    check(4, (G.groupby("model").bad.mean() < 0.02).all(), "arm and leg segments between 12 and 65 cm in 98% of frames", N["segments"])
    views(4, "no view with implausible segments in most frames", G[G.bad > 0.5])
    V = S[S.kind == "view"]
    ok = V[V.contrast > np.where(V.k == "2d", 3, 20)]  # views in which the body moved enough to tell the delay
    tab = V.groupby(["k", "model", "tier"]).agg(views=("error", "size"), error=("error", "median"), p95=("error", lambda x: x.quantile(0.95)), present=("present", "mean")).round(2)
    lag = ok.groupby(["k", "model"]).agg(views=("lag", "size"), median=("lag", "median"), abs_median=("lag", lambda x: x.abs().median()), within3=("lag", lambda x: (x.abs() <= 3).mean()), beyond6=("lag", lambda x: (x.abs() > 6).mean())).round(3)
    print(tab.to_string(), "\n", lag.to_string(), flush=True)
    N["accuracy"] = {" ".join(k): v for k, v in tab.to_dict("index").items()}
    N["delay"] = {" ".join(k): v for k, v in lag.to_dict("index").items()}
    check(5, len(lag) == len(KINDS) and (lag["median"].abs() < 1.0).all() and (lag.within3 > 0.9).all(), "delay to the motion capture: median within 1 sample and 90% of views within 3 samples, every model", lag[["median", "within3"]].to_dict("index"))
    late = ok[ok.lag.abs() > 6].groupby(["recording", "camera"]).size()
    late = late[late >= 3].reset_index()  # at least three models agree that the view is shifted
    views(5, "no view that several models place more than 0.1 s off", late)
    N["shifted_views"] = late[["recording", "camera"]].values.tolist()
    bad = tab[tab.error > [LIMIT[i[0]] for i in tab.index]]
    check(6, len(tab) == T.tier.nunique() * len(KINDS) and bad.empty and (tab.present > 0.97).all(), f"median distance to motion capture below {LIMIT['2d']:.0f} px and {LIMIT['3d']:.0f} mm for every model and tier, values in 97% of frames", bad.to_dict("index") or tab.present.to_dict())
    far = V[V.error > V.k.map(VIEW)]
    views(6, "no single view far from the motion capture", far)
    N["far_views"] = far[["recording", "camera", "model", "k", "error"]].values.tolist()
    sw = V[V.swapped < V.error]
    views(7, "left and right not exchanged in any view", sw)
    if old:
        Q = S[S.kind == "old"]
        Q = Q[Q.best < 15]  # views in which the earlier run followed the same person
        off = Q[(Q["shift"] != 0) & (Q.error - Q.best > 0.3)]  # another frame fits clearly better
        N["old_blazepose"] = dict(views=len(Q), shifted=len(off), median_px=float(Q.error.median()) if len(Q) else None, list=off[["recording", "camera", "shift"]].values.tolist())
        check(9, len(Q) > 0.6 * V.groupby(["recording", "camera"]).ngroups and len(off) <= 0.01 * len(Q), "frame numbers agree with the BlazePose result of release 1.3", N["old_blazepose"])
    if prev:
        T0 = pd.read_excel(prev + "/metadata.xlsx", sheet_name="trials")
        lost = set(zip(T0.trial, T0.camera)) - set(zip(T.trial, T.camera))
        m = T0.merge(T, on=["trial", "camera"], suffixes=("_a", "_b"))
        moved = [c for c in ("start_frame", "end_frame", "offset_frames", "rate", "tier", "video") if not m[c + "_a"].equals(m[c + "_b"])]
        new = T[~pd.MultiIndex.from_frame(T[["trial", "camera"]]).isin(pd.MultiIndex.from_frame(T0[["trial", "camera"]]))]
        N["added_views"] = len(new)
        if "frames_from" in T:
            was = T0.frames_from if "frames_from" in T0 else pd.Series("annotation", T0.index)
            b = T0[["trial", "camera"]].assign(was=was).merge(T[["trial", "camera", "frames_from"]], on=["trial", "camera"])
            check(10, (b.was == b.frames_from).all(), "previous release: origin of the frames unchanged", int((b.was != b.frames_from).sum()))
        check(10, not lost and not moved, "previous release: every trial and camera kept, timing unchanged", (len(lost), moved))
    forbidden = [w.strip() for w in open(os.environ["NAMES"]) if w.strip()] if os.environ.get("NAMES") else []
    check(11, bool(forbidden) or bool(os.environ.get("NONAMES")), "a list of forbidden words was given (NAMES)")
    b = words(root, forbidden)
    check(11, not b, f"no forbidden word ({len(forbidden)} given), path or address in any text of the release", b[:5])
    N.update(step=step, rows=len(T), trials=int(T.trial.nunique()), recordings=int(T.recording.nunique()), fails=fails, warnings=warns)
    out = os.path.join(os.path.dirname(root), f"validation_{os.path.basename(root)}.json")
    json.dump(N, open(out, "w"), indent=1, default=float)
    S.to_parquet(out[:-5] + ".parquet")
    print(f"{len(fails)} failed, {len(warns)} warnings -> {out}")
    sys.exit(bool(fails))
