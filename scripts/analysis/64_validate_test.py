"""Test of 63_validate.py: a small copy of a release with one deliberate fault at a time; every fault must be reported.
The copy without a fault must pass first (ALLOW_BASE=1 to go on anyway, e.g. before a release is complete).
Usage: 64_validate_test.py DATA TMP [STEP] [participant]   (same environment as 63_validate.py)"""
import json
import os
import shutil
import subprocess
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
src, tmp = sys.argv[1].rstrip("/"), sys.argv[2].rstrip("/")
step = sys.argv[3] if len(sys.argv) > 3 else "6"
who = sys.argv[4] if len(sys.argv) > 4 else "s07"


def subset(dst):
    shutil.rmtree(dst, ignore_errors=True)
    for d, _, fs in os.walk(src):
        if os.path.basename(d) == who:
            shutil.copytree(d, dst + d[len(src):])
    X = pd.read_excel(src + "/metadata.xlsx", sheet_name=None)
    X["trials"] = X["trials"][X["trials"].participant == who]
    with pd.ExcelWriter(dst + "/metadata.xlsx") as w:
        for n, t in X.items():
            t.to_excel(w, sheet_name=n, index=False)


def run(d, **env):
    """the reports of the validator for folder d: {(check number, full text)}"""
    out = os.path.join(os.path.dirname(d), f"validation_{os.path.basename(d)}.json")
    if os.path.exists(out):
        os.remove(out)
    o = subprocess.run([sys.executable, HERE + "/63_validate.py", d, step], capture_output=True, text=True, env={**os.environ, **env})
    if not os.path.exists(out):
        return {(0, "validator stopped: " + o.stderr[-300:])}, o.stdout
    N = json.load(open(out))
    return {(int(x.split()[0]), x) for x in N["fails"] + N["warnings"]}, o.stdout


def edit(d, model, kind, fn, rec=0):
    f = sorted(os.listdir(f"{d}/pose/{model}/{kind}/{who}"))[rec]
    p = f"{d}/pose/{model}/{kind}/{who}/{f}"
    with np.load(p) as z:
        q = {k: z[k] for k in z.files}
    fn(q)
    np.savez_compressed(p, **q)


def table(d, fn):
    X = pd.read_excel(d + "/metadata.xlsx", sheet_name=None)
    fn(X["trials"])
    with pd.ExcelWriter(d + "/metadata.xlsx") as w:
        for n, t in X.items():
            t.to_excel(w, sheet_name=n, index=False)


def mocap(d, fn):
    p = f"{d}/mocap/{who}/" + sorted(os.listdir(f"{d}/mocap/{who}"))[0]
    with np.load(p) as z:
        q = {k: z[k] for k in z.files}
    fn(q)
    np.savez_compressed(p, **q)


def cams(q):
    return sorted({k[:2] for k in q if k.endswith("_frame")})


def roll(q):  # values stored two rows late in the first camera
    c = cams(q)[0]
    for k in ("keypoints", "joints"):
        if f"{c}_{k}" in q:
            q[f"{c}_{k}"] = np.roll(q[f"{c}_{k}"], 2, 0)


def every(d, fn):
    for m in os.listdir(d + "/pose"):
        for k in os.listdir(f"{d}/pose/{m}"):
            edit(d, m, k, fn)


def swap(q):
    n = [str(x) for x in q["joint_names"]]
    for c in cams(q):
        x = q[f"{c}_joints"].copy()
        for i, a in enumerate(n):
            if a.startswith("left_"):
                j = n.index("right_" + a[5:])
                x[:, [i, j]] = x[:, [j, i]]
        q[f"{c}_joints"] = x


def setcol(c, fn):
    def f(t):
        i = t.index[0]
        t.loc[i, c] = fn(t.loc[i, c])
    return f


FAULTS = {  # name: (expected check, change)
    "values two frames late, all models": (5, lambda d: every(d, roll)),
    "BlazePose two frames late": (9, lambda d: edit(d, "blazepose", "2d", roll)),
    "left and right exchanged (NLF)": (7, lambda d: [edit(d, "nlf", "3d", swap, r) for r in range(len(os.listdir(f"{d}/pose/nlf/3d/{who}")))]),
    "frame off the grid": (3, lambda d: edit(d, "vitpose", "2d", lambda q: q.__setitem__("c1_frame", q["c1_frame"] + 1))),
    "frames of one model differ": (3, lambda d: edit(d, "hrnet", "3d", lambda q: [q.__setitem__(k, q[k][1:]) for k in list(q) if k.startswith("c1_")])),
    "frame count in the table": (3, lambda d: table(d, setcol("vitpose_2d_frames", lambda v: v - 1))),
    "lifting variable in the table": (8, lambda d: table(d, setcol("H_origin_cm", lambda v: v + 0.5))),
    "offset of one camera changed in the table": (2, lambda d: table(d, lambda t: t.__setitem__("offset_frames", t.offset_frames + np.where((t.recording == t.recording.iloc[0]) & (t.camera == "c1"), 9, 0)))),
    "joints in mm": (4, lambda d: edit(d, "sam3d_body", "3d", lambda q: [q.__setitem__(k, q[k] * 1000) for k in list(q) if k.endswith("_joints")])),
    "half of the frames empty": (6, lambda d: [edit(d, "openpose", "3d", lambda q: [q[k].__setitem__(slice(None, None, 2), np.nan) for k in q if k.endswith("_joints")], r) for r in range(len(os.listdir(f"{d}/pose/openpose/3d/{who}")))]),
    "another person tracked in one view": (6, lambda d: edit(d, "hrnet", "2d", lambda q: q.__setitem__("c1_keypoints", q["c1_keypoints"] + np.float32([300, 0, 0])))),
    "file missing": (1, lambda d: os.remove(f"{d}/pose/nlf/3d/{who}/" + sorted(os.listdir(f"{d}/pose/nlf/3d/{who}"))[0])),
    "joint name missing": (1, lambda d: edit(d, "vitpose", "3d", lambda q: q.__setitem__("joint_names", np.array(["x"] * 17)))),
    "forbidden word in a name array": (11, lambda d: edit(d, "vitpose", "2d", lambda q: q.__setitem__("keypoint_names", np.array(["zzzword" if str(x) == "nose" else str(x) for x in q["keypoint_names"]])))),
    "home path in the table": (11, lambda d: table(d, setcol("video", lambda v: "/home/x/" + str(v)))),
    "weight limit in the table": (8, lambda d: table(d, lambda t: t.__setitem__("RWL_origin_kg", t.RWL_origin_kg + np.where(t.trial == t.trial[t.RWL_origin_kg.notna()].iloc[0], 0.3, 0)))),
    "completeness in the table": (8, lambda d: table(d, lambda t: t.__setitem__("mocap_joints_present", t.mocap_joints_present - np.where(t.trial == t.trial.iloc[0], 0.01, 0)))),
    "more 3D than 2D frames in the table": (3, lambda d: table(d, setcol("hrnet_2d_frames", lambda v: v - 2))),
    "address in the table": (11, lambda d: table(d, setcol("video", lambda v: "a@ise.example.edu"))),
    "Windows path in the table": (11, lambda d: table(d, setcol("video", lambda v: "C:\\Users\\x\\" + str(v)))),
    "camera fit changed since the previous release": (10, lambda d: mocap(d, lambda q: q.__setitem__("c1_camera", q["c1_camera"] + 1e-3))),
    "uncertainty changed since the previous release": (10, lambda d: edit(d, "nlf", "3d", lambda q: q.__setitem__("c1_uncertainty", q["c1_uncertainty"] * 1.01))),
    "value changed since the previous release": (10, lambda d: edit(d, "nlf", "3d", lambda q: q["c1_joints"].__setitem__((5, 3, 1), q["c1_joints"][5, 3, 1] + 0.01))),
    "frames of an added view late": (2, lambda d: table(d, lambda t: [t.__setitem__("frames_from", np.where(t.index == t.index[0], "motion capture", "annotation")), t.__setitem__("end_frame", t.end_frame + np.where(t.index == t.index[0], 3, 0))])),
    "origin of the frames missing": (1, lambda d: table(d, lambda t: t.drop(columns="frames_from", inplace=True))),
    "unknown origin of the frames": (2, lambda d: table(d, lambda t: t.__setitem__("frames_from", "guess"))),
    "trial lost since the previous release": (10, lambda d: table(d, lambda t: t.drop(index=t.index[:3], inplace=True) if True else None)),
}

if __name__ == "__main__":
    base = tmp + "/base"
    subset(base)
    open(tmp + "/names.txt", "w").write("zzzword\n")
    env = dict(NAMES=tmp + "/names.txt", PREV=base)
    B, o = run(base, **env)
    print("base:", sorted({n for n, _ in B}) or "all passed")
    if B and not os.environ.get("ALLOW_BASE"):
        sys.exit("the copy without a fault does not pass: fix that first\n" + "\n".join(x[:300] for _, x in sorted(B)))
    missed = 0
    for name, (want, fn) in FAULTS.items():
        d = tmp + "/fault"
        shutil.rmtree(d, ignore_errors=True)
        shutil.copytree(base, d)
        fn(d)
        R, o = run(d, **env)
        new = sorted({n for n, _ in R - B})
        ok = want in new
        missed += not ok
        print("caught" if ok else "MISSED", f"{name}: expected check {want}, new reports {new}", flush=True)
    shutil.rmtree(tmp + "/fault", ignore_errors=True)
    print("all faults caught" if not missed else f"{missed} faults missed")
    sys.exit(bool(missed))
