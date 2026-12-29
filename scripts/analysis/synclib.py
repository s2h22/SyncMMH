"""Shared tools: mocap loading, fisheye camera model, joint calibration + time offset fitting."""

import os
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation as Rot
from paths import WORK as W, RAW

TRC = RAW + "mts_trc/"
FPS = 60000 / 1001
RATE = 60 / FPS  # nominal motion capture samples per video frame
RATE_MEASURED = RATE * (1 - 84e-6)  # clock rate measured on the pilot lifts
SUBJECTS = range(2, 26)
VIEW = {"c1": "end", "c2": "diag", "c5": "diag", "c3": "side", "c4": "side"}
# A clip is a tuple (J,t,u): mocap joints (n,8,3), video frame numbers, and the same joints in the image (len(t),8,2).
# A camera th holds f,cx,cy,k1,k2, rotation vector (3) and translation (3).
# BlazePose index -> mocap marker columns (mid-point of the pair). Limb joints only: their definitions agree best.
JOINTS = {
    "Lelb": (2, (10, 12)),
    "Relb": (3, (9, 11)),
    "Lwri": (4, (14, 16)),
    "Rwri": (5, (13, 15)),
    "Lkne": (14, (24, 26)),
    "Rkne": (15, (23, 25)),
    "Lank": (16, (28, 30)),
    "Rank": (17, (27, 29)),
}
UP = [0, 1, 2, 3]
LO = [4, 5, 6, 7]
PJ = [v[0] for v in JOINTS.values()]
MJ = [list(v[1]) for v in JOINTS.values()]
_G = np.load(W + "superview.npy") if os.path.exists(W + "superview.npy") else np.array([897.0, 960, 540, 0, 0, 1, 0, 0])
GLENS = _G[:5]
SV = _G[5:8]  # SuperView horizontal stretch: scale and two odd-polynomial terms; (1,0,0) = none


def load_named(base):
    """(n,37,3) metres; NaN where missing"""
    c = W + "mocap_npy/" + base + ".npy"
    if os.path.exists(c):
        return np.load(c)
    f = TRC + base + ".trc"
    if not os.path.exists(f):
        return None
    A = []
    for l in open(f, encoding="latin1").read().split("\n")[5:]:
        q = l.rstrip("\r").split("\t")
        if len(q) < 3 or not q[0].strip().isdigit():
            continue
        q = (q[2:] + [""] * 111)[:111]
        A.append([float(x) if x.strip() else np.nan for x in q])
    X = np.array(A, np.float32).reshape(-1, 37, 3) / 1000
    os.makedirs(W + "mocap_npy", exist_ok=True)
    tmp = c + f".{os.getpid()}.npy"
    np.save(tmp, X)
    os.replace(tmp, c)
    return X


def load_markers(base):
    """hand-labelled markers when they exist, otherwise the automatically labelled ones: (markers, 'human'|'auto')"""
    X = load_named(base)
    if X is not None and np.isfinite(X).mean() > 0.3:
        return X, "human"
    f = W + "labelled/" + base + ".npz"
    return (np.load(f)["markers"], "auto") if os.path.exists(f) else (None, None)


def joints(X):
    return np.stack([X[:, m].mean(1) for m in MJ], 1)


def load_pose(cam, s, params, f):
    p = f"{W}blazepose/{cam}_s{s}_{params}_{f}.npz"
    if not os.path.exists(p):
        return None
    z = np.load(p)
    return z["frame"], z["norm"][..., :2] * [1920, 1080]


def load_pose_joined(cam, s, files):
    """frames and synchronisation joints of a recording split over several video files: (t,u) or None"""
    P = [load_pose(cam, s, p, f) for f, p in files]
    P = [p for p in P if p is not None]
    if not P:
        return None
    t = np.concatenate([p[0] for p in P])
    u = np.concatenate([p[1][:, PJ] for p in P])
    i = np.unique(t, return_index=True)[1]
    return t[i], u[i]


def sync_checks(R):
    """add the three verification measures and the tiers. ho: held-out difference, ul: arms against legs (frames)"""
    R = R.copy()
    R["ho"] = (R.off_even - R.off_odd).abs()
    R["ul"] = (R.up - R.lo).abs()
    R["tier_A"] = (R.err_even < 10) & (R.ho <= 1) & (R.ul <= 3)
    R["accepted"] = (R.err_even < 10) & (R.ho <= 3) & (R.ul <= 6)
    return R


def heldout_differences(R):
    """|offset of each held-out time block - median offset of the blocks used for alignment|, in frames"""
    out = []
    for r in R.itertuples():
        B = np.array(r.blocks).reshape(-1, 3)
        B = B[np.isfinite(B[:, 1])]
        if len(B) >= 4 and (B[:, 2] == 1).any():
            out += list(np.abs(B[B[:, 2] == 0, 1] - np.median(B[B[:, 2] == 1, 1])))
    return np.array(out)


def camera_centre(th):
    return -Rot.from_rotvec(th[5:8]).inv().apply(th[8:11])


def at(J, t):
    """linear interpolation of (n,j,3) at fractional frames; outside -> NaN"""
    n = len(J)
    a = np.floor(t).astype(int)
    w = (t - a)[:, None, None]
    ok = (a >= 0) & (a + 1 < n)
    a = np.clip(a, 0, n - 2)
    r = (1 - w) * J[a] + w * J[a + 1]
    r[~ok] = np.nan
    return r


def project(P, th):
    """th: f,cx,cy,k1,k2, rotvec(3), t(3); equidistant fisheye"""
    Q = Rot.from_rotvec(th[5:8]).apply(P) + th[8:11]
    r = np.hypot(Q[:, 0], Q[:, 1]) + 1e-9
    a = np.arctan2(r, Q[:, 2])
    d = a * (1 + th[3] * a**2 + th[4] * a**4) / r
    x = th[0] * Q[:, 0] * d
    v = (x / 960) ** 2
    return np.c_[x * SV[0] * (1 + SV[1] * v + SV[2] * v * v) + th[1], th[0] * Q[:, 1] * d + th[2]]


# lookup tables for the inverse lens: angle -> radius, unstretched x -> stretched x
_y = np.linspace(0, 1.25, 2000)
_r = GLENS[0] * _y * (1 + GLENS[3] * _y**2 + GLENS[4] * _y**4)
_x = np.linspace(0, 1100, 2000)
_v = (_x / 960) ** 2
_X = _x * SV[0] * (1 + SV[1] * _v + SV[2] * _v * _v)
_m = np.r_[True, np.diff(_X) > 0].cumprod().astype(bool)


def rays(u):
    """pixel -> pinhole direction (x/z, y/z), inverse of project()"""
    x = u[..., 0] - GLENS[1]
    y = u[..., 1] - GLENS[2]
    x = np.sign(x) * np.interp(np.abs(x), _X[_m], _x[_m])
    r = np.hypot(x, y) + 1e-9
    a = np.interp(r, _r, _y)
    return np.stack([x, y], -1) / r[..., None] * np.tan(np.minimum(a, 1.4))[..., None]


def dlt(P, q):
    ok = np.isfinite(P).all(1) & np.isfinite(q).all(1)
    P, q = P[ok], q[ok]
    if len(P) < 60:
        return 1e9, None
    c = P.mean(0)
    s = P.std()
    H = np.c_[(P - c) / s, np.ones(len(P))]
    Z = np.zeros_like(H)
    A = np.r_[np.c_[H, Z, -q[:, :1] * H], np.c_[Z, H, -q[:, 1:] * H]]
    _, v = np.linalg.eigh(A.T @ A)
    M = v[:, 0].reshape(3, 4)
    h = H @ M.T
    e = np.median(np.linalg.norm(h[:, :2] / h[:, 2:] - q, axis=1))
    T = np.eye(4)
    T[:3, :3] /= s
    T[:3, 3] = -c / s
    M = M @ T
    if np.median(h[:, 2]) < 0:
        M = -M
    U, S, Vt = np.linalg.svd(M[:, :3])
    R = U @ Vt
    if np.linalg.det(R) < 0:
        return e * 897, None
    return e * 897, np.r_[Rot.from_matrix(R).as_rotvec(), M[:, 3] / S.mean()]


def scan(clip, lo=-30, hi=115, step=3):
    J, t, u = clip
    q = rays(u)
    s = slice(None, None, 3)
    best = []
    for o in range(lo, hi, step):
        P = at(J, o + RATE * t[s])
        best.append((dlt(P.reshape(-1, 3), q[s].reshape(-1, 2))[0], o))
    return min(best)


def fit(clips, off, th=None, intr=None, js=None, free_intr=True, iters=1):
    """robust joint fit of one camera and one time offset per clip. clips: (J,t,u)"""
    js = list(range(8)) if js is None else js
    s = slice(None, None, 2)

    def data(o):
        P = [at(c[0], oi + RATE * c[1][s])[:, js].reshape(-1, 3) for c, oi in zip(clips, o)]
        return P

    U = [c[2][s][:, js].reshape(-1, 2) for c in clips]
    if th is None:
        P = np.concatenate(data(off))
        q = rays(np.concatenate(U))
        e, rt = dlt(P, q)
        if rt is None:
            raise RuntimeError("init")
        th = np.r_[GLENS, rt]
    if intr is not None:
        th = np.r_[intr, th[5:]]
    k = 5 if not free_intr else 0
    S = np.array([900, 900, 900, 0.1, 0.1, 1, 1, 1, 1, 1, 1.0])[k:]

    def res(x):
        t = th.copy()
        t[k:] = x[: 11 - k] * S
        o = x[11 - k :] * 10
        r = []
        for P, u in zip(data(o), U):
            e = project(np.nan_to_num(P), t) - u
            e[~np.isfinite(P).all(1) | ~np.isfinite(u).all(1)] = 0  # joint hidden in the motion capture or not found in the image
            r.append(e.ravel())
        return np.concatenate(r) / 8

    x0 = np.r_[th[k:] / S, np.asarray(off, float) / 10]
    R = least_squares(res, x0, loss="soft_l1", x_scale="jac", max_nfev=60)
    t = th.copy()
    t[k:] = R.x[: 11 - k] * S
    return t, R.x[11 - k :] * 10


def errs(clip, o, th):
    J, t, u = clip
    P = at(J, o + RATE * t)
    e = project(np.nan_to_num(P.reshape(-1, 3)), th).reshape(-1, 8, 2) - u
    d = np.linalg.norm(e, axis=2)
    d[~np.isfinite(P).all(2)] = np.nan
    return d


def offset_only(clip, th, o0, js, half=12):
    """offset from selected joints with the camera fixed"""
    J, t, u = clip
    g = np.arange(o0 - half, o0 + half + 0.01, 0.25)
    c = []
    for o in g:
        d = errs(clip, o, th)[:, js]
        c.append(np.nanmean(np.minimum(d, 60)))
    c = np.array(c)
    k = int(np.argmin(c))
    if 0 < k < len(g) - 1:
        a, b, d = c[k - 1 : k + 2]
        return g[k] + 0.125 * (a - d) / (a - 2 * b + d + 1e-12), c[k]
    return np.nan, c[k]
