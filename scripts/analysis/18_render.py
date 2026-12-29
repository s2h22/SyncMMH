"""Skeleton animations without participant images. Left: motion capture in 3D from a slowly turning viewpoint. Right: the pose from the
video (blue) in every camera, with the motion capture projected into the same view at the synchronized time (orange)."""

import os
import sys
import pickle
import importlib
import numpy as np
import pandas as pd
from PIL import Image, ImageDraw, ImageFont
from concurrent.futures import ProcessPoolExecutor
from synclib import *
from paths import FIGURES

r14 = importlib.import_module("14_rnle")
MOC, VID, INK, INK2 = (255, 138, 61), (76, 165, 255), (240, 244, 248), (150, 163, 177)
BACK, PANEL, GRID = (13, 19, 28), (22, 31, 43), (44, 57, 73)
S = 3  # drawn larger and scaled down for smooth edges
NM = [
    "Lsho",
    "Rsho",
    "Lelb",
    "Relb",
    "Lwri",
    "Rwri",
    "Lhip",
    "Rhip",
    "Lkne",
    "Rkne",
    "Lank",
    "Rank",
    "Lheel",
    "Rheel",
    "Ltoe",
    "Rtoe",
]
MM = [
    [4],
    [3],
    [10, 12],
    [9, 11],
    [14, 16],
    [13, 15],
    None,
    None,
    [24, 26],
    [23, 25],
    [28, 30],
    [27, 29],
    [34],
    [33],
    [32],
    [31],
]
BI = [0, 1, 2, 3, 4, 5, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21]
BN = [
    (0, 1),
    (0, 2),
    (2, 4),
    (1, 3),
    (3, 5),
    (0, 6),
    (1, 7),
    (6, 7),
    (6, 8),
    (8, 10),
    (7, 9),
    (9, 11),
    (10, 12),
    (12, 14),
    (10, 14),
    (11, 13),
    (13, 15),
    (11, 15),
]
F = lambda z: ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", z * S)


def skel(d, p, c, w=2.2, r=3.4):
    """thin bones and a circle at every joint"""
    for a, b in BN:
        if np.isfinite(p[[a, b]]).all():
            d.line([tuple(p[a]), tuple(p[b])], fill=c, width=round(w * S))
    for q in p[np.isfinite(p).all(1)]:
        for k, f in ((r, c), (r - 1.4, BACK)):
            d.ellipse([q[0] - k * S, q[1] - k * S, q[0] + k * S, q[1] + k * S], fill=f)


def video_pose(P, t, gap=10):
    """joint positions at fractional video frame t, interpolated over at most `gap` missing frames"""
    fr, uv = P
    j = np.searchsorted(fr, t)
    if j == 0 or j == len(fr) or fr[j] - fr[j - 1] > gap:
        return None
    w = (t - fr[j - 1]) / (fr[j] - fr[j - 1])
    return ((1 - w) * uv[j - 1] + w * uv[j])[BI]


def full(mo):
    """markers and the 16 joints of the drawing"""
    X, _ = load_markers(mo)
    H = r14.hips(X)
    return X, np.stack([H[0] if n == "Lhip" else H[1] if n == "Rhip" else r14.pairmid(X, m) for n, m in zip(NM, MM)], 1)


def pick(act, pars):
    """recording with the most complete markers among those with verified sync in at least 3 cameras"""
    R = pd.read_pickle(W + ("sync_group_all_split.pkl" if act == "lift" else "sync_group_all.pkl"))
    R = sync_checks(R)
    R = R[(R.act == act) & (R.err_even < 10) & (R.ho <= 1.5) & (R.ul <= 4)]
    O = pd.read_parquet(W + "match.parquet")
    O = O[(O.act == act) & O.params.isin(pars) & O.mocap.notna()]
    R = R[R.mocap.isin(O.mocap)]
    n = R.groupby(["s", "mocap"]).cam.nunique()
    n = n[n >= 3]
    b = []
    G_ = pd.read_parquet(W + "segments.parquet")
    for s, mo in n.index:
        _, J = full(mo)
        g = G_[(G_.subject == s)]
        v = []
        for q in O[O.mocap == mo].itertuples():
            p = load_pose(q.cam, s, q.params, q.file)
            w = g[(g.cam == q.cam) & (g.file == q.file)]
            if p is not None:
                v.append(len(p[0]) / max(1, (w.end - w.start).sum()))
        b.append((np.isfinite(J).all((1, 2)).mean() + min(1, np.mean(v or [0])) + 0.5 * n[(s, mo)], s, mo))  # prefer all five cameras
    b.sort(reverse=True)
    v, s, mo = b[0]
    return int(s), O[O.mocap == mo].params.iloc[0], mo, round(v, 2)


def make(a):
    out, title, act, par, s = a
    want = None
    if s is None:
        s, par, want, _ = pick(act, par)
    R = pd.read_pickle(W + ("sync_group_all_split.pkl" if act == "lift" else "sync_group_all.pkl"))
    O = pd.read_parquet(W + "match.parquet")
    G = pd.read_parquet(W + "segments.parquet")
    if act == "walk":
        D = pd.read_parquet(W + "sync_walk.parquet")
        C = pickle.load(open(W + "cams.pkl", "rb"))[1]
        D = D[(D.s == s) & (D.params == par)]
        mo = D.groupby("mocap").cam.nunique().idxmax()
        K = {q.cam: (q.off, np.array(C[(s, q.cam, q.view)][0]), q.file) for q in D[D.mocap == mo].itertuples()}
    else:
        x = O[(O.subject == s) & (O.act == act) & (O.params == par) & O.mocap.notna()]
        R = R[(R.s == s) & (R.act == act) & R.mocap.isin(x.mocap) & (R.err_even < 10)]
        n = R.groupby("mocap").cam.nunique()
        mo = want or n.idxmax()
        K = {
            q.cam: (q.off, np.array(q.th), x[(x.mocap == mo) & (x.cam == q.cam)].file.iloc[0])
            for q in R[R.mocap == mo].itertuples()
        }
    X, J = full(mo)
    cs = [c for c in ("c4", "c5", "c1", "c2", "c3") if c in K]
    ref = cs[len(cs) // 2]
    sg = G[(G.cam == ref) & (G.file == K[ref][2]) & (G.subject == s) & (G.params == par)].sort_values("start")
    P = {c: load_pose(c, s, par, K[c][2]) for c in cs}
    B = []
    for q in sg.itertuples():  # most complete repetitions: mocap joints present and video pose available in all cameras
        t = np.arange(K[ref][0] + r14.R2 * q.start, K[ref][0] + r14.R2 * min(q.end, q.start + 330), 2)
        f = np.isfinite(at(J, t)).all(2).mean()
        v = np.mean([np.mean([np.abs(P[c][0] - (x - K[c][0]) / r14.R2).min() <= 1.5 for x in t[::3]]) for c in cs])
        B.append((f + v, q.start, t))
    B.sort(key=lambda b: -b[0])
    n = np.cumsum([len(b[2]) for b in B])
    B = sorted(B[: 1 + int(np.searchsorted(n, 170))], key=lambda b: b[1])  # the best repetitions, about 6 s
    small = os.path.basename(out) != "lift.gif"  # the lift shows every camera, the other clips the one with the most complete pose
    seen = lambda c, t: np.array([video_pose(P[c], (x - K[c][0]) / r14.R2) is not None for x in t])
    if small:
        cs = [max(cs, key=lambda c: sum(seen(c, b[2]).sum() for b in B))]
    for n, (v, start, t) in enumerate(B):  # begin and end where the video pose is available
        ok = np.flatnonzero(np.mean([seen(c, t) for c in cs], 0) >= 0.8)
        B[n] = (v, start, t[ok[0] : ok[-1] + 1]) if len(ok) else (v, start, t)
    T = np.concatenate([b[2] for b in B])
    M = at(J, T)
    E = np.cumsum([0] + [len(b[2]) for b in B])  # first frame of every repetition; the view follows the person, smoothed separately in each repetition

    def follow(q):
        """smoothed center of the body in every frame, and the largest distance of a joint from it"""
        z = pd.DataFrame((np.nanmin(q, 1) + np.nanmax(q, 1)) / 2).interpolate(limit_direction="both")
        z = pd.concat([v.rolling(31, center=True, min_periods=1).mean() for v in (z[a:b] for a, b in zip(E, E[1:]))]).to_numpy()
        return z, np.nanpercentile(np.abs(q - z[:, None]).max(1), 99, 0)

    nc, nr = (2, 1) if small else (3, 2)
    TOP, GAP, pw, ph = 50, 8, 349, 320
    W0, H0 = nc * pw + (nc + 1) * GAP, TOP + nr * (ph + GAP)
    cell = lambda j: (GAP + (j % nc) * (pw + GAP), TOP + (j // nc) * (ph + GAP))
    err, ims, boxes = [], [], {}
    cs = sorted(cs)
    for c in cs:
        u = project(np.nan_to_num(M.reshape(-1, 3)), K[c][1]).reshape(-1, 16, 2)
        u[~np.isfinite(M).all(2)] = np.nan
        m, e = follow(u)
        boxes[c] = (u, m, min((pw / 2 - 24) / e[0], (ph / 2 - 28) / e[1]))
    cen = follow(M)[0]
    hi = np.nanpercentile(np.nanmax(M[..., 1], 1), 99)  # highest joint of the clip
    for i, t in enumerate(T):
        I = Image.new("RGB", (W0 * S, H0 * S), BACK)
        d = ImageDraw.Draw(I)
        yaw = np.radians(35 + 25 * np.sin(2 * np.pi * i / len(T)))
        ox, oy = cell(0)

        def P3(q):
            """perspective view from slightly above, 5 m away"""
            x, z = q[..., 0] - cen[i, 0], q[..., 2] - cen[i, 2]
            x, z = x * np.cos(yaw) + z * np.sin(yaw), -x * np.sin(yaw) + z * np.cos(yaw)
            y = q[..., 1] - hi / 2
            y, z = y * 0.96 - z * 0.27, z * 0.96 + y * 0.27
            k = (ph - 78) / hi * 5 / (5 - z)
            return np.stack([ox + pw / 2 + x * k, oy + ph / 2 + 6 - y * k], -1) * S

        d.rounded_rectangle([ox * S, oy * S, (ox + pw) * S, (oy + ph) * S], 8 * S, fill=PANEL)
        g0 = np.round(cen[i, [0, 2]] / 0.4) * 0.4  # floor lines stay in place while the person moves over them
        for g in np.arange(-0.8, 0.81, 0.4):
            for a, b in (((g, -0.8), (g, 0.8)), ((-0.8, g), (0.8, g))):
                L = P3(np.array([[a[0] + g0[0], 0, a[1] + g0[1]], [b[0] + g0[0], 0, b[1] + g0[1]]]))
                d.line([tuple(L[0]), tuple(L[1])], fill=GRID, width=S)
        d.rectangle([0, (oy + ph) * S + 1, W0 * S, (oy + ph + GAP) * S], fill=BACK)
        d.rectangle([0, 0, ox * S - 1, H0 * S], fill=BACK)
        d.rectangle([(ox + pw) * S + 1, 0, (ox + pw + GAP) * S, H0 * S], fill=BACK)
        i0 = E[np.searchsorted(E, i, side="right") - 1]  # path of the hands during the last second
        for j in (4, 5):
            w = P3(M[max(i0, i - 30) : i + 1, j])
            for n in range(1, len(w)):
                if np.isfinite(w[n - 1 : n + 1]).all():
                    f = 0.75 * n / len(w)
                    d.line([tuple(w[n - 1]), tuple(w[n])], fill=tuple(round(f * a + (1 - f) * b) for a, b in zip(MOC, PANEL)), width=2 * S)
        skel(d, P3(M[i]), MOC, 2.8, 4.2)
        d.text(((ox + 12) * S, (oy + 9) * S), "3D view", font=F(12), fill=INK2)
        for j, c in enumerate(cs):
            u, m, k = boxes[c]
            ox, oy = cell(j + 1)
            d.rounded_rectangle([ox * S, oy * S, (ox + pw) * S, (oy + ph) * S], 8 * S, fill=PANEL)
            f = lambda q: (np.array([ox + pw / 2, oy + ph / 2 + 9]) + (q - m[i]) * k) * S
            v = video_pose(P[c], (t - K[c][0]) / r14.R2)
            if v is not None:
                q = f(v)
                q[(q < [(ox + 4) * S, (oy + 4) * S]).any(1) | (q > [(ox + pw - 4) * S, (oy + ph - 4) * S]).any(1)] = np.nan
                skel(d, q, VID)
                err.append(np.nanmedian(np.linalg.norm(v - u[i], axis=1)))
            skel(d, f(u[i]), MOC)
            d.text(((ox + 12) * S, (oy + 9) * S), f"Camera {c[1]}", font=F(12), fill=INK2)
        d.text(((GAP + 4) * S, 15 * S), title, font=F(19 if small else 17), fill=INK)
        x = W0 - 425
        for c, n, w in () if small else ((MOC, "Motion capture", 175), (VID, "Pose from video (BlazePose)", 0)):
            d.line([x * S, 26 * S, (x + 28) * S, 26 * S], fill=c, width=3 * S)
            d.ellipse([(x + 9) * S, 21 * S, (x + 19) * S, 31 * S], fill=c)
            d.ellipse([(x + 11.5) * S, 23.5 * S, (x + 16.5) * S, 28.5 * S], fill=BACK)
            d.text(((x + 37) * S, 17.5 * S), n, font=F(13), fill=INK)
            x += w
        ims.append(I.resize((W0, H0) if small else (960, 960 * H0 // W0), Image.LANCZOS))
    pal = ims[len(ims) // 2].copy()  # palette from one frame plus shades of both line colors
    for y, c in enumerate((MOC, VID, INK, INK2)):
        for x in range(240):
            for b in range(24):
                pal.putpixel((x, 24 * y + b), tuple(round(p + (q - p) * (x // 20) / 11) for p, q in zip(PANEL, c)))
    pal = pal.quantize(64)
    ims = [x.quantize(palette=pal, dither=0) for x in ims]
    ims[0].save(out, save_all=True, append_images=ims[1:], duration=30, loop=0, optimize=True)
    return out, mo, cs, len(ims), "median distance px %.1f" % np.nanmedian(err)


if __name__ == "__main__":
    V = FIGURES + "animations/"
    os.makedirs(V, exist_ok=True)
    A = [
        (V + "lift.gif", "Lifting a box between shelves", "lift", ["sr2laf", "sl2raf", "mr2laf", "ml2raf"], None),
        (V + "carry.gif", "Carrying a large box", "lift", ["lr2ldf", "ll2rdf"], None),
        (V + "push.gif", "Pushing a cart", "push", "gf", 25),
        (V + "pull.gif", "Pulling a cart", "pull", "gc", 25),
        (V + "walk.gif", "Walking", "walk", "gfrv", 25),
        (V + "stand.gif", "Standing up", "stand", "na", 25),
    ]
    A = [a for a in A if not sys.argv[1:] or os.path.basename(a[0])[:-4] in sys.argv[1:]]  # e.g. 18_render.py lift walk
    with ProcessPoolExecutor(5) as P:
        for f in [P.submit(make, a) for a in A]:
            try:
                print(*f.result())
            except Exception as e:
                print("failed", repr(e)[:200])
