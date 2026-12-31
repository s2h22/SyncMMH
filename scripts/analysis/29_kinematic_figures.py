"""All figures of the paper (PDF, SVG and 1000 dpi PNG). Every value is read from the result files.
Motion capture is always black; every pose model keeps its color; filled marks = one camera, open marks = several cameras.
Usage: 29_kinematic_figures.py [setup definitions timing agreement errors conditions decisions]"""

import importlib
import json
import os
import sys
import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.lines import Line2D
from matplotlib.patches import Arc
from paths import FIGURES as F
from synclib import *

k28 = importlib.import_module("28_kinematics")
r14 = k28.r14
N = json.load(open(W + "kinematics.json"))
J = json.load(open(W + "decisions.json"))
os.makedirs(F, exist_ok=True)
INK, INK2, GRID = "#191919", "#5c5c5c", "#e4e4e4"
# the three models that return image positions only share one hue, from light to dark
COLOR = {"bp": "#257de0", "op": "#b48be0", "hr": "#8a57cc", "vp": "#54289a", "nlf": "#f47230", "sam": "#00a07f"}
NAME = dict(bp="BlazePose", op="OpenPose", hr="HRNet", vp="ViTPose", nlf="NLF", sam="SAM 3D Body")
MARK = dict(bp="o", op="^", hr="v", vp="P", nlf="s", sam="D")
MULTI = r14.MULTI
LABEL = {
    "trunk": "Trunk inclination",
    "shoulder": "Shoulder elevation",
    "elbow": "Elbow flexion",
    "knee": "Knee flexion",
    "height": "Hand height",
    "reach": "Hand reach",
}
UNIT = {v: "cm" if v in k28.DIST else "°" for v in k28.VARS}
WIDE = 6.5  # inches: text width of the page, so that the font size below is the printed size
mpl.rcParams.update(
    {
        "font.family": ["Arial", "Liberation Sans", "DejaVu Sans"],
        "mathtext.fontset": "custom",
        "mathtext.rm": "Liberation Sans",
        "mathtext.it": "Liberation Sans:italic",
        "font.size": 8.5,
        "axes.titlesize": 8.5,
        "axes.edgecolor": "#8c8c8c",
        "axes.linewidth": 0.7,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "xtick.color": INK2,
        "ytick.color": INK2,
        "xtick.labelcolor": INK,
        "ytick.labelcolor": INK,
        "text.color": INK,
        "axes.labelcolor": INK,
        "xtick.major.width": 0.7,
        "ytick.major.width": 0.7,
        "xtick.major.size": 2.5,
        "ytick.major.size": 2.5,
        "axes.grid": True,
        "grid.color": GRID,
        "grid.linewidth": 0.6,
        "axes.axisbelow": True,
        "legend.frameon": False,
        "pdf.fonttype": 42,
        "svg.fonttype": "path",
    }
)
# joints in the order of 14_rnle.NAMES
BONES = [(8, 9), (10, 11), (8, 10), (9, 11), (10, 12), (12, 0), (11, 13), (13, 1), (8, 14), (14, 2), (9, 15), (15, 3)]


def save(f, name):
    for e, k in (("pdf", {}), ("svg", {}), ("png", dict(dpi=1000))):
        f.savefig(f"{F}{name}.{e}", bbox_inches="tight", pad_inches=0.03, **k)
    plt.close(f)


def tag(f, a, t, dx=-0.045, dy=0.012):
    b = a.get_position()
    f.text(b.x0 + dx, b.y1 + dy, t, fontweight="bold", fontsize=10, ha="left", va="bottom")


def minus(t):
    return t.replace("-", "\u2212")


def postures():
    """postures with a result from every method"""
    D = pd.read_parquet(W + "kinematics.parquet")
    return D[D[[f"{m}_{v}" for m in ("ref", *k28.METHODS) for v in k28.VARS]].notna().all(axis=1)].reset_index(
        drop=True
    )


def bones(a, P, **k):
    for i, j in BONES:
        a.plot(*zip(P[i], P[j]), solid_capstyle="round", **k)


def posture(a, G, near, color, lw=1.3, ms=3.6, far_joints=False):
    """one skeleton: the side of the body near the viewer (0 = even joints, 1 = odd) with joints, the far side in a light tint"""
    light = tuple(1 - 0.38 * (1 - v) for v in mpl.colors.to_rgb(color))
    for i, j in BONES:
        far = i % 2 != near or j % 2 != near
        a.plot(*G[[i, j]].T, color=light if far else color, lw=lw, solid_capstyle="round", zorder=3 if far else 4)
    if far_joints:
        J = sorted({v for b in BONES for v in b if v % 2 != near})
        a.plot(*G[J].T, "o", color="white", mec=light, mew=0.8 * lw, ms=0.85 * ms, zorder=3.5)
    J = sorted({v for b in BONES for v in b if v % 2 == near})
    a.plot(*G[J].T, "o", color="white", mec=color, mew=0.8 * lw, ms=ms, zorder=5)


def setup():
    """calibrated cameras around one lift, and the motion capture projected into the image of every camera"""
    V = importlib.import_module("18_render")
    R = pd.read_pickle(W + "sync_group_all_split.pkl")
    O = pd.read_parquet(W + "match.parquet")
    O = O[(O.act == "lift") & O.mocap.notna() & O.params.str.endswith("af")]
    n5 = R[R.mocap.isin(O.mocap) & (R.err_even < 6)].groupby(["s", "mocap"]).cam.nunique()
    best = None
    for s, mo in list(n5[n5 == 5].index)[:14]:
        X = V.full(mo)[1]
        K_ = {q.cam: (q.off, np.array(q.th)) for q in R[R.mocap == mo].itertuples()}
        x = O[O.mocap == mo].set_index("cam")
        P_ = {c: load_pose(c, s, x.params[c], x.file[c]) for c in K_}
        if any(v is None for v in P_.values()):
            continue
        for v in np.arange(P_["c3"][0][0], P_["c3"][0][-1], 9):
            t_ = K_["c3"][0] + r14.R2 * v
            M_ = at(X, np.array([t_]))[0]
            if not np.isfinite(M_).all() or not all(np.abs(P_[c][0] - (t_ - K_[c][0]) / r14.R2).min() <= 1 for c in K_):
                continue
            reach = np.hypot(*(M_[[4, 5]].mean(0) - M_[[10, 11]].mean(0))[[0, 2]])
            score = abs(M_[[4, 5], 1].mean() - 0.65) + max(0, 0.4 - reach)  # hands low and in front: easy to read
            if best is None or score < best[0]:
                best = (score, t_, M_, K_, P_)
    _, t, M, K, P = best
    f = plt.figure(figsize=(WIDE, 3.0))
    a = f.add_axes([0, 0, 0.47, 0.98])
    a.axis("off")
    a.set_aspect("equal")
    el, az = np.radians(33), np.radians(-24)

    def pr(q):
        q = np.asarray(q, float)
        z = -q[..., 0] * np.sin(az) + q[..., 2] * np.cos(az)
        return np.stack([q[..., 0] * np.cos(az) + q[..., 2] * np.sin(az), q[..., 1] * np.cos(el) + z * np.sin(el)], -1)

    C = {c: camera_centre(th) for c, (o, th) in K.items()}
    Z = np.array(list(C.values()))
    x0, x1, z0, z1 = [
        f_(g_)
        for g_ in (Z[:, 0], Z[:, 2])
        for f_ in (lambda v: np.floor(v.min() - 0.6), lambda v: np.ceil(v.max() + 0.6))
    ]
    a.fill(*pr([(x0, 0, z0), (x1, 0, z0), (x1, 0, z1), (x0, 0, z1)]).T, color="#f6f6f6", lw=0, zorder=0)
    for g in np.arange(x0, x1 + 0.1):
        a.plot(*pr([(g, 0, z0), (g, 0, z1)]).T, color="#dcdcdc", lw=0.6, zorder=0)
    for g in np.arange(z0, z1 + 0.1):
        a.plot(*pr([(x0, 0, g), (x1, 0, g)]).T, color="#dcdcdc", lw=0.6, zorder=0)
    foot = M[[14 % len(M), 15 % len(M)]].mean(0) if len(M) < 12 else M[[10, 11]].mean(0)
    for c, (o, th) in K.items():
        q = C[c]
        ray = pr([q, [foot[0], 0.9, foot[2]]])
        a.plot(*ray.T, color="#9cc3f0", lw=0.8, ls=(0, (4, 3)), zorder=1)
        a.plot(*pr([q, [q[0], 0, q[2]]]).T, color="#8c8c8c", lw=1.1, zorder=2)
        Rm = Rot.from_rotvec(th[5:8]).inv()
        d, e, u = (Rm.apply(v) for v in ([0, 0, 1], [1, 0, 0], [0, 1, 0]))
        tip = [q + d * 0.45 + e * i * 0.26 + u * j * 0.17 for i, j in ((1, 1), (1, -1), (-1, -1), (-1, 1))]
        for p, p2 in zip(tip, tip[1:] + tip[:1]):
            a.fill(*pr([q, p, p2]).T, color=COLOR["bp"], alpha=0.16, lw=0, zorder=3)
            a.plot(*pr([p, p2]).T, color=COLOR["bp"], lw=0.8, zorder=3)
            a.plot(*pr([q, p]).T, color=COLOR["bp"], lw=0.8, zorder=3)
        a.annotate(
            f"Camera {c[1]}",
            pr(q),
            xytext=(0, 9),
            textcoords="offset points",
            ha="center",
            zorder=9,
            bbox=dict(fc="white", ec="none", pad=0.8, alpha=0.9),
        )
    for A, B in V.BN:
        a.plot(*pr(M[[A, B]]).T, color=INK, lw=1.9, solid_capstyle="round", zorder=6)
    p = pr([(x0, 0, z0), (x0 + 1, 0, z0)])
    a.plot(*(p - [0, 0.18]).T, color=INK, lw=1.4)
    a.text(*(p.mean(0) - [0, 0.26]), "1 m", ha="center", va="top")
    f.text(0.0, 0.97, "a", fontweight="bold", fontsize=10)
    f.text(0.49, 0.97, "b", fontweight="bold", fontsize=10)
    for j, c in enumerate(sorted(K)):
        x = f.add_axes([0.5 + 0.17 * (j % 3), 0.5 - 0.5 * (j // 3), 0.155, 0.43])
        u = project(M, K[c][1])
        w = P[c][1][np.argmin(np.abs(P[c][0] - (t - K[c][0]) / r14.R2))][V.BI]
        for A, B in V.BN:
            x.plot(*w[[A, B]].T, color=COLOR["bp"], alpha=0.95, lw=3.6, solid_capstyle="round", zorder=1)
        for A, B in V.BN:
            x.plot(*u[[A, B]].T, color=INK, lw=1.2, solid_capstyle="round", zorder=2)
        x.set_aspect("equal")
        x.invert_yaxis()
        x.axis("off")
        x.set_title(f"Camera {c[1]}", loc="center", pad=3)
    h = [
        Line2D([], [], color=INK, lw=1.4, label="Motion capture"),
        Line2D([], [], color=COLOR["bp"], lw=3.6, label="BlazePose"),
    ]
    f.legend(handles=h, loc="center", bbox_to_anchor=(0.915, 0.22), handlelength=1.5)
    save(f, "fig1_setup")


def schematic(a):
    """the six variables on a schematic posture"""
    a.set_aspect("equal")
    a.axis("off")
    hip, kne, ank = np.array([-0.17, 0.83]), np.array([0.07, 0.47]), np.array([-0.03, 0.08])
    sho = hip + 0.5 * np.array([np.sin(np.radians(42)), np.cos(np.radians(42))])
    elb, wri = sho + [0.16, -0.25], sho + [0.41, -0.33]
    a.plot([-0.45, 0.78], [0, 0], color="#8c8c8c", lw=1)
    for p, q in ((ank, kne), (kne, hip), (hip, sho), (sho, elb), (elb, wri)):
        a.plot(*zip(p, q), color=INK, lw=1.8, solid_capstyle="round")
    for p in (ank, kne, hip, sho, elb, wri):
        a.plot(*p, "o", ms=5, color="white", mec=INK, mew=1.2, zorder=5)
    dash = dict(color="#8c8c8c", lw=0.9, ls=(0, (4, 2)))
    a.plot([hip[0]] * 2, [hip[1], hip[1] + 0.42], **dash)
    ext = lambda p, q, l: (q + (q - p) / np.linalg.norm(q - p) * l)
    a.plot(*zip(elb, ext(sho, elb, 0.2)), **dash)
    a.plot(*zip(kne, ext(hip, kne, 0.2)), **dash)
    deg = lambda v: np.degrees(np.arctan2(v[1], v[0]))

    def arc(c, v, w, r, name, col, k=1.32):
        s, e = sorted((deg(v), deg(w)))
        if e - s > 180:
            s, e = e, s + 360
        a.add_patch(Arc(c, 2 * r, 2 * r, theta1=s, theta2=e, color=col, lw=1.6))
        m = np.radians((s + e) / 2)
        a.text(
            c[0] + k * r * np.cos(m), c[1] + k * r * np.sin(m), name, color=INK, ha="center", va="center", fontsize=10
        )

    arc(hip, [0, 1], sho - hip, 0.26, r"$\theta_T$", COLOR["bp"])
    arc(sho, elb - sho, hip - sho, 0.13, r"$\theta_S$", COLOR["nlf"], 1.6)
    arc(elb, elb - sho, wri - elb, 0.12, r"$\theta_E$", COLOR["sam"], 1.6)
    arc(kne, kne - hip, ank - kne, 0.13, r"$\theta_K$", "#8a5cc2", 1.6)
    ar = dict(arrowstyle="<->", color=INK2, lw=0.9, shrinkA=0, shrinkB=0)
    a.annotate("", (wri[0] + 0.09, 0), (wri[0] + 0.09, wri[1]), arrowprops=ar)
    a.text(wri[0] + 0.12, wri[1] / 2, r"$V$", fontsize=10, va="center")
    a.annotate("", (ank[0], -0.08), (wri[0], -0.08), arrowprops=ar)
    a.text((ank[0] + wri[0]) / 2, -0.11, r"$H$", fontsize=10, ha="center", va="top")
    a.plot([ank[0]] * 2, [-0.1, ank[1]], color="#bdbdbd", lw=0.7)
    a.plot([wri[0]] * 2, [-0.1, wri[1]], color="#bdbdbd", lw=0.7)
    for p, t, d, ha in (
        (sho, "Shoulder", (0.05, 0.05), "left"),
        (hip, "Hip", (-0.05, 0), "right"),
        (kne, "Knee", (-0.07, -0.03), "right"),
        (ank, "Ankle", (-0.06, 0.0), "right"),
        (wri, "Wrist", (0.0, 0.05), "center"),
        (elb, "Elbow", (-0.05, -0.05), "right"),
    ):
        a.text(p[0] + d[0], p[1] + d[1], t, ha=ha, va="center", color=INK2, fontsize=8)
    a.set_xlim(-0.5, 0.82)
    a.set_ylim(-0.2, 1.36)


def definitions():
    """(a) the six variables on a schematic posture; (b) typical low, middle and high postures"""
    f = plt.figure(figsize=(WIDE, 3.9))
    a = f.add_axes([0.0, 0.1, 0.4, 0.8])
    schematic(a)
    f.text(0.0, 0.97, "a", fontweight="bold", fontsize=10)
    # (b) in every height range, the posture whose hand-height errors are closest to the median errors of the range
    D = postures()
    D = D[D.facing.between(65, 115)]
    H = pd.cut(D.ref_height, [-np.inf, 75, 125, np.inf], labels=["Low", "Middle", "High"], right=False)
    rec = {j[1]: j for j in r14.recordings(SUBJECTS)}
    f.text(0.43, 0.97, "b", fontweight="bold", fontsize=10)
    x = f.add_axes([0.43, 0.0, 0.57, 0.95])
    x.axis("off")
    base, step = {"High": 3.12, "Middle": 1.42, "Low": 0.0}, 1.75  # floor of each row, distance between methods (m)
    for n, h in enumerate(("Low", "Middle", "High")):
        q = D[H == h]
        e = pd.DataFrame(
            {m: (q[f"{m}_{v}"] - q[f"ref_{v}"]) / 10 for m, v in ((x + "", "height") for x in ("bp", "sam"))}
        )
        e["trunk"] = (q.bp_trunk - q.ref_trunk) / 10
        r = q.loc[(e - e.median()).pow(2).sum(axis=1).idxmin()]
        L = [x for x in r14.lift_views(rec[r.mocap])[0] if x["cam"] == r.cam and x["start"] == r.start][0]
        inv = Rot.from_rotvec(L["th"][5:8]).inv()
        Q = {"ref": L["ref_" + r.event], "bp": inv.apply(L["bp_" + r.event]), "sam": inv.apply(L["sam_" + r.event])}
        side = np.cross(Q["ref"][8] - Q["ref"][9], [0, 1, 0])
        side = side / np.linalg.norm(side)
        near = int((Q["ref"][9] - Q["ref"][8]) @ np.cross(side, [0, 1, 0]) > 0)  # the viewer looks along -(side x up)
        for k, (m, c) in enumerate((("ref", INK), ("bp", COLOR["bp"]), ("sam", COLOR["sam"]))):
            G = Q[m] - [0, min(Q[m][2:4, 1]) - 0.08, 0]
            G = np.c_[(G - Q[m][2:4].mean(0)) @ side + k * step, G[:, 1] + base[h]]
            y = G[:2, 1].mean()
            posture(x, G, near, c)
            if m == "ref":
                x.plot([-0.45, 2 * step + 0.75], [y, y], color=INK, lw=0.7, ls=(0, (4, 3)), zorder=1)
            x.plot([k * step - 0.45, k * step + 0.7], [base[h]] * 2, color="#a8a8a8", lw=0.8, zorder=2)
        x.text(
            -0.62,
            base[h] + {"High": 1.0, "Middle": 0.75, "Low": 0.65}[h],
            f"{h} lift",
            rotation=90,
            ha="center",
            va="center",
            fontsize=8.5,
        )
        print(
            "example",
            h,
            r.s,
            r.mocap,
            r.cam,
            r.event,
            r.start,
            {m: round(r[f"{m}_height"] - r.ref_height, 1) for m in ("bp", "sam")},
        )
    for k, t in enumerate(("Motion capture", "BlazePose", "SAM 3D Body")):
        x.text(k * step + 0.12, 5.2, t, ha="center", va="bottom", fontsize=8.5, fontweight="bold")
    x.set_xlim(-0.75, 2 * step + 0.8)
    x.set_ylim(-0.06, 5.4)
    x.set_aspect("equal")
    save(f, "fig2_definitions")


def timing():
    R = sync_checks(pd.read_pickle(W + "sync_group_all_split.pkl"))
    k = np.sort(heldout_differences(R[(R.act == "lift") & R.accepted]))
    f, a = plt.subplots(1, 2, figsize=(WIDE, 2.45), gridspec_kw=dict(wspace=0.34))
    a[0].plot(k, np.arange(1, len(k) + 1) / len(k) * 100, color=INK, lw=1.8)
    for v, n, y in ((np.median(k), "Median", 50), (np.percentile(k, 95), "95th percentile", 95)):
        a[0].plot([v], [y], "o", ms=6, color=INK, mec="white", mew=1.2)
        a[0].annotate(f"{n}, {v:.{2 if y == 50 else 1}f}", (v, y), xytext=(8, -11), textcoords="offset points")
    a[0].set(xlim=(0, 6), ylim=(0, 101), ylabel="Segments (%)", xlabel="Timing difference (frames)")
    x = [0, *k28.SHIFTS]
    for v, c, m in (("elbow", INK, "o"), ("shoulder", INK2, "^"), ("trunk", "#9a9a9a", "s")):
        y = [0] + [N["shift"][str(i)][v][1] for i in k28.SHIFTS]
        a[1].plot(x, y, color=c, lw=1.6, marker=m, ms=5, mec="white", mew=0.9)
        a[1].annotate(LABEL[v], (x[-1], y[-1]), xytext=(5, 0), textcoords="offset points", va="center")
    a[1].axvspan(0, np.percentile(k, 95), color="#cfcfcf", alpha=0.55, lw=0)
    a[1].text(np.percentile(k, 95) + 0.5, 47, "95% of segments", color=INK2, va="top")
    a[1].set(xlim=(0, 31), ylim=(0, 48), xlabel="Simulated delay (frames)", ylabel="95th percentile of error (°)")
    tag(f, a[0], "a", -0.075)
    tag(f, a[1], "b", -0.075)
    save(f, "fig4_timing")


def agreement():
    D = postures()
    cols = tuple(NAME.items())
    ramp = lambda c: LinearSegmentedColormap.from_list(
        "r", [mpl.colors.to_rgb(c) + (0.18,), c, tuple(0.42 * x for x in mpl.colors.to_rgb(c))]
    )
    f, a = plt.subplots(
        3, 6, figsize=(WIDE, 3.95), sharex="row", sharey="row", gridspec_kw=dict(hspace=0.62, wspace=0.1)
    )
    for i, (v, lim, tk) in enumerate(
        (
            ("trunk", (0, 90), (0, 40, 80)),
            ("shoulder", (0, 150), (0, 60, 120)),
            ("height", (20, 220), (50, 120, 190)),
        )
    ):
        for j, (m, name) in enumerate(cols):
            x = a[i, j]
            x.hexbin(
                D["ref_" + v],
                D[f"{m}_{v}"],
                gridsize=30,
                extent=(*lim, *lim),
                mincnt=1,
                bins="log",
                cmap=ramp(COLOR[m]),
                lw=0,
            )
            x.plot(lim, lim, "-", color=INK, lw=0.8)
            x.set(xlim=lim, ylim=lim, xticks=tk, yticks=tk)
            x.set_aspect("equal")
            if i == 0:
                x.set_title(name, pad=5)
            x.text(0.04, 0.97, f"$r$ = {N[m][v]['r']:.2f}", transform=x.transAxes, va="top", fontsize=7.6)
        a[i, 0].set_ylabel(f"{LABEL[v]},\nvideo ({UNIT[v]})", fontsize=8)
        b = a[i, 0].get_position()
        f.text(0.51, b.y0 - 0.083, f"{LABEL[v]}, motion capture ({UNIT[v]})", ha="center", va="center")
    save(f, "fig5_agreement")


def errors():
    """one panel per variable, one row per model: filled = one camera, open = several cameras"""
    f, a = plt.subplots(2, 3, figsize=(WIDE, 4.3), sharey=True, gridspec_kw=dict(wspace=0.1, hspace=0.5))
    for x, v in zip(a.flat, k28.VARS):
        for i, m in enumerate(COLOR):
            if i % 2 == 0:
                x.axhspan(i - 0.5, i + 0.5, color="#f6f6f6", lw=0, zorder=0)
            for k, dy, face in ((m, -0.17, COLOR[m]), (MULTI[m], 0.17, "white")):
                q = N[k][v]
                x.plot(q["ci"], [i + dy] * 2, color=COLOR[m], lw=1.3, zorder=3)
                x.plot([q["mae"]], [i + dy], "o", ms=5, color=face, mec=COLOR[m], mew=1.2, zorder=4)
        x.set_yticks(range(len(COLOR)), list(NAME.values()))
        x.tick_params(axis="y", length=0)
        x.set_ylim(len(COLOR) - 0.5, -0.5)
        x.set_xlim(0, None)
        x.margins(x=0.08)
        x.grid(axis="y", visible=False)
        x.set_title(f"{LABEL[v]} ({UNIT[v]})", pad=5)
    for x in a[1]:
        x.set_xlabel("Median absolute error")
    h = [
        Line2D([], [], marker="o", ls="", ms=5.5, color=INK2, label="One camera"),
        Line2D([], [], marker="o", ls="", ms=5.5, mfc="white", mec=INK2, mew=1.2, label="Several cameras"),
    ]
    f.legend(handles=h, ncol=2, loc="upper center", bbox_to_anchor=(0.5, 1.0), handletextpad=0.1, columnspacing=1.3)
    save(f, "fig6_errors")


def conditions():
    """error by hand height (top) and by the side of the body that the camera sees (bottom), one camera"""
    D = postures()
    people = D.s.unique()
    rows = {p: np.where(D.s == p)[0] for p in people}
    rng = np.random.default_rng(0)
    draws = [np.concatenate([rows[p] for p in rng.choice(people, len(people))]) for _ in range(300)]
    row = (
        (
            pd.cut(D.ref_height, [-np.inf, 75, 125, np.inf], labels=False, right=False).to_numpy(),
            ["<75", "75\u2013125", ">125"],
            "Hand height (cm)",
        ),
        (
            pd.cut(D.facing, [-1, 60, 120, 181], labels=False).to_numpy(),
            ["Front", "Side", "Back"],
            "Side of the body seen by the camera",
        ),
    )
    f, a = plt.subplots(2, 4, figsize=(WIDE, 4.3), sharey="col", gridspec_kw=dict(wspace=0.32, hspace=0.42))
    for i, (g, ticks, title) in enumerate(row):
        for x, v in zip(a[i], ("trunk", "shoulder", "knee", "height")):
            for j, m in enumerate(COLOR):
                e = (D[f"{m}_{v}"] - D[f"ref_{v}"]).abs().to_numpy()
                px = np.arange(3) + (j - 2.5) * 0.1
                y = [np.median(e[g == c]) for c in range(3)]
                ci = np.array([[np.median(e[d][g[d] == c]) for c in range(3)] for d in draws])
                x.vlines(px, *np.percentile(ci, [2.5, 97.5], axis=0), color=COLOR[m], lw=0.9, alpha=0.6)
                x.plot(px, y, color=COLOR[m], lw=1.2, marker=MARK[m], ms=4.4, mec="white", mew=0.6, label=NAME[m])
            x.set_xticks(range(3), ticks, fontsize=7.8)
            x.set_xlim(-0.4, 2.4)
            x.set_ylim(0, None)
            x.grid(axis="x", visible=False)
            if i == 0:
                x.set_title(f"{LABEL[v]} ({UNIT[v]})", pad=6, fontsize=8.2)
        a[i, 0].set_ylabel("Median absolute error")
        f.text(0.51, a[i, 0].get_position().y0 - 0.085, title, ha="center", va="center")
        tag(f, a[i, 0], "ab"[i], -0.075)
    for k, x in enumerate(a[0]):  # shared with the row below: room for the marks of both
        x.set_ylim(0, 1.04 * max(x.dataLim.y1, a[1, k].dataLim.y1))
    f.legend(
        *a[0, 0].get_legend_handles_labels(),
        ncol=6,
        columnspacing=1.2,
        handletextpad=0.4,
        loc="upper center",
        bbox_to_anchor=(0.5, 1.04),
    )
    save(f, "fig7_conditions")


def decisions():
    f, a = plt.subplots(1, 2, figsize=(WIDE, 4.6), gridspec_kw=dict(width_ratios=(1.35, 1), wspace=0.3))
    x = a[0]
    y = 0
    ticks = []
    ZF = 100 * J["common_fixed"]["flip"]
    for m in COLOR:
        for k, n in ((m, "One camera"), (m + "S", "One camera + stature"), (MULTI[m], "Several cameras")):
            q = J["common_" + k]
            A, B = 100 * q["missed"], 100 * q["false_alarm"]
            x.barh(y, A, 0.72, color=COLOR[m], lw=0)
            x.barh(y, B, 0.72, left=A, color="white", edgecolor=COLOR[m], hatch="//////", lw=0.8)
            x.plot([100 * c for c in q["ci"]], [y, y], color=INK, lw=1)
            x0 = max(100 * q["ci"][1], A + B) + 0.6
            if ZF - 3 < x0 < ZF + 0.9:  # keep the number clear of the dashed line
                x0 = ZF + 0.9
            x.text(x0, y, f"{100 * q['flip']:.1f}", va="center", bbox=dict(fc="white", ec="none", pad=0.8))
            ticks.append((y, n))
            y += 1
        x.text(29.8, y - 2, NAME[m], ha="right", va="center", color=INK, fontweight="bold")
        y += 0.6
    z = 100 * J["common_fixed"]["flip"]
    x.axvline(z, color=INK, lw=1, ls=(0, (4, 3)), zorder=0.5)
    x.text(z + 0.4, 17.9 + 5 * 0.6 + 0.1, "No video", ha="left", va="center", fontsize=8)
    x.set_yticks(*zip(*ticks))
    x.tick_params(axis="y", length=0)
    x.invert_yaxis()
    x.set_xlim(0, 30)
    x.grid(axis="y", visible=False)
    x.set_xlabel("Changed decisions (%)")
    h = [
        mpl.patches.Patch(fc=INK2, label="Missed risk"),
        mpl.patches.Patch(fc="white", ec=INK2, hatch="//////", label="False alarm"),
    ]
    x.legend(handles=h, loc="lower center", bbox_to_anchor=(0.45, 1.0), ncol=2, handlelength=1.4)
    x = a[1]
    for m, ls in (*((k, "-") for k in COLOR), ("samM", (0, (4, 2)))):
        q = J["common_" + m]
        e = np.array(q["li_edges"])
        x.plot(
            (e[:-1] + e[1:]) / 2,
            100 * np.array(q["li_flip"]),
            ls=ls,
            color=COLOR[m.rstrip("M")],
            lw=1.5,
            label=NAME.get(m, "SAM 3D Body,\nseveral cameras"),
        )
    x.axvline(1, color=INK2, lw=0.9)
    x.set(xlim=(0.35, 2.5), ylim=(0, 72), xlabel="Lifting index from motion capture", ylabel="Changed decisions (%)")
    x.legend(loc="upper right", fontsize=7.8, handlelength=1.6, borderaxespad=0.1)
    tag(f, a[0], "a", -0.19)
    tag(f, a[1], "b", -0.085)
    save(f, "fig8_decisions")


if __name__ == "__main__":
    todo = sys.argv[1:] or ["setup", "definitions", "timing", "agreement", "errors", "conditions", "decisions"]
    for t in todo:
        globals()[t]()
