"""Paper figures (vector PDF + 600 dpi PNG). Every value is read from the result files."""

import json
import os
import importlib
import numpy as np
import pandas as pd
import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
from synclib import *
from paths import FIGURES as F

os.makedirs(F, exist_ok=True)
J = json.load(open(W + "decisions.json"))
INK, INK2, GR = "#191919", "#666666", "#e2e2e2"
BLUE, ORG, AQ = "#257de0", "#f47230", "#00b894"
mpl.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 8,
        "axes.edgecolor": "#bbbbbb",
        "axes.linewidth": 0.6,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "xtick.color": INK2,
        "ytick.color": INK2,
        "axes.labelcolor": INK,
        "text.color": INK,
        "xtick.major.width": 0.6,
        "ytick.major.width": 0.6,
        "xtick.major.size": 2.5,
        "ytick.major.size": 0,
        "axes.grid": True,
        "axes.grid.axis": "y",
        "grid.color": GR,
        "grid.linewidth": 0.6,
        "axes.axisbelow": True,
        "legend.frameon": False,
        "pdf.fonttype": 42,
    }
)
NAME = {"bp": "BlazePose", "nlf": "NLF", "sam": "SAM 3D Body", "mv": "Multi-camera"}
COL = {"bp": BLUE, "nlf": ORG, "sam": AQ, "mv": INK2}
have = [m for m in ("bp", "nlf", "sam") if "common_" + m in J]


def save(f, n):
    f.savefig(F + n + ".pdf", bbox_inches="tight")
    f.savefig(F + n + ".png", dpi=600, bbox_inches="tight")
    plt.close(f)


def tag(a, t):
    a.text(-0.02, 1.06, t, transform=a.transAxes, fontweight="bold", fontsize=9, ha="right")


# Fig 2 synchronisation: held-out error and the price of time error
R = pd.read_pickle(W + "sync_group_all_split.pkl")
R = sync_checks(R)
R = R[(R.act == "lift") & R.accepted]
k = np.sort(heldout_differences(R))
med, p95 = np.median(k), np.percentile(k, 95)
f, a = plt.subplots(1, 2, figsize=(6.9, 2.6), gridspec_kw=dict(wspace=0.32))
a[0].plot(k, np.arange(1, len(k) + 1) / len(k) * 100, color=BLUE, lw=1.8)
a[0].set_xlim(0, 6)
a[0].set_ylim(0, 101)
a[0].set_xlabel("Timing difference on held-out segments (frames)")
a[0].set_ylabel("Segments (%)")
for v, n, y in ((med, f"median {med:.2f}", 50), (p95, f"95th percentile {p95:.1f}", 95)):
    a[0].plot([v], [y], "o", ms=6, color=BLUE, mec="white", mew=1.2)
    a[0].annotate(n, (v, y), xytext=(8, -10), textcoords="offset points", color=INK)
s = [0, 1, 3, 6, 15, 30]
y = [0] + [100 * J[f"shift{i}"] for i in s[1:]]
a[1].axvspan(0, p95, color=BLUE, alpha=0.10, lw=0)
a[1].plot(s, y, "-o", color=BLUE, lw=1.8, ms=5, mec="white", mew=1)
a[1].set_xlim(0, 31)
a[1].set_ylim(0, None)
a[1].set_xlabel("Timing error (frames at 60 Hz)")
a[1].set_ylabel("Lifting-risk decisions changed (%)")
a[1].annotate(
    "95% of segments\nin this dataset",
    (p95, y[-1] * 0.93),
    xytext=(5, 0),
    textcoords="offset points",
    color=INK2,
    va="top",
)
a[1].annotate(f"{y[-1]:.1f}%", (30, y[-1]), xytext=(-9, 1), textcoords="offset points", ha="right")
tag(a[0], "a")
tag(a[1], "b")
save(f, "fig2_sync")
# Fig 3 hand height, estimated against measured
D = pd.read_parquet(W + "rnle.parquet")
f, a = plt.subplots(1, len(have), figsize=(2.3 * len(have), 2.5), sharex=True, sharey=True, squeeze=False)
a = a[0]
for x, m in zip(a, have):
    q = D[["ref_Vo", m + "_Vo"]].dropna()
    x.hexbin(
        q.ref_Vo,
        q[m + "_Vo"],
        gridsize=42,
        extent=(20, 210, 20, 210),
        mincnt=1,
        cmap=mpl.colors.LinearSegmentedColormap.from_list("b", ["#dbe9fb", "#257de0", "#0d3b73"]),
        bins="log",
        lw=0,
    )
    x.plot([20, 210], [20, 210], "--", color=INK2, lw=1.1, dashes=(5, 3))
    e = q[m + "_Vo"] - q.ref_Vo
    x.set_title(NAME[m], loc="left", fontsize=8.5)
    x.text(
        0.05,
        0.95,
        f"bias \u2212{abs(np.median(e)):.1f} cm\nn = {len(q):,}",
        transform=x.transAxes,
        ha="left",
        va="top",
        color=INK,
    )
    assert np.median(e) < 0
    x.set_xlim(20, 210)
    x.set_ylim(20, 210)
    x.set_aspect("equal")
    x.grid(False)
    x.set_xlabel("Measured hand height (cm)")
a[0].set_ylabel("Estimated hand height (cm)")
save(f, "fig3_height")
# Fig 4 flips: missed risk and false alarm, without and with stature entered
rows = [(m + x, NAME[m] + (" + stature" if x else "")) for m in have for x in ("", "S") if "common_" + m + x in J] + (
    [("mv", "Multi-camera")] if "common_mv" in J else []
)
f, x = plt.subplots(figsize=(5.4, 0.34 * len(rows) + 0.75))
x.grid(axis="y", visible=False)
x.grid(axis="x", visible=True)
for i, (m, n) in enumerate(rows):
    v = J["common_" + m]
    A, B = 100 * v["missed"], 100 * v["false_alarm"]
    x.barh(i, A, 0.56, color=ORG, lw=0, label="Risk missed" if i == 0 else None)
    x.barh(i, B, 0.56, left=A + 0.12, color=BLUE, lw=0, label="False alarm" if i == 0 else None)
    x.plot([100 * c for c in v["ci"]], [i, i], color=INK, lw=1)
    x.text(max(100 * v["ci"][1], A + B) + 0.5, i, f'{100*v["flip"]:.1f}%', va="center")
x.set_yticks(range(len(rows)), [n for _, n in rows])
x.tick_params(axis="y", labelcolor=INK)
x.invert_yaxis()
x.set_xlabel("Lifting-risk decisions changed by pose error (%)")
x.legend(loc="lower right", handlelength=0.9, handleheight=0.9)
x.spines["left"].set_visible(False)
save(f, "fig4_flips")
# Fig 5 where decisions are safe: flip probability against the true lifting index
f, x = plt.subplots(figsize=(4.6, 2.8))
for m in have:
    e = np.array(J["common_" + m]["li_edges"])
    c = (e[:-1] + e[1:]) / 2
    y = 100 * np.array(J["common_" + m]["li_flip"])
    x.plot(c, y, "-", color=COL[m], lw=1.8, label=NAME[m])
x.axvline(1, color=INK2, lw=1.1, ls=(0, (5, 3)))
T_ = x.get_ylim()[1] * 1.08
x.text(1.03, T_ * 0.99, "limit, LI = 1", color=INK2, va="top")
x.set_xlim(0.35, 2.75)
x.set_ylim(0, T_)
x.set_xlabel("True lifting index (LI)")
x.set_ylabel("Decisions changed (%)")
x.legend(loc="upper right", bbox_to_anchor=(1, 0.9))
save(f, "fig5_margin")
# Fig 1 the measured scene: calibrated cameras around one lift, and the mocap projected into each camera
V = importlib.import_module("18_render")
O = pd.read_parquet(W + "match.parquet")
O = O[(O.act == "lift") & O.mocap.notna() & O.params.str.endswith("af")]
r2 = V.r14.R2
best = None
n5 = R[R.mocap.isin(O.mocap) & (R.err_even < 6)].groupby(["s", "mocap"]).cam.nunique()
n5 = n5[n5 == 5]
for S, mo in list(n5.index)[:14]:
    _, X = V.full(mo)
    K_ = {q.cam: (q.off, np.array(q.th)) for q in R[R.mocap == mo].itertuples()}
    x = O[O.mocap == mo].set_index("cam")
    P_ = {c: load_pose(c, S, x.params[c], x.file[c]) for c in K_}
    if any(v is None for v in P_.values()):
        continue
    for v in np.arange(P_["c3"][0][0], P_["c3"][0][-1], 9):
        t_ = K_["c3"][0] + r2 * v
        M_ = at(X, np.array([t_]))[0]
        if not np.isfinite(M_).all() or not all(np.abs(P_[c][0] - (t_ - K_[c][0]) / r2).min() <= 1 for c in K_):
            continue
        reach = np.hypot(*(M_[[4, 5]].mean(0) - M_[[10, 11]].mean(0))[[0, 2]])
        sc = abs(M_[[4, 5], 1].mean() - 0.65) + max(0, 0.4 - reach)
        if best is None or sc < best[0]:
            best = (sc, t_, M_)
            K, P = K_, P_
            print("fig 1 candidate", S, mo, round(sc, 2))
if best:
    _, t, M = best
    f = plt.figure(figsize=(6.9, 2.9))
    a = f.add_axes([0, -0.04, 0.43, 1.06])
    el, az = np.radians(38), np.radians(-24)
    a.axis("off")
    a.set_aspect("equal")

    def pr(q):
        q = np.asarray(q, float)
        x = q[..., 0] * np.cos(az) + q[..., 2] * np.sin(az)
        z = -q[..., 0] * np.sin(az) + q[..., 2] * np.cos(az)
        return np.stack([x, q[..., 1] * np.cos(el) + z * np.sin(el)], -1)

    for g in np.arange(-4, 4.1, 1):
        for l in (((g, 0, -4), (g, 0, 4)), ((-4, 0, g), (4, 0, g))):
            L = pr(l)
            a.plot(L[:, 0], L[:, 1], color=GR, lw=0.6, zorder=0)
    for A, B in V.BN:
        L = pr(M[[A, B]])
        a.plot(L[:, 0], L[:, 1], color=ORG, lw=2, solid_capstyle="round", zorder=5)
    for c, (o, th) in K.items():
        Rm = Rot.from_rotvec(th[5:8]).inv()
        q = camera_centre(th)
        d = Rm.apply([0, 0, 1])
        e = Rm.apply([1, 0, 0]) * 0.38
        tip = [q + d * 0.75 + e, q + d * 0.75 - e]
        b = pr(q)
        T = pr([q, tip[0], tip[1]])
        a.fill(T[:, 0], T[:, 1], color=BLUE, alpha=0.18, lw=0)
        g = pr([q, [q[0], 0, q[2]]])
        a.plot(g[:, 0], g[:, 1], color="#bbbbbb", lw=0.8)
        a.plot(*b, "o", ms=6, color=BLUE, mec="white", mew=1)
        a.annotate(
            f"Camera {c[1]}",
            b,
            xytext=(0, 7),
            textcoords="offset points",
            ha="center",
            fontsize=7.5,
            bbox=dict(fc="white", ec="none", pad=0.6, alpha=0.85),
        )
    f.text(0.0, 0.955, "a", fontweight="bold", fontsize=9)
    for j, c in enumerate(sorted(K)):
        x = f.add_axes([0.45 + 0.185 * (j % 3), 0.5 - 0.48 * (j // 3), 0.17, 0.42])
        u = project(M, K[c][1])
        i = np.argmin(np.abs(P[c][0] - (t - K[c][0]) / r2))
        w = P[c][1][i][V.BI]
        for A, B in V.BN:
            x.plot(w[[A, B], 0], w[[A, B], 1], color=BLUE, lw=4, solid_capstyle="round", zorder=1)
            x.plot(u[[A, B], 0], u[[A, B], 1], color=ORG, lw=1.4, zorder=2)
        x.set_aspect("equal")
        x.invert_yaxis()
        x.axis("off")
        x.set_title(f"Camera {c[1]}", fontsize=7.5, loc="left", color=INK2)
        if j == 0:
            f.text(0.435, 0.955, "b", fontweight="bold", fontsize=9)
    x = f.add_axes([0.82, 0.02, 0.17, 0.42])
    x.axis("off")
    x.plot([], [], color=ORG, lw=1.8, label="Motion capture")
    x.plot([], [], color=BLUE, lw=4, label="Video pose")
    x.legend(loc="center")
    save(f, "fig1_setup")
print("ok", have, len(k), round(med, 2), round(p95, 2))
