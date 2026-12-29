"""Counts of camera views and frames by activity, camera, and participant.

python dataset_summary.py                 all annotated views and those with verified timing
python dataset_summary.py --figure x.png  also draw the overview of the views with verified timing
python dataset_summary.py --lifting x.png also draw the lifts and carries by box, camera, and hand height
python dataset_summary.py --tiers AB      count only these tiers (default: A, B, and S)
"""

import argparse
from pathlib import Path
import pandas as pd

DATA = Path(__file__).resolve().parent.parent / "data"
FPS = 59.94
TIERS = "ABS"
ORDER = ["lift", "carry", "walk", "push", "pull", "stand"]


def load():
    """all annotated views from metadata.txt, and the views with verified timing from views.csv (corrected labels)"""
    rows, head = [], None
    for line in open(DATA / "metadata.txt"):
        line = line.strip()
        if "_" in line:
            activity, rest = line.split("_")
            head = [activity, *rest.split("-")[:2]]
        elif line:
            start, end = map(int, line.split("/"))
            rows.append([*head, end - start + 1])
    d = pd.DataFrame(rows, columns=["activity", "camera", "participant", "frames"])
    d["participant"] = "s" + d.participant.str[1:].str.zfill(2)
    d = d[d.participant != "s01"]  # pilot participant
    v = pd.read_csv(DATA / "views.csv").merge(pd.read_csv(DATA / "motions.csv")[["motion", "activity", "participant"]])
    v = v[v.tier.isin(list(TIERS))]
    v["frames"] = v.end_frame - v.start_frame + 1
    return d, v


def table(d, v, by):
    t = pd.DataFrame({"views": d.groupby(by).size(), "frames": d.groupby(by).frames.sum()})
    g = v.groupby(by)
    t["verified_motions"], t["verified_views"], t["verified_frames"] = g.motion.nunique(), g.size(), g.frames.sum()
    return t.fillna(0).astype(int)


def figure(v, path):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Arial", "Liberation Sans", "DejaVu Sans"]})
    act = dict(zip(ORDER, ["#2a78d6", "#1baf7a", "#eda100", "#4a3aa7", "#e34948", "#7a7974"]))
    cam = dict(zip(["c1", "c2", "c3", "c4", "c5"], ["#0d366b", "#1c5cab", "#3987e5", "#86b6ef", "#cde2fb"]))
    fig = plt.figure(figsize=(7.2, 3.35))
    for r, (name, val) in enumerate([("Camera views", None), ("Frames", "frames")]):
        for c, (by, col, nm) in enumerate(
            [("activity", act, str.capitalize), ("camera", cam, lambda k: "Camera " + k[1])]
        ):
            g = v.groupby(by)
            n = (g.size() if val is None else g[val].sum()).reindex(list(col))
            ax = fig.add_axes([0.05 + 0.5 * c, 0.475 - 0.465 * r, 0.205, 0.44])
            ax.pie(n, colors=list(col.values()), startangle=90, counterclock=False,
                   wedgeprops=dict(edgecolor="white", linewidth=0.8))
            tx = fig.add_axes([0.27 + 0.5 * c, 0.475 - 0.465 * r, 0.225, 0.44])
            tx.set(xlim=(0, 1), ylim=(0, 1))
            tx.axis("off")
            for i, k in enumerate(n.index):
                y = 0.5 + ((len(n) - 1) / 2 - i) * 0.145
                tx.add_patch(plt.Rectangle((0.0, y - 0.035), 0.055, 0.07, color=col[k], lw=0))
                tx.text(0.09, y, nm(k), va="center", fontsize=8)
                tx.text(0.735, y, f"{n[k]:,}", va="center", ha="right", fontsize=8)
                tx.text(0.98, y, f"{100 * n[k] / n.sum():.1f}%", va="center", ha="right", fontsize=8, color="#52514e")
            if r == 0:
                fig.text(0.05 + 0.5 * c, 0.96, by.capitalize(), fontsize=10, weight="bold", va="center")
        fig.text(0.02, 0.695 - 0.465 * r, name, rotation=90, fontsize=9, weight="bold", va="center", ha="center")
    fig.savefig(path, dpi=400, facecolor="white")


def lifting(path):
    """lifts and carries with verified timing: by box, by camera, and by height of the hands at start and end"""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np

    plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Arial", "Liberation Sans", "DejaVu Sans"], "font.size": 8})
    m = pd.read_csv(DATA / "motions.csv")
    m = m[m.activity.isin(["lift", "carry"])]
    v = pd.read_csv(DATA / "views.csv")
    v = v[v.motion.isin(m.motion) & v.tier.isin(list(TIERS))]
    m = m[m.motion.isin(v.motion)]
    kind = np.where(m.activity == "carry", "Large, carried", m.box.str.capitalize())
    A = pd.Series(kind).value_counts().reindex(["Small", "Medium", "Large", "Large, carried"])
    B = v.camera.map(lambda c: "Camera " + c[1]).value_counts().sort_index()
    fig = plt.figure(figsize=(7.2, 2.0))
    for x0, n, col, name in (
        (0.012, A, ["#9ec5f4", "#3987e5", "#0d366b", "#1baf7a"], f"Lifts by box (n = {A.sum():,})"),
        (0.345, B, ["#0d366b", "#1c5cab", "#3987e5", "#86b6ef", "#cde2fb"], f"Camera views (n = {B.sum():,})"),
    ):
        ax = fig.add_axes([x0, 0.1, 0.135, 0.68])
        ax.pie(n, colors=col, startangle=90, counterclock=False, radius=1.2, wedgeprops=dict(edgecolor="white", linewidth=0.8))
        tx = fig.add_axes([x0 + 0.155, 0.04, 0.16, 0.8])
        tx.set(xlim=(0, 1), ylim=(0, 1))
        tx.axis("off")
        for i, k in enumerate(n.index):
            y = 0.5 + ((len(n) - 1) / 2 - i) * 0.17
            tx.add_patch(plt.Rectangle((0, y - 0.045), 0.07, 0.09, color=col[i], lw=0))
            tx.text(0.11, y, f"{k}\n{n.iloc[i]:,} ({100 * n.iloc[i] / n.sum():.0f}%)", va="center", fontsize=7.2, linespacing=1.05)
        fig.text(x0 + 0.02, 0.94, name, fontsize=8.5, va="center")
        fig.text(x0 - 0.007, 0.94, "a" if x0 < 0.1 else "b", fontsize=10, weight="bold", va="center")
    ax = fig.add_axes([0.735, 0.2, 0.245, 0.63])
    e = np.arange(20, 221, 20)
    ax.hist([m.start_hand_height_cm.dropna(), m.end_hand_height_cm.dropna()], bins=e, color=["#1c5cab", "#f0a04b"], label=["Start", "End"], rwidth=0.86)
    ax.set(xlabel="Hand height (cm)", ylabel="Lifts", xticks=range(20, 221, 40), xlim=(20, 220))
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False, fontsize=7.5, loc="upper left", bbox_to_anchor=(0.0, 1.03), ncol=2, handlelength=1, columnspacing=1)
    ax.set_ylim(0, ax.get_ylim()[1] * 1.15)
    fig.text(0.705, 0.94, "Hand height from motion capture", fontsize=8.5, va="center")
    fig.text(0.678, 0.94, "c", fontsize=10, weight="bold", va="center")
    fig.savefig(path, dpi=600, facecolor="white")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--figure")
    p.add_argument("--lifting")
    p.add_argument("--tiers", default=TIERS)
    a = p.parse_args()
    TIERS = a.tiers
    d, v = load()
    print(f"All views: {len(d):,}, {d.frames.sum():,} frames, {d.frames.sum() / FPS / 3600:.1f} h")
    print(f"Verified timing: {v.motion.nunique():,} motions in {v.recording.nunique():,} recordings, {len(v):,} views, {v.frames.sum():,} frames, {v.frames.sum() / FPS / 3600:.1f} h")
    print("\n", table(d, v, "activity").reindex(ORDER), "\n\n", table(d, v, "camera"), "\n\n", table(d, v, "participant"))
    if a.figure:
        figure(v, a.figure)
    if a.lifting:
        lifting(a.lifting)
