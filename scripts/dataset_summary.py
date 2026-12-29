"""Counts of camera views and frames by activity, camera, and participant.

python dataset_summary.py                 all annotated views and those with verified timing (tier A or B)
python dataset_summary.py --figure x.png  also draw the overview of the views with verified timing
"""

import argparse
from pathlib import Path
import pandas as pd

DATA = Path(__file__).resolve().parent.parent / "data"
FPS = 59.94
ORDER = ["lift", "carry", "walk", "push", "pull", "stand"]


def load():
    rows, head = [], None
    for line in open(DATA / "metadata.txt"):
        line = line.strip()
        if "_" in line:
            activity, rest = line.split("_")
            head = [activity, *rest.split("-")]
        elif line:
            start, end = map(int, line.split("/"))
            rows.append([*head, end - start + 1])
    d = pd.DataFrame(rows, columns=["activity", "camera", "subject", "task_parameters", "video", "frames"])
    d["subject"] = d.subject.str[1:].astype(int)
    d = d[d.subject != 1].reset_index(drop=True)  # pilot participant
    s = pd.read_csv(DATA / "sync" / "sync_offsets.csv").rename(columns={"cam": "camera"})
    key = ["activity", "camera", "subject", "task_parameters", "video"]
    carry = d.activity == "carry"
    d.loc[carry, "activity"] = "lift"  # one recording type in sync_offsets.csv
    d = d.merge(s[key + ["tier"]], on=key, how="left", validate="many_to_one")
    d["verified"] = d.tier.isin(["A", "B"])
    d.loc[carry.to_numpy(), "activity"] = "carry"
    return d


def table(d, by):
    t = pd.DataFrame({"views": d.groupby(by).size(), "frames": d.groupby(by).frames.sum()})
    v = d[d.verified].groupby(by)
    t["verified_views"], t["verified_frames"] = v.size(), v.frames.sum()
    return t.fillna(0).astype(int)


def figure(d, path):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Arial", "Liberation Sans", "DejaVu Sans"]})
    v = d[d.verified]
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
            tx = fig.add_axes([0.275 + 0.5 * c, 0.475 - 0.465 * r, 0.22, 0.44])
            tx.set(xlim=(0, 1), ylim=(0, 1))
            tx.axis("off")
            for i, k in enumerate(n.index):
                y = 0.5 + ((len(n) - 1) / 2 - i) * 0.145
                tx.add_patch(plt.Rectangle((0.0, y - 0.035), 0.055, 0.07, color=col[k], lw=0))
                tx.text(0.09, y, nm(k), va="center", fontsize=8)
                tx.text(0.70, y, f"{n[k]:,}", va="center", ha="right", fontsize=8)
                tx.text(0.98, y, f"{100 * n[k] / n.sum():.1f}%", va="center", ha="right", fontsize=8, color="#52514e")
            if r == 0:
                fig.text(0.05 + 0.5 * c, 0.96, by.capitalize(), fontsize=10, weight="bold", va="center")
        fig.text(0.02, 0.695 - 0.465 * r, name, rotation=90, fontsize=9, weight="bold", va="center", ha="center")
    fig.savefig(path, dpi=400, facecolor="white")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--figure")
    a = p.parse_args()
    d = load()
    v = d[d.verified]
    print(f"All views: {len(d):,}, {d.frames.sum():,} frames, {d.frames.sum() / FPS / 3600:.1f} h")
    print(f"Verified timing: {len(v):,}, {v.frames.sum():,} frames, {v.frames.sum() / FPS / 3600:.1f} h")
    print("\n", table(d, "activity").reindex(ORDER), "\n\n", table(d, "camera"), "\n\n", table(d, "subject"))
    if a.figure:
        figure(d, a.figure)
