"""Counts of trials, camera views, and pose frames in data/metadata.xlsx.

python dataset_summary.py                 counts by tier, camera, and participant
python dataset_summary.py --figure x.png  also draw the trials by box, camera, and hand height
python dataset_summary.py --tiers AB      count only these tiers (default: A, B, and S)
python dataset_summary.py --data DIR      folder with metadata.xlsx (default: ../data)
"""

import argparse
from pathlib import Path
import pandas as pd

FPS = 59.94


def figure(v, path):
    """trials by box, camera views by camera, and height of the hands at origin and destination"""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np

    plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Arial", "Liberation Sans", "DejaVu Sans"], "font.size": 8})
    m = v.drop_duplicates("trial")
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
    ax.hist([m.V_origin_cm.dropna(), m.V_destination_cm.dropna()], bins=e, color=["#1c5cab", "#f0a04b"], label=["Start", "End"], rwidth=0.86)
    ax.set(xlabel="Hand height (cm)", ylabel="Lifts", xticks=range(20, 221, 40), xlim=(20, 220))
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False, fontsize=7.5, loc="upper left", bbox_to_anchor=(0.0, 1.03), ncol=2, handlelength=1, columnspacing=1)
    ax.set_ylim(0, ax.get_ylim()[1] * 1.15)
    fig.text(0.705, 0.94, "Hand height from motion capture", fontsize=8.5, va="center")
    fig.text(0.678, 0.94, "c", fontsize=10, weight="bold", va="center")
    fig.savefig(path, dpi=600, facecolor="white")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--figure", "--lifting")
    p.add_argument("--tiers", default="ABS")
    p.add_argument("--data", default=Path(__file__).resolve().parent.parent / "data")
    a = p.parse_args()
    v = pd.read_excel(Path(a.data) / "metadata.xlsx", sheet_name="trials")
    v = v[v.tier.isin(list(a.tiers))]
    v["video_frames"] = v.end_frame - v.start_frame + 1
    t = v.drop_duplicates("trial")
    print(f"Trials: {len(t):,} ({(t.activity == 'lift').sum():,} lifts, {(t.activity == 'carry').sum():,} carries) in {v.recording.nunique():,} recordings, {t.participant.nunique()} participants")
    print(f"Camera views: {len(v):,}, {v.video_frames.sum() / FPS / 3600:.1f} h of video, {v.pose_frames.sum():,} pose frames")
    print("Frames with a pose:", {c[:-7]: int(v[c].sum()) for c in v.columns if c.endswith(("_2d_frames", "_3d_frames"))})
    for by in ("tier", "camera", "box", "participant"):
        g = v.groupby(by)
        print("\n", pd.DataFrame({"trials": g.trial.nunique(), "views": g.size(), "pose_frames": g.pose_frames.sum()}))
    if a.figure:
        figure(v, a.figure)
