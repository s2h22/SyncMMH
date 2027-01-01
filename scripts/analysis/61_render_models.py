"""Clip for the README: motion capture in 3D, and motion capture with each of the six pose models in the image of one camera.
Reads a SyncMMH 2.0 folder (metadata.xlsx, mocap/, pose/); only skeletons are drawn. Shown at 30 frames per second: the motion
capture at its own samples, the pose models (stored at a lower rate) interpolated between their samples.

Usage: 61_render_models.py DATA RECORDING CAMERA OUT.gif [trial ...]     (LOADER = folder of load_recording.py)"""

import io
import os
import sys
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
from PIL import Image

sys.path.insert(0, os.environ.get("LOADER", "../SyncMMH/scripts"))
from load_recording import Recording, COMMON, F, CENTER

TITLE = dict(blazepose="BlazePose", openpose="OpenPose", hrnet="HRNet", vitpose="ViTPose", nlf="NLF", sam3d_body="SAM 3D Body")
BONES = [(0, 1), (6, 7), (0, 6), (1, 7), (0, 2), (2, 4), (1, 3), (3, 5), (6, 8), (8, 10), (7, 9), (9, 11)]  # in the order of COMMON
FEET = ["left_ankle", "left_heel", "left_toe", "right_ankle", "right_heel", "right_toe"]
BACK, PANEL, GRID, INK, INK2 = "#0d131c", "#161f2b", "#2c3949", "#e6edf3", "#9aa7b5"
MOCAP, MODEL = "#ff9a3c", "#4aa8ff"
STEP, FPS = 2, 30  # every second video frame


def at_frames(fr, x, f):
    """x (n, 12, 2) given at the frames fr, interpolated at the frames f; NaN more than one stored step from a sample"""
    i = np.searchsorted(fr, f).clip(1, len(fr) - 1)
    a, b = fr[i - 1], fr[i]
    w = ((f - a) / np.maximum(b - a, 1)).clip(0, 1)[:, None, None]
    out = (1 - w) * x[i - 1] + w * x[i]
    out[(b - a > 6) | (f < a) | (f > b)] = np.nan
    return out


def bones(ax, p, color, lw, ms, pairs=BONES, three=False):
    for a, b in pairs:
        if np.isfinite(p[[a, b]]).all():
            ax.plot(*p[[a, b]].T, color=color, lw=lw, solid_capstyle="round")
    ax.plot(*p.T, "o", color=color, ms=ms, mfc=PANEL, mew=lw * 0.75)


def card(fig, x, y, w, h, label):
    fig.add_artist(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=0.008", fc=PANEL, ec="none", transform=fig.transFigure, zorder=-1))
    fig.text(x + 0.012, y + h - 0.022, label, color=INK2, fontsize=10.5, va="top")


def frame(k):
    fig = plt.figure(figsize=(12, 7.2), dpi=80, facecolor=BACK)
    fig.text(0.012, 0.965, "Lifting a box between shelves", color=INK, fontsize=15, va="center")
    for x, c, n in ((0.60, MOCAP, "Motion capture"), (0.80, MODEL, "Pose from video")):
        fig.add_artist(plt.Line2D([x, x + 0.035], [0.965, 0.965], color=c, lw=2.4, marker="o", mfc=BACK, markevery=[1], transform=fig.transFigure))
        fig.text(x + 0.045, 0.965, n, color=INK, fontsize=11.5, va="center")
    # 3D view of the motion capture
    card(fig, 0.008, 0.012, 0.30, 0.918, "3D view, motion capture")
    ax = fig.add_axes([0.0, 0.0, 0.316, 0.90], projection="3d", facecolor="none")
    ax.set_axis_off()
    ax.view_init(elev=14, azim=VIEW)
    lo, hi = BOX3
    for g in np.arange(np.floor(lo[0] * 2) / 2, hi[0] + 0.5, 0.5):
        ax.plot([g, g], [lo[1], hi[1]], [0, 0], color=GRID, lw=0.8)
    for g in np.arange(np.floor(lo[1] * 2) / 2, hi[1] + 0.5, 0.5):
        ax.plot([lo[0], hi[0]], [g, g], [0, 0], color=GRID, lw=0.8)
    q = J3[k]
    for w in (0, 1):  # path of the wrists over the last second
        t = J3[max(CUT[k], k - 30) : k + 1, w]
        for i in range(1, len(t)):
            ax.plot(*t[i - 1 : i + 1].T, color=MOCAP, lw=1.4, alpha=0.6 * i / len(t))
    bones(ax, q, MOCAP, 2.4, 5, pairs=BONES3)
    ax.set_xlim(lo[0], hi[0])
    ax.set_ylim(lo[1], hi[1])
    ax.set_zlim(0, hi[2])
    ax.set_box_aspect((hi[0] - lo[0], hi[1] - lo[1], hi[2]), zoom=1.08)
    # one camera, six models
    for n, m in enumerate(MODELS):
        x, y = 0.316 + 0.228 * (n % 3), 0.478 - 0.466 * (n // 3)
        card(fig, x, y, 0.220, 0.452, TITLE[m])
        ax = fig.add_axes([x + 0.004, y + 0.006, 0.212, 0.40], facecolor="none")
        ax.set_axis_off()
        ax.set_xlim(C[0] - H * 0.883, C[0] + H * 0.883)
        ax.set_ylim(C[1] + H, C[1] - H)
        bones(ax, REF[k], MOCAP, 2.6, 5.5)
        bones(ax, EST[m][k], MODEL, 1.9, 4.5)
    b = io.BytesIO()
    fig.savefig(b, format="png", facecolor=BACK)
    plt.close(fig)
    return b.getvalue()


if __name__ == "__main__":
    data, rec, cam, out = sys.argv[1:5]
    r = Recording(data, rec)
    T = pd.read_excel(data + "/metadata.xlsx", sheet_name="trials")
    T = T[(T.recording == rec) & (T.camera == cam)]
    T = T[T.trial.isin(sys.argv[5:])] if sys.argv[5:] else T
    MODELS = [m for m in TITLE if r.pose(m, cam, "3d") is not None]
    f = np.concatenate([np.arange(x.start_frame, x.end_frame + 1, STEP) for x in T.itertuples()])
    CUT = np.concatenate([np.full(len(np.arange(x.start_frame, x.end_frame + 1, STEP)), n) for n, x in zip(np.cumsum([0] + [len(np.arange(x.start_frame, x.end_frame + 1, STEP)) for x in T.itertuples()]), T.itertuples())])
    p = r.pose(MODELS[0], cam, "3d")
    rate, off = np.polyfit(p["frame"], p["mocap_sample"], 1)
    J = r.at(off + rate * f)  # (n, 16, 3) laboratory axes, Y up
    J3 = J[..., [2, 0, 1]]  # drawn with the height on the vertical axis
    names = r.joint_names
    k12 = [names.index(n) for n in COMMON]
    BONES3 = [(k12[a], k12[b]) for a, b in BONES] + [(names.index(FEET[i + a]), names.index(FEET[i + b])) for i in (0, 3) for a, b in ((0, 1), (1, 2), (0, 2))]
    lo, hi = np.nanmin(J3, (0, 1)), np.nanmax(J3, (0, 1))
    mid, half = (lo[:2] + hi[:2]) / 2, max(hi[:2] - lo[:2]) / 2 + 0.15
    BOX3 = (np.r_[mid - half, 0], np.r_[mid + half, hi[2] + 0.1])
    VIEW = float(os.environ.get("VIEW", "-60"))
    REF = r.project(J[:, k12], cam)
    EST, err = {}, {}
    for m in MODELS:
        if r.pose(m, cam, "2d") is not None:
            q = r.pose(m, cam, "2d")
            fr, e = q["frame"], q["keypoints"][:, [q["names"].index(n) for n in COMMON], :2]
        else:
            q = r.pose(m, cam, "3d")
            e = q["joints"][:, [q["names"].index(n) for n in COMMON]]  # absolute position in camera axes
            fr, e = q["frame"], e[..., :2] / e[..., 2:] * F + CENTER
        EST[m] = at_frames(fr, e, f)
        err[m] = round(float(np.nanmedian(np.linalg.norm(EST[m] - REF, axis=-1))), 1)
    lo, hi = np.nanmin(REF, (0, 1)), np.nanmax(REF, (0, 1))
    C, H = (lo + hi) / 2, (hi[1] - lo[1]) * 0.56 + 14
    import multiprocessing

    with ProcessPoolExecutor(10, mp_context=multiprocessing.get_context("fork")) as ex:
        png = list(ex.map(frame, range(len(f)), chunksize=4))
    ims = [Image.open(io.BytesIO(b)).convert("RGB") for b in png]
    pal = ims[len(ims) // 2].convert("P", palette=Image.ADAPTIVE, colors=64)
    ims = [i.quantize(palette=pal, dither=Image.Dither.NONE) for i in ims]
    ims[0].save(out, save_all=True, append_images=ims[1:], duration=round(1000 / FPS), loop=0, optimize=True)
    print(out, len(ims), "frames", os.path.getsize(out) // 1024, "kB;", "median px:", err)
