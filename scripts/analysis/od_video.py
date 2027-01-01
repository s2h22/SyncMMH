"""Shared by 17_nlf_od.py and 19_sam3d.py: frames at the origin and destination of every lift, decoded by several threads and
resampled from the SuperView lens to an ideal pinhole image, so that the models get correct camera intrinsics."""

import os
import queue
import threading
import numpy as np
import pandas as pd
import av
import torch
from synclib import W, GLENS, SV, FPS
from paths import RAW

F = 620.0  # focal length of the pinhole image, pixels
ND = int(os.environ.get("ND", "9"))  # decoder threads
LIMIT = int(os.environ.get("LIMIT", "0"))  # only the first videos, for a quick test


TIER_S = bool(os.environ.get("VIEWS"))  # VIEWS = the public views.csv: work on tier S, results go to <folder>_s
DENSE = TIER_S and bool(os.environ.get("DENSE"))  # with DENSE=1: every tier, whole lifts on the grid of STEP, results go to <folder>_dense
SUFFIX = "_dense" if DENSE else "_s" if TIER_S else ""
STEP = int(os.environ.get("STEP", "6"))  # distance between frames inside a lift: 6 = 10 Hz, 3 = 20 Hz, 2 = 30 Hz, 1 = 60 Hz
MERGE = bool(os.environ.get("MERGE"))  # a stored result is not skipped: the frames it lacks are computed and added to it


def tier_s_lifts():
    """lifts and carries of tier S (of every tier with DENSE), in the form of rnle.parquet (frames from 1)"""
    v = pd.read_csv(os.environ["VIEWS"])
    v = v[((v.tier == "S") | DENSE) & v.recording.str.contains("_lift_|_carry_")]
    return pd.DataFrame(dict(s=v.motion.str[1:3].astype(int), cam=v.camera, file=v.video, start=v.start_frame + 1, end=v.end_frame + 1))


def dense_frames(a, b):
    """every STEP-th frame of the video inside a lift (every sixth: 10 Hz)"""
    return list(range(-(-a // STEP) * STEP, b + 1, STEP))


def lift_jobs(folder, offsets, need=None):
    """(output file, video, frames) for every video without a result. offsets: frames inside each 0.2 s window"""
    S = pd.read_parquet(W + "rnle.parquet", columns=["s", "cam", "file", "start", "end"])
    if TIER_S:
        S, folder, need = tier_s_lifts(), folder + SUFFIX, need and need + SUFFIX
    jobs = []
    os.makedirs(W + folder, exist_ok=True)
    for (s, c, f), g in S.groupby(["s", "cam", "file"]):
        n = f"{c}_s{s}_{f}.npz"
        out = f"{W}{folder}/{n}"
        if (os.path.exists(out) and not MERGE) or (need and not os.path.exists(f"{W}{need}/{n}")):
            continue
        # start and end count from 1, video frames from 0: the grid is laid on the frame numbers of the video
        k = np.unique(
            np.concatenate([[a + i for i in offsets] + [b - i for i in offsets] + (dense_frames(a - 1, b - 1) if DENSE else []) for a, b in zip(g.start, g.end)])
        )
        k = k[k >= 0]
        if os.path.exists(out):
            with np.load(out) as z:
                k = np.setdiff1d(k, z["frame"])
            if not len(k):
                continue
        jobs.append((out, f"{RAW}{c}/{f}.MP4", k))
    np.random.default_rng(0).shuffle(jobs)  # any partial result is then spread over all participants and cameras
    if LIMIT:
        jobs = jobs[:LIMIT]
    print("videos", len(jobs), "frames", sum(len(j[2]) for j in jobs), flush=True)
    return jobs


def superview(px):
    """pinhole pixels (...,2) -> normalised coordinates in the SuperView frame, for grid_sample"""
    X = (px[..., 0] - 960) / F
    Y = (px[..., 1] - 540) / F
    r = torch.sqrt(X * X + Y * Y) + 1e-9
    a = torch.atan(r)
    d = GLENS[0] * a * (1 + GLENS[3] * a**2 + GLENS[4] * a**4) / r
    u = X * d
    v = (u / 960) ** 2
    return torch.stack(
        [
            ((u * SV[0] * (1 + SV[1] * v + SV[2] * v * v) + GLENS[1]) * 2 + 1) / 1920 - 1,
            ((Y * d + GLENS[2]) * 2 + 1) / 1080 - 1,
        ],
        -1,
    )


def intrinsics():
    return torch.tensor([[[F, 0, 960], [0, F, 540], [0, 0, 1.0]]]).cuda()


def decode(J, Q):
    """take videos from queue J, put batches of up to 8 frames (output file, images, frame numbers, last batch?) in queue Q"""
    while True:
        try:
            out, p, k = J.get_nowait()
        except queue.Empty:
            Q.put(None)
            return
        try:
            buf = []
            ids = []
            with av.open(p) as c:
                st = c.streams.video[0]
                st.thread_type = "SLICE"
                st.codec_context.thread_count = 2
                tb = float(st.time_base)
                fps = FPS
                t0 = (st.start_time or 0) * tb
                w = k.tolist()
                i = 0
                last = -(10**9)
                while i < len(w):
                    # jump only when the next wanted frame is far away; frame number comes from the timestamp
                    if w[i] - last > 45 or last < 0:
                        c.seek(int((w[i] / fps + t0) / tb), stream=st, backward=True, any_frame=False)
                    for fr in c.decode(st):
                        n_ = round((fr.pts * tb - t0) * fps)
                        last = n_
                        if n_ >= w[i]:
                            buf.append(fr.to_ndarray(format="rgb24"))
                            ids.append(n_)
                            i += 1
                            if len(buf) == 8:
                                Q.put((out, np.stack(buf), ids, False))
                                buf = []
                                ids = []
                            if i == len(w) or w[i] - n_ > 45:
                                break
                    else:
                        break
            Q.put((out, np.stack(buf) if buf else None, ids, True))
        except Exception as e:
            print("decode", p, repr(e)[:150], flush=True)
            Q.put((out, None, [], "bad"))


def batches(jobs):
    """decoded batches of all videos; frames keep their order within a video"""
    Q = queue.Queue(maxsize=2 * ND)
    J = queue.Queue()
    done = 0
    for j in jobs:
        J.put(j)
    for _ in range(ND):
        threading.Thread(target=decode, args=(J, Q), daemon=True).start()
    while done < ND:
        q = Q.get()
        if q is None:
            done += 1
        else:
            yield q


def save(out, R):
    """R: (frame, joints, uncertainty, boxes) per frame; written under a temporary name first"""
    t = out + ".tmp.npz"
    d = dict(frame=np.array([r[0] for r in R]), j3=np.stack([r[1] for r in R]), unc=np.stack([r[2] for r in R]), box=np.stack([r[3] for r in R]))
    if MERGE and os.path.exists(out):  # stored frames stay as they are; new frames are put in their place
        with np.load(out) as z:
            new = ~np.isin(d["frame"], z["frame"])
            d = {k: np.concatenate([z[k], v[new]]) for k, v in d.items()}
        i = np.argsort(d["frame"], kind="stable")
        d = {k: v[i] for k, v in d.items()}
    np.savez_compressed(t, F=F, **d)
    os.replace(t, out)
