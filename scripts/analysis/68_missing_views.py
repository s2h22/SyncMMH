"""Camera views without an annotation. The video annotation of a camera sometimes lacks a lift that the motion capture and the
other cameras have, although the camera is synchronized for that recording. Its frames then follow from the trial's motion capture
samples and the camera's own timing: video_frame = (mocap_sample - offset_frames) / rate.
-> the views table with these rows added; column frames_from = "annotation" or "motion capture".
Usage: 68_missing_views.py RELEASE OUT.csv     (RELEASE = folder with views.csv and motions.csv; work/videos.parquet for the video lengths)"""
import sys

import numpy as np
import pandas as pd
from paths import WORK as W

src, out = sys.argv[1:3]
M = pd.read_csv(src + "/motions.csv")
M = M[M.activity.isin(["lift", "carry"])]
V = pd.read_csv(src + "/views.csv")
V = V[V.motion.isin(M.motion)].assign(frames_from="annotation")
C = V.groupby(["recording", "camera"]).agg(tier=("tier", "first"), video=("video", "first"), task_parameters=("task_parameters", "first"), offset_frames=("offset_frames", "first"), rate=("rate", "first"), aligned_with=("aligned_with", "first"), n=("offset_frames", "nunique"), v=("video", "nunique")).reset_index()
assert (C.n == 1).all() and (C.v == 1).all()  # one video and one timing per recording and camera
X = C.drop(columns=["n", "v"]).merge(M[["motion", "recording", "start_sample", "end_sample"]], on="recording")
X = X[~pd.MultiIndex.from_frame(X[["motion", "camera"]]).isin(pd.MultiIndex.from_frame(V[["motion", "camera"]]))].copy()
X["start_frame"] = np.round((X.start_sample - X.offset_frames) / X.rate).astype(int)
X["end_frame"] = np.round((X.end_sample - X.offset_frames) / X.rate).astype(int)
n = pd.read_parquet(W + "videos.parquet").rename(columns=dict(cam="camera", file="video"))[["camera", "video", "frames"]]
X = X.merge(n, on=["camera", "video"], how="left")
inside = (X.start_frame >= 0) & (X.end_frame < X.frames)
X = X[inside].assign(frames_from="motion capture")
A = pd.concat([V, X[V.columns]]).sort_values(["motion", "camera"])
assert not A.duplicated(["motion", "camera"]).any()
A.to_csv(out, index=False)
print("views", len(V), "added", len(X), "outside the video", int((~inside).sum()), X.camera.value_counts().to_dict(), "trials", X.motion.nunique())
