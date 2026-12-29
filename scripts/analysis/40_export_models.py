"""Pair the pose of each of the five further models with the synchronized motion capture, one file per recording and model.
-> OUT/pose_<model>/recordings/sNN/<recording>_<model>.npz, to be unzipped next to the files of 39_export_dataset.py
Usage: 40_export_models.py OUT POSE_3D  (OUT/views.csv from 39, POSE_3D = data/pose_3d of the repository)"""

import glob
import os
import sys
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import pandas as pd

sys.path.append(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
try:
    from load_recording import Recording
except ImportError:  # outside the repository
    sys.path.append(os.environ["LOADER"])
    from load_recording import Recording

MODELS = ["nlf", "sam3d_body", "openpose", "hrnet", "vitpose"]


def job(a):
    out, pose, model, s, V = a
    D, G = {}, {}
    with np.load(f"{pose}/{model}/{s}.npz") as f:
        z = {k: f[k] for k in f.files}
    for i, (cam, video) in enumerate(zip(z["camera"], z["video"])):
        v = V[(V.camera == cam) & (V.video == video)]
        assert v.recording.nunique() == 1 and v.offset_frames.nunique() == 1, (s, cam, video)
        v = v.iloc[0]
        if v.recording not in D:
            G[v.recording] = Recording(f"{out}/recordings/{s}/{v.recording}.npz")
            D[v.recording] = dict(joint_names=z["joint_names"], mocap_joint_names=np.array(G[v.recording].joint_names))
        d, g = D[v.recording], G[v.recording]
        parts = [("", "joints", "frame", "video_index")]
        if "keypoints" in z:
            d["keypoint_names"] = z["keypoint_names"]
            parts = [("", "joints", "joints_frame", "joints_video_index"), ("_keypoints", "keypoints", "frame", "video_index")]
        for tag, what, frame, index in parts:
            k = z[index] == i
            assert f"{cam}_{what}" not in d
            d[f"{cam}_{what}"] = z[what][k]
            d[f"{cam}{tag}_frame"] = z[frame][k]
            sample = np.round(v.offset_frames + v.rate * z[frame][k], 3)
            d[f"{cam}{tag}_mocap_sample"] = sample
            d[f"{cam}{tag}_mocap"] = np.round(g.at(sample), 4).astype(np.float32)
        d[f"{cam}_up"] = z["up"][i]
    os.makedirs(f"{out}/pose_{model}/recordings/{s}", exist_ok=True)
    for r, d in D.items():
        np.savez_compressed(f"{out}/pose_{model}/recordings/{s}/{r}_{model}.npz", **d)
    return model, len(z["frame"]), len(D)


if __name__ == "__main__":
    out, pose = sys.argv[1:3]
    V = pd.read_csv(out + "/views.csv")
    S = sorted(os.path.basename(f)[:3] for f in glob.glob(f"{pose}/nlf/*.npz"))
    A = [(out, pose, m, s, V[V.recording.str[:3] == s]) for m in MODELS for s in S]
    with ProcessPoolExecutor(int(os.environ.get("NP", 8))) as p:
        R = pd.DataFrame(p.map(job, A), columns=["model", "frames", "recordings"])
    print(R.groupby("model", sort=False).sum())
