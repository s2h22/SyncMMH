"""ViTPose image keypoints for views whose BlazePose-based synchronization failed, to try the alignment again with
better keypoints (49_sync_vitpose.py). The person box of every frame comes from BlazePose, interpolated over its gaps.
Keypoints are in pixels of the original 1920 x 1080 frame, as the BlazePose keypoints used by synclib.
-> work/kp_sync/<cam>_s<s>_<video>.npz: frame (from 0), kp (n, 17, 3: x, y, score; COCO order). Resumable. Needs the videos.
Usage: 48_sync_keypoints.py [LIMIT]   (environment with torch, transformers, opencv; CONTROL=n adds n verified views)"""

import os, sys
import numpy as np, pandas as pd, av, cv2, torch
from multiprocessing import Pool
from paths import WORK as W, RAW

OUT = W + "kp_sync/"
os.makedirs(OUT, exist_ok=True)
SIZE = (192, 256)
MEAN, STD = np.array([0.485, 0.456, 0.406], np.float32), np.array([0.229, 0.224, 0.225], np.float32)


def boxes(cam, s, params, video, step):
    z = np.load(f"{W}blazepose/{cam}_s{s}_{params}_{video}.npz")
    f, u = z["frame"], z["norm"][..., :2] * [1920, 1080]
    if len(f) < 30:
        return None
    lo, hi = np.nanpercentile(u, 2, axis=1), np.nanpercentile(u, 98, axis=1)
    c, wh = (lo + hi) / 2, hi - lo
    c[:, 1] -= 0.08 * wh[:, 1]  # the BlazePose set has no head: extend the box upward
    wh = wh * [1.0, 1.16]
    k = np.arange(len(f))
    med = lambda x: np.array([np.median(x[max(0, i - 7) : i + 8], 0) for i in k])  # steady box
    c, wh = med(c), med(wh)
    t = np.arange(f.min(), f.max() + 1, step)
    c = np.stack([np.interp(t, f, c[:, j]) for j in range(2)], 1)
    wh = np.stack([np.interp(t, f, wh[:, j]) for j in range(2)], 1)
    h = np.maximum(wh[:, 1], wh[:, 0] / 0.75) * 1.3
    return t, c, np.stack([h * 0.75, h], 1)


def crops(a):
    cam, s, params, video, step = a
    try:
        b = boxes(cam, s, params, video, step)
        if b is None:
            return a, None
        t, c, sz = b
        want = {int(x): i for i, x in enumerate(t)}
        out = np.zeros((len(t), SIZE[1], SIZE[0], 3), np.uint8)
        got = np.zeros(len(t), bool)
        with av.open(f"{RAW}{cam}/{video}.MP4") as v:
            st = v.streams.video[0]
            st.thread_type = "AUTO"
            tb, fps, t0 = float(st.time_base), 60000 / 1001, (st.start_time or 0) * float(st.time_base)
            v.seek(int((t[0] / fps + t0) / tb), stream=st, backward=True, any_frame=False)
            for fr in v.decode(st):
                n = round((fr.pts * tb - t0) * fps)
                if n > t[-1]:
                    break
                i = want.get(n)
                if i is None:
                    continue
                M = np.array([[SIZE[0] / sz[i, 0], 0, SIZE[0] / 2 - c[i, 0] * SIZE[0] / sz[i, 0]], [0, SIZE[1] / sz[i, 1], SIZE[1] / 2 - c[i, 1] * SIZE[1] / sz[i, 1]]])
                out[i] = cv2.warpAffine(fr.to_ndarray(format="rgb24"), M, SIZE, flags=cv2.INTER_AREA)
                got[i] = True
        return a, (t[got], c[got], sz[got], out[got])
    except Exception as e:
        return a, repr(e)[:120]


def decode(hm):
    """peak of every heatmap with a quadratic sub-pixel step"""
    n, k, h, w = hm.shape
    v, i = hm.flatten(2).max(2)
    x, y = i % w, i // w
    g = lambda dx, dy: hm.flatten(2).gather(2, ((y + dy).clamp(0, h - 1) * w + (x + dx).clamp(0, w - 1))[..., None])[..., 0].clamp(min=1e-6).log()
    o = g(0, 0)
    f = lambda a, b: ((a - b) / (2 * (a + b - 2 * o)).clamp(max=-1e-3)).clamp(-0.5, 0.5)
    return torch.stack([x + f(g(-1, 0), g(1, 0)), y + f(g(0, -1), g(0, 1))], -1), v


def targets():
    M = pd.read_parquet(W + "match.parquet")
    M = M[M.mocap.notna() & M.act.isin(["lift", "push", "pull", "stand"]) & (M.subject != 1)].drop_duplicates(["act", "mocap", "cam"])
    X = pd.read_pickle(W + "sync_extended.pkl")
    ok = set(zip(X.mocap, X.cam))
    todo = M[[k not in ok for k in zip(M.mocap, M.cam)]]
    n = int(os.environ.get("CONTROL", "0"))
    if n:  # verified views: the offsets from both keypoint sets must agree
        A = X[(X.tier == "A") & (X.act != "walk")].sample(n, random_state=0)
        todo = pd.concat([todo, M.merge(A[["mocap", "cam"]], on=["mocap", "cam"])])
    J = [(r.cam, int(r.subject), r.params, r.file, 6 if r.act == "lift" else 2) for r in todo.itertuples()]
    return [j for j in J if os.path.exists(f"{W}blazepose/{j[0]}_s{j[1]}_{j[2]}_{j[3]}.npz") and not os.path.exists(f"{OUT}{j[0]}_s{j[1]}_{j[3]}.npz")]


if __name__ == "__main__":
    from transformers import VitPoseForPoseEstimation

    J = targets()
    if len(sys.argv) > 1:
        J = J[: int(sys.argv[1])]
    print("videos", len(J), flush=True)
    net = VitPoseForPoseEstimation.from_pretrained("usyd-community/vitpose-plus-huge", torch_dtype=torch.float16).cuda().eval()
    mean, std = torch.tensor(MEAN).cuda().view(1, 3, 1, 1), torch.tensor(STD).cuda().view(1, 3, 1, 1)
    B = int(os.environ.get("BATCH", "16"))
    with Pool(int(os.environ.get("NP", "5"))) as P, torch.inference_mode():
        # eight videos at a time: the crops of long videos would otherwise pile up in memory faster than the network reads them
        for done, (a, r) in enumerate((x for i in range(0, len(J), 8) for x in P.imap_unordered(crops, J[i : i + 8])), 1):
            if r is None or isinstance(r, str):
                print("skipped", a, r, flush=True)
                continue
            t, c, sz, I = r
            K = []
            for i in range(0, len(t), B):
                z = torch.from_numpy(I[i : i + B]).cuda().permute(0, 3, 1, 2).float()
                z = ((z / 255 - mean) / std).half()
                hm = net(z, dataset_index=torch.zeros(len(z), dtype=torch.long).cuda()).heatmaps.float()
                p, v = decode(hm)
                p = (p + 0.5) / torch.tensor([hm.shape[3], hm.shape[2]]).cuda()  # share of the crop
                K.append(torch.cat([p, v[..., None]], -1).cpu().numpy())
            K = np.concatenate(K)
            K[..., :2] = c[:, None] + (K[..., :2] - 0.5) * sz[:, None]
            tmp = f"{OUT}tmp_{os.getpid()}.npz"
            np.savez_compressed(tmp, frame=t.astype(np.int32), kp=K.astype(np.float32))
            os.replace(tmp, f"{OUT}{a[0]}_s{a[1]}_{a[3]}.npz")
            if done % 20 == 0:
                print(done, "of", len(J), flush=True)
    print("done", flush=True)
