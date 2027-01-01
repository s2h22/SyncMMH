"""3D pose from one camera for the image-only models: 2D keypoints (36_kp_models.py) -> VideoPose3D (Pavllo et al., 2019; 243 frames at 50 Hz).
-> work/kp3d/<video>.npz: frame, and per model j3 (n,17,3) in metres, camera axes, root-relative (Human3.6M joints).
The rays are first turned towards the person, so that the network sees a centred person at the focal length it was trained with; the result is
turned back. SKIP=2 keeps every second context frame (check of the frame rate only)."""

import sys, os, glob, numpy as np, pandas as pd, torch
from paths import WORK as W, MODELS as K, THIRD_PARTY as H

IN = W + os.environ.get("KPOUT", "kp") + "/"
OUT = W + os.environ.get("KP3D", "kp3d") + "/"
DENSE = False
os.makedirs(OUT, exist_ok=True)
SKIP = int(os.environ.get("SKIP", "1"))
PAD = 146
HZ = 60000 / 1001 / 50
sys.path.insert(0, H + "VideoPose3D")
from model import TemporalModel

if os.environ.get("VIEWS"):
    from od_video import dense_frames

N = TemporalModel(17, 2, 17, filter_widths=[3] * 5, causal=False, dropout=0.25, channels=1024)
N.load_state_dict(
    torch.load(K + "videopose3d_coco.bin", map_location="cpu", weights_only=True)["model_pos"], strict=True
)
N = N.cuda().eval()
RF = (N.receptive_field() - 1) // 2
L = [4, 5, 6, 11, 12, 13]
R = [1, 2, 3, 14, 15, 16]
KL = [1, 3, 5, 7, 9, 11, 13, 15]
KR = [2, 4, 6, 8, 10, 12, 14, 16]


def turn(d):
    """rotation that brings direction d (camera axes, y down) to the optical axis without roll"""
    z = d / np.linalg.norm(d)
    x = np.cross([0, 1.0, 0], z)
    x /= np.linalg.norm(x)
    return np.stack([x, np.cross(z, x), z])


@torch.inference_mode()
def lift(fr, uv, t):
    """fr: frames with keypoints; uv (n,17,2) pinhole pixels; t: frames wanted"""
    g = np.arange(t[0] - PAD, t[-1] + PAD + HZ, HZ)
    k = (fr >= g[0] - 12) & (fr <= g[-1] + 12)
    f, u = fr[k], uv[k]
    u = np.stack([np.interp(g, f, u[:, j, c]) for j in range(17) for c in range(2)], 1).reshape(-1, 17, 2)
    d = np.concatenate([(u - [960, 540]) / 620, np.ones((*u.shape[:2], 1))], -1)
    A = turn(np.median(d[:, [11, 12]].mean(1), 0))
    d = d @ A.T
    x = d[..., :2] / d[..., 2:] * 2.29  # 2.29 = 2 x 1145/1000, focal length of Human3.6M
    X = torch.from_numpy(x).float().cuda()[None]
    X = torch.cat([X[:, :1].expand(-1, RF, -1, -1), X, X[:, -1:].expand(-1, RF, -1, -1)], 1)
    Y = X.clone()
    Y[..., 0] *= -1
    Y[:, :, KL + KR] = Y[:, :, KR + KL]
    o = N(torch.cat([X, Y]))
    q = o[1:].clone()
    q[..., 0] *= -1
    q[:, :, L + R] = q[:, :, R + L]
    o = ((o[:1] + q) / 2)[0].cpu().numpy() @ A  # mean with the mirrored input, as in the original evaluation
    return np.stack([np.interp(t, g, o[:, j, c]) for j in range(17) for c in range(3)], 1).reshape(-1, 17, 3)


def ends(g):
    """the six frames at the ends of every lift that the NLF run adds to the grid"""
    return np.unique([f for x, y in zip(g.start, g.end) for f in (x, x + 6, x + 12, y - 12, y - 6, y)])


def phases(fr, t, extra, step):
    """(wanted frames, usable input frames) per 10 Hz sequence. The network always reads a sequence at 10 Hz: a wanted frame is
    lifted from the input frames that lie a multiple of six frames away, so a value does not depend on which other frames exist."""
    p = np.where(t % step == 0, t % 6, 0)
    for q in np.unique(p):
        yield p == q, (fr % 6 == q) | (np.isin(fr, extra) if q == 0 else False)


def dense(fr, uv, g, old, step, enough, found=None, with_ends=True):
    """lifted joints of one video on the grid: stored frames (old = frames, joints) are kept, the others computed -> frames, joints"""
    F_, J_ = ([old[0]], [old[1]]) if old is not None else ([], [])
    have = old[0] if old is not None else np.zeros(0, int)
    extra = ends(g)
    for x, y in zip(g.start, g.end):
        t = np.unique(([x, x + 6, x + 12, y - 12, y - 6, y] if with_ends else []) + dense_frames(x - 1, y - 1))  # start and end count from 1, video frames from 0
        t = t[~np.isin(t, have)]
        for a, use in phases(fr, t, extra, step):
            if not enough((use & (fr >= x - PAD) & (fr <= y + PAD)).sum(), x, y):
                continue  # too few input frames of this sequence around the lift
            j = lift(fr[use], uv[use], t[a].astype(float))
            if found is not None:
                j[~np.isin(t[a], found)] = np.nan  # no result of the model in this frame: no 3D either (the lifting only bridges it for its neighbours)
            F_.append(t[a])
            J_.append(j)
    if not F_:
        return np.zeros(0, np.int32), np.zeros((0, 17, 3), np.float32)
    f, i = np.unique(np.concatenate(F_), return_index=True)
    return f.astype(np.int32), np.concatenate(J_)[i].astype(np.float32)


if __name__ == "__main__":
    S = pd.read_parquet(W + "rnle.parquet", columns=["s", "cam", "file", "start", "end"])
    if os.environ.get("VIEWS"):  # tier S (set KPOUT=kp_s and KP3D=kp3d_s)
        from od_video import tier_s_lifts, dense_frames, DENSE, MERGE, STEP

        S = tier_s_lifts()
    n = 0
    for (s, c, f), g in S.groupby(["s", "cam", "file"]):
        b = f"{c}_s{s}_{f}.npz"
        if not os.path.exists(IN + b) or (os.path.exists(OUT + b) and not (DENSE and MERGE)):
            continue
        z = np.load(IN + b)
        fr = z["frame"]
        own = z["own"]
        D = {}
        if DENSE:  # whole lifts on the grid; with MERGE the stored frames stay as they are
            old = None
            if os.path.exists(OUT + b):
                with np.load(OUT + b) as q:
                    i = np.unique(q["frame"], return_index=True)[1]
                    old = {k: q[k][i] for k in q.files if k in ("frame", "op", "hr", "vp")}
            for m in [k for k in ("op", "hr", "vp") if k in z.files]:
                D["frame"], D[m] = dense(fr, z[m][..., :2].astype(float), g, old and (old["frame"], old[m]), STEP, lambda k, x, y: k >= (y - x + 2 * PAD) / 6 * 0.6)
            if old is not None and len(D["frame"]) == len(old["frame"]):
                continue
            np.savez_compressed(OUT + b + ".tmp.npz", **D)
            os.replace(OUT + b + ".tmp.npz", OUT + b)
            n += 1
            continue
        A = []
        for x, y in zip(g.start, g.end):
            a = (fr >= x - PAD) & (fr <= y + PAD) & (DENSE | ~own)  # DENSE: the frames inside the lift come from the NLF run
            if a.sum() < (y - x + 2 * PAD) / 6 * 0.6:
                continue  # no context frames: this lift is not in the comparison
            A.append((x, y))
        for m in [k for k in ("op", "hr", "vp") if k in z.files]:
            keep = np.ones(len(fr), bool)
            if SKIP > 1:
                keep = own | ((fr // 6) % SKIP == 0)
            uv = z[m][keep][..., :2].astype(float)
            F = fr[keep]
            w = [np.unique([x, x + 6, x + 12, y - 12, y - 6, y] + (dense_frames(x - 1, y - 1) if DENSE else [])) for x, y in A]
            if w:
                D[m] = np.concatenate([lift(F, uv, t.astype(float)) for t in w]).astype(np.float32)
                D["frame"] = np.concatenate(w)
                D["lift"] = np.concatenate([np.full(len(t), i) for i, t in enumerate(w)])
                D["start"] = np.array([a[0] for a in A])
        if D:
            np.savez_compressed(OUT + b + ".tmp.npz", **D)
            os.replace(OUT + b + ".tmp.npz", OUT + b)
            n += 1
    print("videos", n)
