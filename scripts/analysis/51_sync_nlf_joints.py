"""NLF 3D joints for views whose camera was fitted with ViTPose keypoints (49_sync_vitpose.py): verified views as a
control, views that pass the checks without a sound estimate, and views that fit but fail the checks. The frames are
those of 48_sync_keypoints.py; SuperView frames are resampled to a pinhole image first. Used by 53_sync_3d.py.
-> work/kp_nlf3d/<cam>_s<s>_<video>.npz: frame, j3 (n, 24, 3: SMPL joints in mm, camera coordinates), kp, unc
Usage: 51_sync_nlf_joints.py   (environment with torch < 2.16; needs the videos)"""

import os, sys, time
import numpy as np, pandas as pd, av, torch, torchvision  # torchvision registers the operators the model file needs
from paths import WORK as W, RAW
from synclib import GLENS, SV

D3 = os.environ.get("MODE", "3d") == "3d"  # MODE=2d: the first trial with image keypoints (30 failed views), not used
OUT = W + ("kp_nlf3d/" if D3 else "kp_nlf/")
os.makedirs(OUT, exist_ok=True)
F = 620.0
SMPL = [18, 19, 20, 21, 4, 5, 7, 8]  # elbows, wrists, knees, ankles (left, right)
COCO = [7, 8, 9, 10, 13, 14, 15, 16]


def targets():
    R = pd.read_pickle(W + "sync_vitpose.pkl")
    X = pd.read_pickle(W + "sync_extended.pkl")
    R = R.merge(X[["mocap", "cam", "tier", "how"]], on=["mocap", "cam"], how="left")
    a = R[R.tier.isna() & (R.err_even < 10) & ~R.accepted].sample(30, random_state=0).assign(group="failed checks")
    b = R[R.tier == "A"].sample(10, random_state=0).assign(group="verified")
    c = R[R.how.fillna("").str.startswith("ViTPose")].sample(10, random_state=0).assign(group="ViTPose and sound")
    T = pd.concat([a, b, c])
    if D3:
        T = pd.concat([R[R.tier.isin(["A", "B"])].assign(group="verified"), R[R.tier.isna() & R.accepted].assign(group="passes the checks, not confirmed"), R[R.tier.isna() & (R.err_even < 10) & ~R.accepted & (R.act != "stand")].assign(group="fits, fails the checks")])
    M = pd.read_parquet(W + "match.parquet").drop_duplicates(["mocap", "cam"])[["mocap", "cam", "file", "subject"]]
    return T.merge(M, on=["mocap", "cam"])


def frames(path, want):
    want = set(int(x) for x in want)
    last = max(want)
    with av.open(path) as v:
        st = v.streams.video[0]
        st.thread_type = "AUTO"
        tb, fps, t0 = float(st.time_base), 60000 / 1001, (st.start_time or 0) * float(st.time_base)
        v.seek(int((min(want) / fps + t0) / tb), stream=st, backward=True, any_frame=False)
        for fr in v.decode(st):
            n = round((fr.pts * tb - t0) * fps)
            if n > last:
                return
            if n in want:
                yield n, fr.to_ndarray(format="rgb24")


if __name__ == "__main__":
    T = targets()
    T.to_pickle(W + ("nlf3d_targets.pkl" if D3 else "nlf_trial_targets.pkl"))
    print(T.groupby(["group", "act"]).size().to_string(), flush=True)
    y, x = torch.meshgrid(torch.arange(1080.0), torch.arange(1920.0), indexing="ij")
    X, Y = (x - 960) / F, (y - 540) / F
    r = torch.sqrt(X * X + Y * Y) + 1e-9
    a = torch.atan(r)
    d = GLENS[0] * a * (1 + GLENS[3] * a**2 + GLENS[4] * a**4) / r
    u = X * d
    v = (u / 960) ** 2
    src = torch.stack([u * SV[0] * (1 + SV[1] * v + SV[2] * v * v) + GLENS[1], Y * d + GLENS[2]], -1).float()  # source pixel of every pinhole pixel
    grid = torch.stack([(src[..., 0] * 2 + 1) / 1920 - 1, (src[..., 1] * 2 + 1) / 1080 - 1], -1)[None].cuda()
    srcmap = src.permute(2, 0, 1)[None].cuda()
    Kt = torch.tensor([[[F, 0, 960], [0, F, 540], [0, 0, 1.0]]]).cuda()
    m = torch.jit.load(W + "models/nlf_l_multi_0.3.2.patch6.torchscript").cuda().eval()
    t0, nf = time.time(), 0
    with torch.inference_mode():
        for k, t in enumerate(T.itertuples(), 1):
            out = f"{OUT}{t.cam}_s{t.subject}_{t.file}.npz"
            if os.path.exists(out):
                continue
            z = np.load(f"{W}kp_sync/{t.cam}_s{t.subject}_{t.file}.npz")
            vit = dict(zip(z["frame"].tolist(), z["kp"]))
            fr, K, U, J3 = [], [], [], []
            buf, ids = [], []

            def run():
                I = torch.from_numpy(np.stack(buf)).cuda().permute(0, 3, 1, 2).float()
                I = torch.nn.functional.grid_sample(I, grid.expand(len(I), -1, -1, -1), align_corners=False).round().clamp(0, 255).byte()
                o = m.detect_smpl_batched(I, intrinsic_matrix=Kt)
                for j, n in enumerate(ids):
                    kp, un, j3 = np.full((17, 3), np.nan, np.float32), np.full(17, np.nan, np.float32), np.full((24, 3), np.nan, np.float32)
                    J = o["joints3d"][j]
                    if len(J):
                        p = J[:, :, :2] / J[:, :, 2:].clamp(min=1) * F + torch.tensor([960.0, 540.0]).cuda()  # pinhole pixels
                        g = torch.stack([(p[..., 0] * 2 + 1) / 1920 - 1, (p[..., 1] * 2 + 1) / 1080 - 1], -1)
                        q = torch.nn.functional.grid_sample(srcmap.expand(len(p), -1, -1, -1), g[:, :, None], align_corners=False, padding_mode="border")[..., 0].permute(0, 2, 1)
                        q[(g.abs() > 1).any(-1)] = float("nan")
                        q = q.cpu().numpy()
                        w = vit[n]  # the person followed by 48_sync_keypoints.py: the detection nearest to its keypoints
                        c = np.average(w[:, :2], axis=0, weights=w[:, 2] + 1e-6)
                        i = int(np.argmin(np.linalg.norm(np.nanmean(q, 1) - c, axis=1)))
                        kp[COCO, :2], kp[COCO, 2] = q[i, SMPL], 1
                        j3 = J[i].cpu().numpy()
                        if "joint_uncertainties" in o:
                            un[COCO] = o["joint_uncertainties"][j][i, SMPL].cpu().numpy()
                    fr.append(n), K.append(kp), U.append(un), J3.append(j3)

            for n, img in frames(f"{RAW}{t.cam}/{t.file}.MP4", z["frame"]):
                buf.append(img), ids.append(n)
                if len(buf) == 8:
                    run()
                    buf, ids = [], []
            if buf:
                run()
            nf += len(fr)
            tmp = OUT + "tmp.npz"
            np.savez_compressed(tmp, frame=np.array(fr, np.int32), kp=np.stack(K), unc=np.stack(U), j3=np.stack(J3))
            os.replace(tmp, out)
            print(k, "of", len(T), t.group, t.act, len(fr), "frames, %.1f fps" % (nf / (time.time() - t0)), flush=True)
    print("done", flush=True)
