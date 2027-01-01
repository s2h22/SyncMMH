"""2D keypoints (COCO-17) of OpenPose, HRNet-W48 and ViTPose for the lifts with verified sync. -> work/kp/<cam>_s<s>_<file>.npz
Every model gets the same person and the same pinhole image as NLF and SAM 3D Body. Frames: the ones NLF used at the origin and destination of
every lift, plus every 6th frame (10 Hz) around the lifts that enter the comparison, which the temporal model VideoPose3D needs (37_lift3d.py).
Coordinates are pixels of the pinhole image (F=620, centre 960, 540). Resumable. LIMIT=n for a pilot."""

from av.codec.hwaccel import HWAccel
import sys, os, time, threading, queue, numpy as np, pandas as pd, av, torch, torch.nn.functional as TF
from synclib import W, GLENS, SV
from paths import RAW, MODELS as K, THIRD_PARTY as H
from od_video import superview as src, TIER_S, SUFFIX, MERGE, tier_s_lifts
import person

OUT = W + os.environ.get("KPOUT", "kp") + "/"
os.makedirs(OUT, exist_ok=True)
F = 620.0
ND = int(os.environ.get("ND", "8"))
LIMIT = int(os.environ.get("LIMIT", "0"))
STEP = int(os.environ.get("STEP", "6"))
PAD = 146
BATCH = int(os.environ.get("BATCH", "32"))  # frames per batch; smaller needs less GPU memory
MODELS = os.environ.get("MODELS", "op,hr,vp").split(",")
torch.backends.cudnn.benchmark = True


# ---- models: crop size (w,h), share of the crop, heatmap -> COCO-17
def load(m):
    if m == "hr":
        import yaml

        sys.path.insert(0, H + "hrnet")
        import pose_hrnet

        class D(dict):
            __getattr__ = dict.__getitem__

        w = lambda o: D({k: w(v) for k, v in o.items()}) if isinstance(o, dict) else o
        c = w(yaml.safe_load(open(H + "hrnet/w48.yaml")))
        n = pose_hrnet.PoseHighResolutionNet(c)
        s = torch.load(K + "hrnet_w48_384.pth", map_location="cpu", weights_only=True)["state_dict"]
        s = {k.replace("backbone.", "").replace("keypoint_head.", ""): v for k, v in s.items()}
        n.load_state_dict(s, strict=True)
        return n
    if m == "op":
        sys.path.insert(0, H + "pytorch-openpose")
        import importlib

        M = importlib.import_module("model").bodypose_model()
        s = torch.load(K + "openpose_coco.pth", map_location="cpu", weights_only=True)
        M.load_state_dict({k: s[".".join(k.split(".")[1:])] for k in M.state_dict()}, strict=True)
        return M
    from transformers import VitPoseForPoseEstimation

    return VitPoseForPoseEstimation.from_pretrained(
        os.environ.get("VP", "usyd-community/vitpose-plus-huge"), torch_dtype=torch.float16
    )


SIZE = dict(hr=(288, 384), op=(368, 368), vp=(192, 256), v0=(192, 256))
OP17 = [0, 15, 14, 17, 16, 5, 2, 6, 3, 7, 4, 11, 8, 12, 9, 13, 10]
MEAN = torch.tensor([0.485, 0.456, 0.406]).cuda().view(1, 3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225]).cuda().view(1, 3, 1, 1)


def frame_of(m, b):
    """centre and size (pinhole pixels) of the crop for person boxes xyxy"""
    c = (b[:, :2] + b[:, 2:]) / 2
    w, h = (b[:, 2:] - b[:, :2]).unbind(1)
    W_, H_ = SIZE[m]
    if m == "op":
        s = torch.maximum(w, h) / 0.6
        return c, torch.stack([s, s], 1)  # person height 0.6 of the 368-pixel box, as in training
    a = W_ / H_
    h2 = torch.maximum(h, w / a)
    return c, torch.stack([h2 * a, h2], 1) * 1.25


def crop(I, which, m, c, s):
    W_, H_ = SIZE[m]
    q = 2
    y, x = torch.meshgrid(
        (torch.arange(H_ * q).cuda() + 0.5) / q - 0.5, (torch.arange(W_ * q).cuda() + 0.5) / q - 0.5, indexing="ij"
    )
    g = torch.stack([x, y], -1)[None]
    den = torch.tensor([W_ - 1.0, H_ - 1.0]) if m in ("vp", "v0") else torch.tensor([float(W_), H_])
    P = c[:, None, None] + (g / den.cuda() - 0.5) * s[:, None, None]
    return TF.avg_pool2d(
        TF.grid_sample(I[which], src(P).float(), align_corners=False), q
    )  # sampled twice as fine, then averaged: no aliasing


def decode(hm):
    """peak of every heatmap with a quadratic sub-pixel step"""
    n, k, h, w = hm.shape
    v, i = hm.flatten(2).max(2)
    x, y = i % w, i // w
    g = (
        lambda dx, dy: hm.flatten(2)
        .gather(2, ((y + dy).clamp(0, h - 1) * w + (x + dx).clamp(0, w - 1))[..., None])[..., 0]
        .clamp(min=1e-6)
        .log()
    )
    o = g(0, 0)
    f = lambda a, b: ((a - b) / (2 * (a + b - 2 * o)).clamp(max=-1e-3)).clamp(-0.5, 0.5)
    return torch.stack([x + f(g(-1, 0), g(1, 0)), y + f(g(0, -1), g(0, 1))], -1), v


@torch.inference_mode()
def run(m, I, which, b):
    c, s = frame_of(m, b)
    z = crop(I, which, m, c, s)
    W_, H_ = SIZE[m]
    with torch.autocast("cuda", torch.float16):
        if m == "op":
            hm = NET[m](z.flip(1) / 256 - 0.5)[1][:, OP17]
        elif m == "hr":
            hm = NET[m]((z / 255 - MEAN) / STD)
        else:
            z = ((z / 255 - MEAN) / STD).half()
            kw = (
                dict(dataset_index=torch.zeros(len(z), dtype=torch.long).cuda())
                if getattr(NET[m].config.backbone_config, "num_experts", 1) > 1
                else {}
            )
            hm = NET[m](z, **kw).heatmaps
    p, v = decode(hm.float())
    h, w = hm.shape[-2:]
    if m == "op":
        p = (p + 0.5) * 8 - 0.5
    elif m == "hr":
        p = p * 4
    else:
        p = p * torch.tensor([(W_ - 1) / (w - 1), (H_ - 1) / (h - 1)]).cuda()
    den = torch.tensor([W_ - 1.0, H_ - 1.0] if m in ("vp", "v0") else [float(W_), H_]).cuda()
    return torch.cat([c[:, None] + (p / den - 0.5) * s[:, None], v[..., None]], -1)


def jobs():
    S = pd.read_parquet(W + "rnle.parquet")
    Q = pd.read_parquet(W + "kinematics.parquet")
    one = [
        f"{m}_{v}"
        for m in ("ref", "bp", "nlf", "sam")
        for v in ("trunk", "shoulder", "elbow", "knee", "height", "reach")
    ]
    key = ["s", "cam", "file", "start", "end"]
    a = Q[Q[one].notna().all(axis=1)][key].drop_duplicates()
    rn = S[S[[f"{m}_{v}{t}" for m in ("ref", "bp", "nlf", "sam") for v in "HVA" for t in "od"]].notna().all(axis=1)][
        key
    ].drop_duplicates()
    need = set(map(tuple, pd.concat([a, rn]).drop_duplicates().to_numpy().tolist()))
    if TIER_S:  # every lift of tier S (set KPOUT=kp_s)
        S = tier_s_lifts()
        need = set(map(tuple, S[key].to_numpy().tolist()))
    J = []
    for (s, c, f), g in S.groupby(["s", "cam", "file"]):
        n = W + f"nlf_od{SUFFIX}/{c}_s{s}_{f}.npz"
        out = OUT + os.path.basename(n)
        if (os.path.exists(out) and not MERGE) or not os.path.exists(n):
            continue
        z = np.load(n)
        fr = z["frame"]
        bx = z["box"]
        k = set(fr.tolist())
        for x, y in zip(g.start, g.end):
            if (s, c, f, x, y) in need:
                k |= set(range(max(0, (x - PAD) // STEP * STEP), y + PAD + STEP, STEP))
        if os.path.exists(out):  # MERGE: only the frames that the stored result lacks
            with np.load(out) as q:
                if {"op", "hr", "vp"} & set(q.files) != set(MODELS):
                    sys.exit(f"{out} holds other models than MODELS: a merge needs the same ones")
                k -= set(q["frame"].tolist())
            if not k:
                continue
        J.append((out, f"{RAW}{c}/{f}.MP4", np.array(sorted(k)), person.boxes(W + "person" + SUFFIX, os.path.basename(n), fr, bx) if SUFFIX else track(fr, bx)))
    np.random.default_rng(1).shuffle(J)
    return J[:LIMIT] if LIMIT else J


def track(fr, bx):
    """one person per video: start from the largest box, then the box nearest to the last one; boxes xyxy"""
    B = np.full((len(fr), 4), np.nan)
    last = None
    for i in range(len(fr)):
        q = bx[i][np.isfinite(bx[i, :, 0])]
        if not len(q):
            continue
        c = q[:, :2] + q[:, 2:4] / 2
        j = 0 if last is None else int(np.argmin(np.linalg.norm(c - last, axis=1)))
        last = c[j]
        B[i] = [*q[j, :2], *(q[j, :2] + q[j, 2:4])]
    ok = np.isfinite(B[:, 0])
    return fr[ok], B[ok]


def dec():
    while True:
        try:
            out, p, k, _ = JQ.get_nowait()
        except queue.Empty:
            Q.put(None)
            return
        try:
            buf = []
            ids = []
            with av.open(p, hwaccel=HWAccel("cuda", allow_software_fallback=True) if HW else None) as c:
                st = c.streams.video[0]
                if not HW:
                    st.thread_type = "SLICE"
                    st.codec_context.thread_count = 2
                tb = float(st.time_base)
                fps = 60000 / 1001
                t0 = (st.start_time or 0) * tb
                w = k.tolist()
                i = 0
                last = -(10**9)
                while i < len(w):
                    if w[i] - last > 45 or last < 0:
                        c.seek(int((w[i] / fps + t0) / tb), stream=st, backward=True, any_frame=False)
                    for fr in c.decode(st):
                        n_ = round((fr.pts * tb - t0) * fps)
                        last = n_
                        if n_ >= w[i]:
                            buf.append(fr.to_ndarray(format="rgb24"))
                            ids.append(n_)
                            i += 1
                            while i < len(w) and w[i] <= n_:
                                i += 1
                            if len(buf) == BATCH:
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


if __name__ == "__main__":
    HW = os.environ.get("HW", "1") == "1"
    JJ = jobs()
    print("videos", len(JJ), "frames", sum(len(j[2]) for j in JJ), flush=True)
    BOX = {j[0]: j[3] for j in JJ}
    NET = {m: load(m).cuda().eval() for m in MODELS}
    [NET[m].to(memory_format=torch.channels_last) for m in NET if m != "vp"]
    from transformers import VitPoseForPoseEstimation

    NET["v0"] = (
        VitPoseForPoseEstimation.from_pretrained("usyd-community/vitpose-base-simple", torch_dtype=torch.float16)
        .cuda()
        .eval()
    )
    Q = queue.Queue(maxsize=2 * ND)
    JQ = queue.Queue()
    [JQ.put(j) for j in JJ]
    [threading.Thread(target=dec, daemon=True).start() for _ in range(ND)]
    A = {}
    done = n = nv = 0
    t0 = time.time()
    T = {m: 0.0 for m in NET}
    while done < ND:
        q = Q.get()
        if q is None:
            done += 1
            continue
        out, B, ids, end = q
        R = A.setdefault(out, [])
        if B is not None:
            fr, bx = BOX[out]
            I = torch.from_numpy(B).cuda().permute(0, 3, 1, 2).float()
            w = torch.arange(len(ids)).cuda()
            ids = np.array(ids)
            b = np.stack([np.interp(ids, fr, bx[:, j]) for j in range(4)], 1)
            own = np.isin(ids, fr)
            wh = b[:, 2:] - b[:, :2]
            b0 = np.c_[b[:, :2] - 0.1 * wh, b[:, 2:] + 0.1 * wh]
            t = time.time()
            u = run(
                "v0", I, w, torch.from_numpy(np.where(own[:, None], b, b0)).float().cuda()
            )  # box between the NLF frames: interpolated, then refined with a small model
            v = u[..., 2] > 0.3
            lo = torch.where(v[..., None], u[..., :2], 1e9).amin(1)
            hi = torch.where(v[..., None], u[..., :2], -1e9).amax(1)
            m_ = 0.08 * (hi - lo).amax(1, keepdim=True)
            r = torch.cat([lo - m_, hi + m_], 1)
            use = torch.from_numpy(~own).cuda() & (v.sum(1) >= 8)
            bb = torch.where(use[:, None], r, torch.from_numpy(b).float().cuda())
            torch.cuda.synchronize()
            T["v0"] += time.time() - t
            rec = {"frame": ids, "box": bb.cpu().numpy(), "own": own}
            for m in MODELS:
                t = time.time()
                rec[m] = run(m, I, w, bb).cpu().numpy().astype(np.float32)
                T[m] += time.time() - t
            R.append(rec)
            n += len(ids)
        if end is True and R:
            t = out + ".tmp.npz"
            d = {k: np.concatenate([r[k] for r in R]) for k in R[0]}
            if MERGE and os.path.exists(out):  # stored frames stay as they are
                with np.load(out) as q:
                    new = ~np.isin(d["frame"], q["frame"])
                    d = {k: np.concatenate([q[k], v[new]]) for k, v in d.items()}
                i_ = np.argsort(d["frame"], kind="stable")
                d = {k: v[i_] for k, v in d.items()}
            np.savez_compressed(t, **d)
            os.replace(t, out)
            nv += 1
            if nv % 5 == 1:
                print(
                    nv,
                    "videos",
                    n,
                    "frames %.0f fps" % (n / (time.time() - t0)),
                    {k: round(n / max(v, 1e-9)) for k, v in T.items()},
                    flush=True,
                )
        if end:
            A.pop(out, None)
    print(
        "DONE",
        nv,
        n,
        "%.0f s" % (time.time() - t0),
        {k: round(n / max(v, 1e-9)) for k, v in T.items()},
        "peak GB %.1f" % (torch.cuda.max_memory_allocated() / 1e9),
    )
