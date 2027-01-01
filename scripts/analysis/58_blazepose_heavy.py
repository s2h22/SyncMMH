"""BlazePose again with the heaviest model (MediaPipe pose_landmarker_heavy), all 33 landmarks kept. The released
BlazePose files hold 22 landmarks: the head was dropped when they were made. Each frame is the undistorted image cut to
the person that NLF found (17_nlf_od.py with DENSE=1), so every model sees the same person at the same frames.
-> work/bp_heavy/<cam>_s<s>_<video>.npz: frame, kp (n, 33, 5: x, y in pixels of the undistorted image, relative
depth, visibility, presence), world (n, 33, 3: metres, origin between the hips). NaN where no person was found.
Usage: 58_blazepose_heavy.py [LIMIT]   (environment with mediapipe, av, opencv; needs the videos; NP processes)"""

import os, sys, glob, time
import person
import numpy as np, av, cv2
from multiprocessing import Pool

W = os.path.join(os.environ.get("SYNCMMH_WORK", "work"), "")
RAW = os.path.join(os.environ.get("SYNCMMH_RAW", "raw"), "")
IN, OUT = W + "nlf_od_dense/", W + "bp_heavy/"
MERGE = bool(os.environ.get("MERGE"))  # a stored result is kept and only the frames it lacks are computed
FOLLOW = os.environ.get("FOLLOW")  # a file that exists while the run that writes the input is going on: wait for its results
CONTEXT = bool(os.environ.get("CONTEXT"))  # second pass: also the frames around each lift that 36_kp_models.py used (work/kp_dense),
if CONTEXT:  # which VideoPose3D needs; frames of the first pass are copied -> work/bp_heavy_ctx
    IN, OUT, FIRST = W + "kp_dense/", W + "bp_heavy_ctx/", OUT
MODEL = os.environ.get("BLAZEPOSE", W + "models/mp/pose_landmarker_heavy.task")
G = np.load(W + "superview.npy")  # lens: f, cx, cy, k1, k2, and the SuperView stretch (three terms)
F, SIDE = 620.0, 384


def source(px):
    """pixels of the undistorted image (...,2) -> pixels of the video frame"""
    X, Y = (px[..., 0] - 960) / F, (px[..., 1] - 540) / F
    r = np.sqrt(X * X + Y * Y) + 1e-9
    a = np.arctan(r)
    d = G[0] * a * (1 + G[3] * a**2 + G[4] * a**4) / r
    u = X * d
    v = (u / 960) ** 2
    return np.stack([u * G[5] * (1 + G[6] * v + G[7] * v * v) + G[1], Y * d + G[2]], -1).astype(np.float32)


def one(n):
    import mediapipe as mp
    from mediapipe.tasks.python import vision, BaseOptions

    try:
        z = np.load(IN + n)
        old = {}
        if CONTEXT:
            b = z["box"].astype(float)
            fr, box = z["frame"], {int(f): [x[0], x[1], x[2] - x[0], x[3] - x[1]] for f, x in zip(z["frame"], b) if np.isfinite(x[0])}
        else:
            fr = z["frame"]
            box = {int(f): [b[0], b[1], b[2] - b[0], b[3] - b[1]] for f, b in zip(*person.boxes(W + "person_dense", n, fr, z["box"]))}
        for p in ([FIRST + n] if CONTEXT else []) + ([OUT + n] if MERGE else []):
            if os.path.exists(p):
                with np.load(p) as q:
                    old.update({int(f): (k, w) for f, k, w in zip(q["frame"], q["kp"], q["world"])})
        cam, video = n.split("_")[0], n[:-4].split("_")[-1]
        det = vision.PoseLandmarker.create_from_options(vision.PoseLandmarkerOptions(base_options=BaseOptions(model_asset_path=MODEL), running_mode=vision.RunningMode.IMAGE, num_poses=1))
        K, Wd = np.full((len(fr), 33, 5), np.nan, np.float32), np.full((len(fr), 33, 3), np.nan, np.float32)
        want = {int(f): i for i, f in enumerate(fr) if int(f) not in old}
        for f, i in ((int(f), i) for i, f in enumerate(fr)):
            if f in old:
                K[i], Wd[i] = old[f]
        todo = sorted(want)
        g = (np.stack(np.meshgrid(np.arange(SIDE), np.arange(SIDE)), -1) + 0.5) / SIDE - 0.5

        def one_frame(f, k):
            i = want.get(k)
            if i is None or k not in box:
                return
            x, y, w, h = box[k]
            c, s = np.array([x + w / 2, y + h / 2]), 1.4 * max(w, h, 120)
            m = source(c + g * s)
            img = cv2.remap(f.to_ndarray(format="rgb24"), m[..., 0], m[..., 1], cv2.INTER_LINEAR)
            r = det.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(img)))
            if r.pose_landmarks:
                L = np.array([[p.x, p.y, p.z, p.visibility, p.presence] for p in r.pose_landmarks[0]])
                L[:, :2] = c + (L[:, :2] - 0.5) * s
                L[:, 2] *= s
                K[i] = L
                Wd[i] = [[p.x, p.y, p.z] for p in r.pose_world_landmarks[0]]

        with av.open(f"{RAW}{cam}/{video}.MP4") as v:
            st = v.streams.video[0]
            st.thread_type = "AUTO"
            tb, fps, t0 = float(st.time_base), 60000 / 1001, (st.start_time or 0) * float(st.time_base)
            j = 0
            while j < len(todo):  # jump over long stretches without wanted frames
                v.seek(int((todo[j] / fps + t0) / tb), stream=st, backward=True, any_frame=False)
                for f in v.decode(st):
                    k = round((f.pts * tb - t0) * fps)
                    one_frame(f, k)
                    while j < len(todo) and todo[j] <= k:
                        j += 1
                    if j == len(todo) or todo[j] - k > 120:
                        break
                else:
                    break
        det.close()
        tmp = f"{OUT}tmp_{os.getpid()}.npz"
        np.savez_compressed(tmp, frame=fr.astype(np.int32), kp=K, world=Wd)
        os.replace(tmp, OUT + n)
        return n, len(fr), int(np.isfinite(K[:, 0, 0]).sum())
    except Exception as e:
        return n, repr(e)[:150], 0


def lacks(n):
    """the stored result is missing or has not every frame of the input"""
    if not os.path.exists(OUT + n):
        return True
    with np.load(IN + n) as a, np.load(OUT + n) as b:
        return not np.isin(a["frame"], b["frame"]).all()


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    lim = int(sys.argv[1]) if len(sys.argv) > 1 else 0
    t0, done, n = time.time(), set(), 0
    with Pool(int(os.environ.get("NP", "6"))) as P:
        while True:  # follows the NLF run: takes its files as they appear
            running = os.path.exists(FOLLOW or W + "nlf_dense_running")  # read before the list is made, or the last files could be missed
            J = sorted(os.path.basename(f) for f in glob.glob(IN + "c*.npz"))
            J = [j for j in J if j not in done and (lacks(j) if MERGE else not os.path.exists(OUT + j))]
            if lim:
                J = J[: lim - len(done)]
            if not J:
                if lim or os.environ.get("ONCE") or not running or (CONTEXT and not FOLLOW):
                    break
                time.sleep(60)
                continue
            for name, frames, found in P.imap_unordered(one, J):
                done.add(name)
                if isinstance(frames, str):
                    print("failed", name, frames, flush=True)
                    continue
                n += frames
                if len(done) % 10 == 0 or lim:
                    print(len(done), "videos", n, "frames, %.1f fps, person found in %d of %d" % (n / (time.time() - t0), found, frames), flush=True)
    print("done", len(done), flush=True)
