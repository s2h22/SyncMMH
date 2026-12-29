"""Pack the results of the pose models for release: one file per model and participant, the participant only.
Other people who happen to be in the picture are left out. -> pose_3d/<model>/sNN.npz
Usage: 26_export_pose.py             pack work/nlf_od, work/sam_od, work/kp and work/kp3d
       26_export_pose.py unpack DIR  turn released files in DIR back into these folders for 14_rnle.py"""

import importlib
import os
import sys
import numpy as np
from synclib import *

r14 = importlib.import_module("14_rnle")
FINGER = ("tip", "first_joint", "second_joint", "third_joint")
HAND = [f"{f}_{j}" for f in ("thumb", "index", "middle", "ring", "pinky") for j in FINGER] + ["wrist"]
SMPL = (
    "pelvis left_hip right_hip spine1 left_knee right_knee spine2 left_ankle right_ankle spine3 left_foot right_foot "
    "neck left_collar right_collar head left_shoulder right_shoulder left_elbow right_elbow left_wrist right_wrist "
    "left_hand right_hand"
).split()
MHR70 = (
    "nose left_eye right_eye left_ear right_ear left_shoulder right_shoulder left_elbow right_elbow left_hip right_hip "
    "left_knee right_knee left_ankle right_ankle left_big_toe_tip left_small_toe_tip left_heel right_big_toe_tip "
    "right_small_toe_tip right_heel"
).split()
MHR70 += [f"right_{j}" for j in HAND] + [f"left_{j}" for j in HAND]
MHR70 += (
    "left_olecranon right_olecranon left_cubital_fossa right_cubital_fossa left_acromion right_acromion neck"
).split()
# model: work folder, joint indices used to recognise the participant, units per metre, joint names
MODEL = {"nlf": ("nlf_od", r14.SM, 1000.0, SMPL), "sam3d_body": ("sam_od", r14.S3, 1.0, MHR70)}


def participant(s, c, lifts, folder, ix, scale):
    """frames and joints (metres, camera coordinates) of the participant in one video"""
    od = r14.load_od(f"{W}{folder}/{c['cam']}_s{s}_{c['file']}.npz")
    if od is None:
        return None
    frame, j3 = od
    z = np.load(f"{W}blazepose/{c['cam']}_s{s}_{c['params']}_{c['file']}.npz")
    uv = z["norm"][..., :2] * [1920, 1080]
    th = np.array(c["th"])
    Rm = Rot.from_rotvec(th[5:8])
    out = {}
    clash = 0
    for st, en in lifts:
        for a0, a1 in ((st, st + r14.WIN), (en - r14.WIN, en)):
            ref = r14.image_median(z["frame"], uv, a0, a1)
            for i in np.where((frame >= a0 - 3) & (frame <= a1 + 3))[0]:
                J = j3[i] / scale
                p, g = r14.nearest(J, ix, th, Rm, ref, np.isfinite(j3[i][:, 0, 0]).sum() == 1)
                if g < 200:
                    clash += int(frame[i]) in out and out[int(frame[i])][0] != p
                    out.setdefault(int(frame[i]), (p, J[p]))
    k = sorted(out)
    if not k:
        return None
    return np.array(k, np.int32), np.round(np.stack([out[i][1] for i in k]), 4).astype(np.float32), clash


def pack():
    R = r14.recordings(SUBJECTS)
    for model, (folder, ix, scale, names) in MODEL.items():
        os.makedirs(f"{W}pose_3d/{model}", exist_ok=True)
        total = clash = 0
        for s in SUBJECTS:
            V, up, F, J, I = [], [], [], [], []
            done = set()
            for _, _, C, lifts in (r for r in R if r[0] == s):
                for c in C:
                    if (c["cam"], c["file"]) in done:
                        continue
                    done.add((c["cam"], c["file"]))
                    q = participant(s, c, lifts[c["cam"]], folder, ix, scale)
                    if q is None:
                        continue
                    I.append(np.full(len(q[0]), len(V), np.int32))
                    V.append((c["cam"], c["params"], c["file"]))
                    up.append(Rot.from_rotvec(np.array(c["th"])[5:8]).apply([0, 1.0, 0]))
                    F.append(q[0])
                    J.append(q[1])
                    clash += q[2]
            if not V:
                continue
            V = np.array(V)
            np.savez_compressed(
                f"{W}pose_3d/{model}/s{s:02d}.npz",
                joints=np.concatenate(J),
                frame=np.concatenate(F),
                video_index=np.concatenate(I),
                camera=V[:, 0],
                task_parameters=V[:, 1],
                video=V[:, 2],
                up=np.array(up, np.float32),
                joint_names=np.array(names),
            )
            total += sum(map(len, F))
        print(model, "frames", total, "frames with two candidate people", clash)


COCO = "nose left_eye right_eye left_ear right_ear left_shoulder right_shoulder left_elbow right_elbow left_wrist right_wrist left_hip right_hip left_knee right_knee left_ankle right_ankle".split()
H36M = "pelvis right_hip right_knee right_ankle left_hip left_knee left_ankle spine thorax neck head left_shoulder left_elbow left_wrist right_shoulder right_elbow right_wrist".split()
IMAGE_ONLY = dict(op="openpose", hr="hrnet", vp="vitpose")


def pack_keypoints():
    """image positions at the origin and destination of every lift, and their 3D version from VideoPose3D"""
    R = r14.recordings(SUBJECTS)
    for m, model in IMAGE_ONLY.items():
        os.makedirs(f"{W}pose_3d/{model}", exist_ok=True)
        for s in SUBJECTS:
            V, up, A, B, done = [], [], [], [], set()
            for _, _, C, _ in (r for r in R if r[0] == s):
                for c in C:
                    d = None if (c["cam"], c["file"]) in done else r14.load_kp(f"{c['cam']}_s{s}_{c['file']}.npz")
                    done.add((c["cam"], c["file"]))
                    if not d:
                        continue
                    a, b = d
                    k = a["own"]
                    A.append((np.full(k.sum(), len(V), np.int32), a["frame"][k], a[m][k]))
                    if "start" in b:
                        B.append((np.full(len(b["frame"]), len(V), np.int32), b["frame"], b["start"][b["lift"]], b[m]))
                    V.append((c["cam"], c["params"], c["file"]))
                    up.append(Rot.from_rotvec(np.array(c["th"])[5:8]).apply([0, 1.0, 0]))
            if not V:
                continue
            V = np.array(V)
            i, f, p = (np.concatenate(q) for q in zip(*A))
            i3, f3, t3, q3 = (np.concatenate(q) for q in zip(*B))
            np.savez_compressed(
                f"{W}pose_3d/{model}/s{s:02d}.npz",
                keypoints=np.round(p, 2).astype(np.float32),  # x, y in pixels of the undistorted image, and score
                frame=f.astype(np.int32),
                video_index=i,
                joints=np.round(q3, 4).astype(np.float32),
                joints_frame=f3.astype(np.int32),
                joints_video_index=i3,
                joints_lift_start=t3.astype(np.int32),
                camera=V[:, 0],
                task_parameters=V[:, 1],
                video=V[:, 2],
                up=np.array(up, np.float32),
                keypoint_names=np.array(COCO),
                joint_names=np.array(H36M),
            )


def unpack_keypoints(src):
    for d in ("kp", "kp3d"):
        os.makedirs(W + d, exist_ok=True)
    for s in SUBJECTS:
        Z = {m: np.load(f) for m, n in IMAGE_ONLY.items() if os.path.exists(f := f"{src}/{n}/s{s:02d}.npz")}
        if len(Z) < len(IMAGE_ONLY):
            continue
        z = Z["op"]
        for i, (c, v) in enumerate(zip(z["camera"], z["video"])):
            n = f"{c}_s{s}_{v}.npz"
            k, k3 = z["video_index"] == i, z["joints_video_index"] == i
            np.savez_compressed(
                W + "kp/" + n,
                frame=z["frame"][k],
                own=np.ones(k.sum(), bool),
                **{m: q["keypoints"][k] for m, q in Z.items()},
            )
            if k3.any():
                start, lift = np.unique(z["joints_lift_start"][k3], return_inverse=True)
                np.savez_compressed(
                    W + "kp3d/" + n,
                    frame=z["joints_frame"][k3],
                    start=start,
                    lift=lift,
                    **{m: q["joints"][k3] for m, q in Z.items()},
                )
            else:
                np.savez_compressed(W + "kp3d/" + n, frame=np.zeros(0, int))


def unpack(src):
    for model, (folder, _, scale, names) in MODEL.items():
        os.makedirs(W + folder, exist_ok=True)
        for s in SUBJECTS:
            f = f"{src}/{model}/s{s:02d}.npz"
            if not os.path.exists(f):
                continue
            z = np.load(f)
            for i, (c, v) in enumerate(zip(z["camera"], z["video"])):
                k = z["video_index"] == i
                j3 = np.full((k.sum(), 3, len(names), 3), np.nan, np.float32)
                j3[:, 0] = z["joints"][k] * scale
                np.savez_compressed(f"{W}{folder}/{c}_s{s}_{v}.npz", frame=z["frame"][k].astype(np.int64), j3=j3)


if __name__ == "__main__":
    if sys.argv[1:2] == ["unpack"]:
        unpack(sys.argv[2])
        unpack_keypoints(sys.argv[2])
    else:
        pack_keypoints()
        pack()
