"""Load one recording of SyncMMH: motion capture and the pose of any model on the same time axis.

from load_recording import Recording
r = Recording("data", "s03_lift_01")           # folder with metadata.xlsx, mocap/ and pose/
mocap, pose, names = r.aligned("vitpose", "c1")            # 12 common joints, 3D, camera axes, m
mocap, pose, names = r.aligned("vitpose", "c1", "2d")      # the same in pixels of the undistorted image

python load_recording.py data s03_lift_01      prints what the recording holds
"""

import os
import warnings
import sys
import numpy as np

MODELS = ["blazepose", "openpose", "hrnet", "vitpose", "nlf", "sam3d_body"]
COMMON = [f"{side}_{j}" for j in ("shoulder", "elbow", "wrist", "hip", "knee", "ankle") for side in ("left", "right")]
F, CENTER = 620.0, np.array([960.0, 540.0])  # undistorted image: focal length and principal point, pixels


def _rotation(v):
    """rotation matrix of a rotation vector"""
    a = np.linalg.norm(v)
    if a < 1e-12:
        return np.eye(3)
    k = v / a
    K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return np.eye(3) + np.sin(a) * K + (1 - np.cos(a)) * K @ K


class Recording:
    def __init__(self, root, name):
        self.root, self.name = root, name
        with np.load(os.path.join(root, "mocap", name[:3], name + ".npz")) as z:
            self.data = {k: z[k] for k in z.files}
        self.markers = self.data["markers"]  # (n_samples, 37, 3), m, 60 Hz, Y up
        self.joints = self.data["joints"]  # (n_samples, 16, 3)
        self.marker_names = [str(n) for n in self.data["marker_names"]]
        self.joint_names = [str(n) for n in self.data["joint_names"]]
        self.cameras = sorted(k[:2] for k in self.data if k.endswith("_camera"))

    def at(self, sample, what="joints"):
        """motion capture at fractional sample numbers, interpolated linearly; NaN where a neighbor is missing"""
        x = self.data[what]
        sample = np.asarray(sample, float)
        i = np.floor(sample).astype(int)
        ok = (i >= 0) & (i + 1 < len(x))
        w = (sample - i)[ok, None, None]
        out = np.full((len(sample), *x.shape[1:]), np.nan)
        out[ok] = (1 - w) * x[i[ok]] + w * x[i[ok] + 1]
        return out

    def in_camera(self, points, camera):
        """laboratory coordinates (..., 3) -> axes of the camera: x right, y down, z forward, m"""
        c = self.data[camera + "_camera"]
        return points @ _rotation(c[5:8]).T + c[8:11]

    def project(self, points, camera):
        """laboratory coordinates (..., 3) -> pixels of the undistorted image, the coordinates of all 2D files"""
        q = self.in_camera(points, camera)
        return q[..., :2] / q[..., 2:] * F + CENTER

    def pose(self, model, camera, kind="3d"):
        """one model in one camera: dict with frame, mocap_sample, names and keypoints (2d) or joints (3d); None if absent"""
        f = os.path.join(self.root, "pose", model, kind, self.name[:3], self.name + ".npz")
        if not os.path.exists(f):
            return None
        with np.load(f) as z:
            if camera + "_frame" not in z:
                return None
            d = {k[3:]: z[k] for k in z.files if k.startswith(camera + "_")}
            d["names"] = [str(n) for n in z["keypoint_names" if kind == "2d" else "joint_names"]]
        return d

    def aligned(self, model, camera, kind="3d"):
        """motion capture and one model at the same instants for the 12 joints in COMMON.
        3d: both (n, 12, 3) in camera axes with the mean of the joints removed, since models place the body differently.
        2d: both (n, 12, 2) in pixels of the undistorted image."""
        p = self.pose(model, camera, kind)
        if p is None:
            raise FileNotFoundError(f"{model} {kind} is not available for {self.name} {camera}")
        ref = self.at(p["mocap_sample"])[:, [self.joint_names.index(n) for n in COMMON]]
        k = [p["names"].index(n) for n in COMMON]
        if kind == "2d":
            return self.project(ref, camera), p["keypoints"][:, k, :2], COMMON
        ref, est = self.in_camera(ref, camera), p["joints"][:, k].astype(float)
        both = np.isfinite(ref[..., :1]) & np.isfinite(est[..., :1])  # hidden markers: center on the joints both have
        ref, est = np.where(both, ref, np.nan), np.where(both, est, np.nan)
        with np.errstate(invalid="ignore"), warnings.catch_warnings():
            warnings.simplefilter("ignore")
            return ref - np.nanmean(ref, 1, keepdims=True), est - np.nanmean(est, 1, keepdims=True), COMMON


if __name__ == "__main__":
    r = Recording(*sys.argv[1:3])
    print(f"{r.name}: motion capture {len(r.markers)} samples ({len(r.markers) / 60:.1f} s), cameras with a fit: {' '.join(r.cameras)}")
    for c in r.cameras:
        for m in MODELS:
            for kind in ("2d", "3d"):
                p = r.pose(m, c, kind)
                if p is None:
                    continue
                n = int(np.isfinite(p["keypoints" if kind == "2d" else "joints"][..., 0]).any(1).sum())
                if not n:
                    continue
                a, b, _ = r.aligned(m, c, kind)
                e = np.nanmedian(np.linalg.norm(a - b, axis=-1))
                print(f"{c} {m:10s} {kind}: {n:5d} frames, median distance to motion capture " + (f"{e:.0f} px" if kind == "2d" else f"{e * 100:.1f} cm"))
