"""Load one recording of SyncMMH and put motion capture and video pose on the same time axis.

from load_recording import Recording
r = Recording("data/sample/s03_push_01.npz")
mocap, pose = r.aligned("c1")   # both (n_frames, 16, 3), same 16 joints, same instants

python load_recording.py data/sample/s03_push_01.npz   prints the contents of a file
"""

import sys
import numpy as np


class Recording:
    def __init__(self, path):
        with np.load(path) as z:
            self.data = {k: z[k] for k in z.files}
        self.markers = self.data["markers"]  # (n_samples, 37, 3), m, 60 Hz
        self.joints = self.data["joints"]  # (n_samples, 16, 3), m, 60 Hz
        self.marker_names, self.joint_names, self.keypoint_names = (
            [str(n) for n in self.data[k]] for k in ("marker_names", "joint_names", "keypoint_names")
        )
        self.cameras = sorted(k[:2] for k in self.data if k.endswith("_mocap_sample"))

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

    def aligned(self, camera, coordinates="world"):
        """motion capture and BlazePose at the instants of the video frames of one camera, for the 16 common joints.
        coordinates: "world" (m, origin at the hips, camera axes) or "image" (x and y from 0 to 1, and relative depth)"""
        name = [{"left_toe": "left_index_toe", "right_toe": "right_index_toe"}.get(n, n) for n in self.joint_names]
        pose = self.data[f"{camera}_{coordinates}"][:, [self.keypoint_names.index(n) for n in name]]
        return self.at(self.data[camera + "_mocap_sample"]), pose


if __name__ == "__main__":
    r = Recording(sys.argv[1])
    print(f"motion capture: {len(r.markers)} samples ({len(r.markers) / 60:.1f} s), cameras: {' '.join(r.cameras)}")
    for c in r.cameras:
        m, p = r.aligned(c)
        full = np.isfinite(m).all((1, 2)).mean()
        print(f"{c}: {len(p)} video frames with pose, all 16 motion capture joints present in {full:.0%} of them")
