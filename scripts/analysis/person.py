"""The person followed in a video. The NLF run keeps up to three people per frame; which of them is followed is decided once and
stored in work/person<suffix>/<video>.npz (frame, slot). Frames added later (more frames per second, more camera views) take the
person nearest to the stored choice, so the choice made for earlier frames never changes. Needs numpy only."""
import os

import numpy as np


def assign(fr, bx, frame0=None, slot0=None):
    """slot = index of the followed person's box in every frame (-1: nobody). fr: frame numbers; bx: (n, people, 4+) boxes x, y, w, h.
    A frame with a stored choice (frame0, slot0) keeps it. Any other frame takes the box nearest to the person in the nearest frame
    that has a choice already (the earlier frame if two are equally near); without any, the first box, which is the largest."""
    stored = dict(zip(frame0.tolist(), slot0.tolist())) if frame0 is not None else {}
    order = np.argsort(fr, kind="stable")
    centre = lambda i, j: bx[i, j, :2] + bx[i, j, 2:4] / 2
    ahead = [(int(fr[i]), centre(i, stored[int(fr[i])])) for i in order if stored.get(int(fr[i]), -1) >= 0]  # stored choices, in time order
    slot, last, a = np.full(len(fr), -1), None, 0
    for i in order:
        f = int(fr[i])
        while a < len(ahead) and ahead[a][0] <= f:
            a += 1
        if f in stored:
            slot[i] = stored[f]
        else:
            q = np.where(np.isfinite(bx[i, :, 0]))[0]
            if not len(q):
                continue
            ref = last
            if a < len(ahead) and (last is None or ahead[a][0] - f < f - last[0]):
                ref = ahead[a]
            c = bx[i, q, :2] + bx[i, q, 2:4] / 2
            slot[i] = q[0 if ref is None else int(np.argmin(np.linalg.norm(c - ref[1], axis=1)))]
        if slot[i] >= 0:
            last = (f, centre(i, slot[i]))
    return slot


def slots(folder, name, fr, bx):
    """the stored choice for the frames fr of one video; frames without one are decided now and added to the file"""
    path, f0, s0 = os.path.join(folder, name), None, None
    if os.path.exists(path):
        with np.load(path) as z:
            f0, s0 = z["frame"], z["slot"]
    slot = assign(fr, bx, f0, s0)
    if f0 is None or not np.isin(fr, f0).all():
        os.makedirs(folder, exist_ok=True)
        f, i = np.unique(np.concatenate([fr, f0]) if f0 is not None else fr, return_index=True)
        tmp = f"{path}.{os.getpid()}.tmp.npz"
        np.savez_compressed(tmp, frame=f.astype(np.int32), slot=(np.concatenate([slot, s0]) if f0 is not None else slot)[i].astype(np.int8))
        os.replace(tmp, path)
    return slot


def boxes(folder, name, fr, bx):
    """(frames with a person, boxes x0, y0, x1, y1 of the followed person)"""
    s = slots(folder, name, fr, bx)
    ok = s >= 0
    b = bx[np.where(ok)[0], s[ok], :4].astype(float)
    return fr[ok], np.c_[b[:, :2], b[:, :2] + b[:, 2:4]]
