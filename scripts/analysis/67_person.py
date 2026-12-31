"""Fixes which person is followed in every video of the NLF run (see person.py). Run it after every NLF run and before the other
models: 17_nlf_od.py -> 67_person.py -> 19, 36, 58 -> 37, 59 -> 60_export_v2.py.     Usage: 67_person.py [suffix, default _dense]"""
import glob
import os
import sys

import numpy as np
from paths import WORK as W
from person import slots

suffix = sys.argv[1] if len(sys.argv) > 1 else "_dense"
n = new = 0
for f in sorted(glob.glob(f"{W}nlf_od{suffix}/c*.npz")):
    if ".tmp" in f:
        continue
    with np.load(f) as z:
        fr, bx = z["frame"], z["box"]
    p = f"{W}person{suffix}/{os.path.basename(f)}"
    had = len(np.load(p)["frame"]) if os.path.exists(p) else 0
    s = slots(f"{W}person{suffix}", os.path.basename(f), fr, bx)
    n += len(fr)
    new += len(np.load(p)["frame"]) - had
print("videos", len(glob.glob(f"{W}person{suffix}/c*.npz")), "frames", n, "newly decided", new)
