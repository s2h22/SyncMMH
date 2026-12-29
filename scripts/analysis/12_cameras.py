"""Camera position of every participant, camera and view with the fixed SuperView lens (walking, human labels)."""

import pickle
import importlib
import numpy as np
import pandas as pd
from concurrent.futures import ProcessPoolExecutor
from synclib import *

L8 = importlib.import_module("08_lens")
if __name__ == "__main__":
    _, CS = pickle.load(open(W + "cams_radial.pkl", "rb"))
    e = {k: np.median([r[7] for r in v[1]]) for k, v in CS.items()}
    good = [k for k in CS if e[k] < 11]
    J = [
        (
            (s, c, v),
            GLENS,
            [
                np.r_[GLENS, CS[k][0][5:11]]
                for k in sorted([k for k in good if k[1] == c and k[2] == v], key=lambda k: abs(k[0] - s))
            ],
        )
        for s in range(2, 26)
        for c in ("c1", "c2", "c3", "c4", "c5")
        for v in ("rv", "cv")
    ]
    with ProcessPoolExecutor(18) as P:
        R = dict(P.map(L8.job, J))
    pickle.dump((GLENS, {k: v for k, v in R.items() if v}), open(W + "cams.pkl", "wb"))
    D = pd.DataFrame(sum([v[1] for v in R.values() if v], []), columns=L8.WALK)
    D.to_parquet(W + "sync_walk.parquet")
    g = D.groupby(["s", "cam", "view"]).err.median()
    u = (D.up - D.lo).abs()
    print(
        "setups",
        len(g),
        "err median %.1f p90 %.1f" % (g.median(), g.quantile(0.9)),
        "| upper-lower median %.2f p95 %.2f <=1 %.2f <=3 %.2f"
        % (u.median(), u.quantile(0.95), (u <= 1).mean(), (u <= 3).mean()),
    )
    print("weak", g[g > 10].round(1).to_dict())
    q = [(k[1], k[2], *camera_centre(t[0])) for k, t in R.items() if t and g[k] < 10]
    print(
        pd.DataFrame(q, columns="cam view x y z".split())
        .groupby(["cam", "view"])
        .agg(["median", "std", "size"])
        .round(2)
        .to_string()
    )
