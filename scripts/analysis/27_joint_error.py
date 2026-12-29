"""Joint position error of every method against motion capture, after aligning the hip centres.
Same lift views for all methods; origin and destination averaged; participant bootstrap. -> joint_error.json"""

import json
import numpy as np
import pandas as pd
from synclib import W

METHODS = ("bp", "op", "hr", "vp", "nlf", "sam", "mv")
JOINTS = ("shoulder", "wrist", "ankle")


def main():
    D = pd.read_parquet(W + "rnle.parquet")
    E = {}
    for m in METHODS:
        for j in JOINTS:
            E[m, j] = D[[f"{m}_e_{j}_o", f"{m}_e_{j}_d"]].mean(axis=1, skipna=False)
        E[m, "all"] = sum(E[m, j] for j in JOINTS) / len(JOINTS)
    E = pd.DataFrame(E)
    ok = E.notna().all(axis=1)
    E, s = E[ok], D.s[ok].to_numpy()
    people = np.unique(s)
    rows = {p: np.where(s == p)[0] for p in people}
    rng = np.random.default_rng(0)
    B = []
    for _ in range(500):
        i = np.concatenate([rows[p] for p in rng.choice(people, len(people))])
        B.append(np.median(E.to_numpy()[i], axis=0))
    lo, hi = np.percentile(B, [2.5, 97.5], axis=0)
    out = dict(n=len(E), p=len(people))
    for k, (m, j) in enumerate(E.columns):
        out.setdefault(m, {})[j] = [float(E.iloc[:, k].median()), float(lo[k]), float(hi[k])]
    json.dump(out, open(W + "joint_error.json", "w"), indent=1)
    print("shared lift views", len(E), "participants", len(people))
    for m in METHODS:
        print(m, {j: "%.1f [%.1f, %.1f]" % tuple(out[m][j]) for j in (*JOINTS, "all")})


if __name__ == "__main__":
    main()
