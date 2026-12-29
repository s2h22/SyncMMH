"""Hide one marker of a pair for up to 1 s, and both for up to 0.2 s, where the truth is known; report the filling error."""

import importlib
import numpy as np
from label_stats import T

r = importlib.import_module("14_rnle")
T = T[T.file.str.contains("lift", case=False)]
rng = np.random.default_rng(0)
A = {k: [] for k in ("one hidden", "both hidden")}
for f in T.file.str[:-4]:
    X = r.load_named(f)
    for m in (r.MC[0], r.MC[1], r.MC[2], r.MC[3]):
        ok = np.isfinite(X[:, m]).all((1, 2))
        c = X[:, m].mean(1)
        for n, L in (("one hidden", 60), ("both hidden", 12)):
            for _ in range(12):
                a = rng.integers(5, len(X) - L - 5)
                if not ok[a - 2 : a + L + 2].all():
                    continue
                Y = X[a - 5 : a + L + 5].copy()
                h = m if n != "one hidden" else [m[rng.integers(2)]]
                Y[5 : 5 + L, h] = np.nan
                A[n].append(np.linalg.norm(r.pairmid(Y, m) - c[a - 5 : a + L + 5], axis=1)[5 : 5 + L] * 1000)
for n, x in A.items():
    x = np.concatenate(x)
    print(n, "samples", len(x), "filling error mm: median %.1f p95 %.1f" % (np.nanmedian(x), np.nanpercentile(x, 95)))
