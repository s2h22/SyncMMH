"""When does pose error flip an RNLE decision? Hypothetical loads 1-23 kg on real postures.
RWL = 23 x HM x VM x DM x AM, lower of origin and destination; frequency and coupling multipliers fixed at 1."""

import json
import numpy as np
import pandas as pd
from synclib import W, VIEW, sync_checks
from decisions import *

D = table()
rng = np.random.default_rng(1)
OUT = {}  # rng is shared: the order of the boot() calls fixes the intervals


def boot(x, s, n=500):
    g = pd.DataFrame(dict(x=x, s=s)).groupby("s").x.agg(["sum", "size"])
    i = rng.integers(0, len(g), (n, len(g)))
    v = g["sum"].values[i].sum(1) / g["size"].values[i].sum(1)
    return np.percentile(v, [2.5, 97.5])


print(
    "lift views with reference",
    int(ok(D, "ref").sum()),
    "| outside the RNLE limits (RWL = 0): %.0f%%" % (100 * (D.rw[ok(D, "ref")] == 0).mean()),
    "| participants",
    D.s.nunique(),
)
print("reference RWL quartiles", D.rw[D.valid].quantile([0.25, 0.5, 0.75]).round(1).tolist())
for m in [m for m in MODELS if m + "_Ho" in D]:
    q = D[D.valid & ok(D, m)]
    if len(q) < 200:
        print(m, "too few", len(q))
        continue
    e = RW(q, m)
    f, mi, fa = flips(q, e)
    c = boot(f, q.s.values)
    OUT[m] = dict(
        n=len(q),
        participants=int(q.s.nunique()),
        flip=f.mean(),
        ci=c.tolist(),
        missed=mi.mean(),
        false_alarm=fa.mean(),
        rwl_bias=float(np.median(e - q.rw)),
        rwl_mae=float(np.median(abs(e - q.rw))),
    )
    print(
        f"\n{m}: n {len(q)} ({q.s.nunique()} participants) | decision flipped {f.mean():.3f} [{c[0]:.3f}, {c[1]:.3f}] | risk missed {mi.mean():.3f} false alarm {fa.mean():.3f} | RWL error median {np.median(e-q.rw):+.1f} kg, abs {np.median(abs(e-q.rw)):.1f}"
    )
    z = q.rw.values > 0
    print(
        "  outside the RNLE limits, recognised: %.2f of %d | within limits: flipped %.3f of %d, wrongly called outside %.2f"
        % ((e[~z] == 0).mean(), (~z).sum(), f[z].mean(), z.sum(), (e[z] == 0).mean())
    )
    OUT[m]["attrib"] = attribution(q, m)
    print("  only this variable wrong:", {v: round(x, 3) for v, x in OUT[m]["attrib"].items()})
    q = q.assign(f=f)
    OUT[m]["li_edges"] = LI_EDGES.tolist()
    OUT[m]["li_flip"] = flip_by_li(q.rw.values, e)
    OUT[m]["by_h"] = {
        str(k): float(v) for k, v in q.groupby(pd.cut(q.ref_Vo, [0, 75, 110, 145, 175, 230])).f.mean().items()
    }
    OUT[m]["by_cam"] = q.groupby("cam").f.mean().to_dict()
    OUT[m]["out_n"] = int((~z).sum())
    OUT[m]["out_rec"] = float((e[~z] == 0).mean())
    print(
        "  by camera",
        q.groupby("cam").f.mean().round(3).to_dict(),
        "| by origin height",
        q.groupby(pd.cut(q.ref_Vo, [0, 75, 110, 145, 175, 230])).f.mean().round(3).to_dict(),
    )
    print(
        "  by true LI for a load of 10 kg:",
        {
            str(k): round(v, 3)
            for k, v in pd.Series(((q.rw < 10).values != (e < 10)))
            .groupby(pd.cut(10 / np.maximum(q.rw, 0.01), [0, 0.6, 0.8, 1, 1.25, 1.67, 2000]).values)
            .mean()
            .items()
        },
    )
print("\ncost of imperfect synchronisation (mocap against itself):")
for sh in (1, 3, 6, 15, 30):
    q = D[D.valid & ok(D, f"sh{sh}")]
    q = q.drop_duplicates(["mocap", "ref_Ho"])
    e = RW(q, f"sh{sh}")
    f = flips(q, e)[0]
    OUT[f"shift{sh}"] = f.mean()
    print(
        f'  {sh:2d} frames: flipped {f.mean():.3f}, H {np.median(abs(q[f"sh{sh}_Ho"]-q.ref_Ho)):.1f} cm, V {np.median(abs(q[f"sh{sh}_Vo"]-q.ref_Vo)):.1f} cm (95th {np.percentile(abs(q[f"sh{sh}_Vo"]-q.ref_Vo),95):.1f}), n {len(q)}'
    )
# fair comparison: only lift views where every method gives a result
av, q = common(D)
OUT["common_n"] = len(q)
OUT["common_p"] = int(q.s.nunique())
OUT["ref_out"] = float((D.rw[D.valid] == 0).mean())
print("\nSAME LIFT VIEWS for all methods: n", len(q), "participants", q.s.nunique())
for m in av:
    e = RW(q, m)
    f, mi, fa = flips(q, e)
    c = boot(f, q.s.values)
    z = (q.rw.values > 0) & (e > 0)
    d = e[z] - q.rw.values[z]
    t_ = q.rw.values
    OUT["common_" + m] = dict(
        flip=f.mean(),
        ci=c.tolist(),
        missed=mi.mean(),
        false_alarm=fa.mean(),
        n_in=int(z.sum()),
        mae=float(abs(d).mean()),
        bias=float(d.mean()),
        r=float(np.corrcoef(e[z], t_[z])[0, 1]),
        out_rec=float((e[t_ == 0] == 0).mean()),
        out_n=int((t_ == 0).sum()),
        li_edges=LI_EDGES.tolist(),
        li_flip=flip_by_li(t_, e),
        attrib=attribution(q, m),
    )
    print(
        f'  {m:5s} flipped {f.mean():.3f} [{c[0]:.3f}, {c[1]:.3f}] missed {mi.mean():.3f} false {fa.mean():.3f} | both within limits (n {z.sum()}): RWL mean abs error {abs(d).mean():.2f} kg, bias {d.mean():+.2f}, r {np.corrcoef(e[z],q.rw.values[z])[0,1]:.2f} | V bias {np.median(q[m+"_Vo"]-q.ref_Vo):+.1f} H bias {np.median(q[m+"_Ho"]-q.ref_Ho):+.1f} cm'
    )
# robustness: camera view, hand-labelled reference only, tier A only, no filled markers needed
Y = sync_checks(pd.read_pickle(W + "sync_group_all_split.pkl"))
A = Y[(Y.act == "lift") & Y.tier_A].set_index(["mocap", "cam"]).index
q = q.assign(tA=pd.MultiIndex.from_frame(q[["mocap", "cam"]]).isin(A))
OUT["rob"] = {}
for m in av:
    f = pd.Series(flips(q, RW(q, m))[0], index=q.index)
    g = q.cam.map(VIEW)
    OUT["rob"][m] = dict(
        cam=f.groupby(q.cam).mean().to_dict(),
        view=f.groupby(g).mean().to_dict(),
        hand=float(f[q.src != "auto"].mean()),
        auto=float(f[q.src == "auto"].mean()),
        tierA=float(f[q.tA].mean()),
    )
    print(
        "robust",
        m,
        {
            k: ({a: round(b, 3) for a, b in v.items()} if isinstance(v, dict) else round(v, 3))
            for k, v in OUT["rob"][m].items()
        },
    )
OUT["rob_n"] = dict(
    hand=int((q.src != "auto").sum()),
    hand_p=int(q.s[q.src != "auto"].nunique()),
    tierA=int(q.tA.sum()),
    view=g.value_counts().to_dict(),
)
print(OUT["rob_n"])
json.dump(OUT, open(W + "decisions.json", "w"), indent=1, default=float)
