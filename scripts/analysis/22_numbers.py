"""Every number printed in the paper, computed from the result files -> work/numbers.json"""

import json
import numpy as np
import pandas as pd
from synclib import W, sync_checks, heldout_differences

DELAYED_UNIT = "1115"  # last digits of the serial number of the camera whose sound runs late
N = {}
J = json.load(open(W + "decisions.json"))
G = pd.read_parquet(W + "segments.parquet")
G = G[(G.subject != 1) & (G.activity != "sit")]
O = pd.read_parquet(W + "match.parquet")
O = O[(O.subject != 1) & (O.act != "sit")]


def tiers(R):
    R = sync_checks(R)
    R["A"] = R.tier_A
    R["B"] = R.accepted & ~R.tier_A
    return R


a = pd.read_pickle(W + "sync_group_all.pkl")
a = a[a.act != "lift"]
l = pd.read_pickle(W + "sync_group_all_split.pkl")
T = tiers(pd.concat([a, l]))
w = pd.read_parquet(W + "sync_walk.parquet")
w["ul"] = (w.up - w.lo).abs()
w["A"] = (w.err < 10) & (w.ul <= 1)
w["B"] = (w.err < 10) & (w.ul <= 3) & ~w.A
w["act"] = "walk"
vid = O.groupby("act").apply(lambda x: len(x[["cam", "file", "params"]].drop_duplicates()))
U = pd.concat([T[["s", "cam", "act", "mocap", "A", "B"]], w[["s", "cam", "act", "mocap", "A", "B"]]])
tab = []
for k in ("lift", "push", "pull", "walk", "stand"):
    q = U[U.act == k]
    tab.append(
        dict(act=k, videos=int(vid[k]), A=int(q.A.sum()), B=int(q.B.sum()), share=float((q.A | q.B).sum() / vid[k]))
    )
N["table"] = tab
N["matched"] = float(O.mocap.notna().mean())
N["videos"] = int(len(O))
b = T[(T.act == "lift") & (T.A | T.B)]
k = heldout_differences(b)
N["ho_n"], N["ho_med"], N["ho_p95"], N["ho_1"], N["ho_3"] = len(k), *map(
    float, (np.median(k), np.percentile(k, 95), (k <= 1).mean(), (k <= 3).mean())
)
N["lift_rec"] = int(b.mocap.nunique())
N["reproj"] = float(b.err_even.median())
D = pd.read_parquet(W + "rnle.parquet")
ref = D[["ref_Ho", "ref_Vo", "ref_Ao", "ref_Hd", "ref_Vd", "ref_Ad"]].notna().all(axis=1)
N["views"] = len(D)
N["ref_views"] = int(ref.sum())
N["seg_lift"] = int((G.activity == "lift").sum())
N["seg_all"] = len(G)
N["auto_share"] = float((D[ref].src == "auto").mean())
for m in ("bp", "op", "hr", "vp", "nlf", "sam", "mv"):
    if m + "_Ho" in D and D[m + "_Ho"].notna().sum() > 3000:
        N[m] = {"avail": float(D[ref][m + "_Ho"].notna().mean())}
        for v in "HVA":
            e = (D[f"{m}_{v}o"] - D[f"ref_{v}o"]).dropna()
            N[m].update(
                {
                    v + "_bias": float(e.median()),
                    v + "_mae": float(e.abs().median()),
                    v + "_p95": float(e.abs().quantile(0.95)),
                }
            )
q = D[D.mvn_o >= 3]
e = q.mv_Vo - q.ref_Vo
N["mad_auto"], N["mad_human"] = [
    float((lambda x: (x - x.median()).abs().median())(e[q.src == z].dropna())) for z in ("auto", "human")
]
try:
    S = pd.read_parquet(W + "audio_lift.parquet")
    S = S[S.get("err", pd.Series(index=S.index, dtype=object)).isna()]
    s = S.dropna(subset=["sound"])
    d = s.sound - s["sync"]
    N["snd"] = dict(
        pairs=len(S),
        n=len(s),
        p=int(s.s.nunique()),
        med=float(d.median()),
        abs=float(d.abs().median()),
        in2=float((d.abs() <= 2).mean()),
        in3=float((d.abs() <= 3).mean()),
        r=float(np.corrcoef(s.sound, s["sync"])[0, 1]),
    )
    Z = pd.read_parquet(W + "audio_cam.parquet")
    u = Z[Z.CASN.astype(str).str.endswith(DELAYED_UNIT)]
    bad = set(zip(u.mocap, u.cam))
    k = ~np.array([((m, a) in bad) or ((m, b) in bad) for m, a, b in zip(s.mocap, s.a, s.b)])
    e = (s.sound - s["sync"])[k].abs()
    N["snd"].update(
        n_x=int(k.sum()),
        abs_x=float(e.median()),
        in3_x=float((e <= 3).mean()),
        p95_x=float(e.quantile(0.95)),
        unit=float(u.e.abs()[u.e.abs() > 2.5].median()),
        unit_share=float((u.e.abs() > 2.5).mean()),
        late_all=int((Z.e.abs() > 2.5).sum()),
        late_unit=int((u.e.abs() > 2.5).sum()),
    )
except Exception as x:
    print("sound", repr(x))
N["cmp"] = json.load(open(W + "model_compare.json"))
N["je"] = json.load(open(W + "joint_error.json"))
views = G.groupby(["subject", "activity", "params", "cam"]).size()
N["motions"] = {k: int(v) for k, v in views.groupby(level=[0, 1, 2]).max().groupby(level=1).sum().items()}
N["views_act"] = {k: int(v) for k, v in views.groupby(level=1).sum().items()}
V = U[(U.A | U.B) & (U.act != "sit")].merge(O[["cam", "file", "subject", "act", "params", "mocap"]], left_on=["s", "cam", "act", "mocap"], right_on=["subject", "cam", "act", "mocap"])
V = G.merge(V[["subject", "cam", "act", "file", "params"]].drop_duplicates(), left_on=["subject", "cam", "activity", "file", "params"], right_on=["subject", "cam", "act", "file", "params"])
N["ver"] = dict(views=len(V), lift=float((V.activity == "lift").mean()), hours=float((V.end - V.start + 1).sum() / 59.94 / 3600))
N["dec"] = J
json.dump(N, open(W + "numbers.json", "w"), indent=1)
print(json.dumps({k: v for k, v in N.items() if k != "dec"}, indent=None)[:3500])
