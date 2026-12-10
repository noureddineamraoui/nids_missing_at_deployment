#!/usr/bin/env python
"""Analyses added in the major revision; writes the rev2_*.csv files used by the supplement (Tables S22-S28).

usage: python scripts/major_revision_analysis.py --outputs <root> --preds <preds root> --out <folder>
<root>: experiment outputs (toniot/, unswnb15/, cic_iot_diad24/, edgeiiot/); <preds root>: the same layout
holding <exp>/preds/*.npz and test_index.parquet (from --save-preds).
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import paper_figures as pf  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--outputs", required=True, type=Path)
ap.add_argument("--preds", required=True, type=Path)
ap.add_argument("--out", required=True, type=Path)
a = ap.parse_args()
R, P, O = a.outputs, a.preds, a.out
O.mkdir(parents=True, exist_ok=True)
DS = pf.DATASETS
L = lambda ds, e: pd.read_csv(R / ds / e / "results.csv")  # noqa: E731


def clean_miss(ds):
    x = L(ds, "exp_adv"); x = x[(x.rate == 0) & ~x.scenario.str.contains("bg")]
    return (100 * (1 - x.groupby(["model", "strategy"]).attack_recall.mean())).rename("clean_miss")


# S22: silent vs visible loss
S = []
for ds in ["toniot", "edgeiiot"]:
    s = L(ds, "exp_silent"); s["group"] = s.scenario.str.extract(r"group:(\w+)")[0]
    s["silent"] = s.scenario.str.contains("~struct")
    base = s[s.rate == 0].groupby(["model", "strategy", "seed"]).macro_f1.mean().rename("f1_0")
    s = s[s.rate > 0].merge(base.reset_index(), on=["model", "strategy", "seed"])
    s["drop"] = s.f1_0 - s.macro_f1; s["dataset"] = DS[ds]; S.append(s)
S = pd.concat(S)
(S[S.rate == 0.6].groupby(["dataset", "group", "silent", "strategy"])["drop"].mean().unstack()
 .reindex(columns=["median", "knn", "missforest", "indicator", "native"]).reset_index()
 .to_csv(O / "rev2_silent_table.csv", index=False))

# S23: weaker attackers
W = []
for ds in DS:
    w = L(ds, "exp_adv_weak"); w = w[w.rate == 1.0].merge(clean_miss(ds).reset_index(), on=["model", "strategy"], how="left")
    w["added"] = w.adv_evasion_pct - w.clean_miss
    w["target"] = w.scenario.str.replace("adv:", "").str.replace("+bg0.1", "+bg"); w["dataset"] = DS[ds]; W.append(w)
W = pd.concat(W)
(W.groupby(["dataset", "target", "strategy"]).added.mean().unstack()
 .reindex(columns=["median", "knn", "missforest", "indicator", "native"]).reset_index()
 .to_csv(O / "rev2_weak_attack_table.csv", index=False))


# S24-S25: windows
def runs(ds, exp):
    d = P / ds / exp / "preds"
    idx = pd.read_parquet(d / "test_index.parquet"); cls = json.loads((d / "classes.json").read_text())
    rr = []
    for f in d.glob("*.npz"):
        inj, seed, scen, rate, model, strat = f.stem.split("__")
        rr.append(dict(file=f, seed=int(seed), scen=scen, rate=float(rate), model=model, strat=strat))
    return idx, cls, pd.DataFrame(rr)


def val_thresholds(ds):
    """99th percentile of the gap share in attack-free validation windows, per (scenario, seed, W), from
    <exp_adv_preds_val>: the same benign-gap scenarios evaluated on the validation split at rate 0
    (run_experiments.py --eval-on val --rates 0 --save-preds). Empty if that folder is absent."""
    d = P / ds / "exp_adv_preds_val" / "preds"
    if not d.exists():
        return {}
    vi, _, vr = runs(ds, "exp_adv_preds_val")
    vatt = (vi.label.astype(str) != "normal").to_numpy(); out = {}
    for (scen, seed), g in vr[(vr.rate == 0) & vr.scen.str.contains("bg")].groupby(["scen", "seed"]):
        z = np.load(g.file.iloc[0])
        for Wn in (10, 60, 300):
            win = (vi.ts.to_numpy() // Wn).astype(np.int64)
            d0 = pd.DataFrame({"w": win, "gap": z["gap"], "att": vatt}).groupby("w").agg(gap=("gap", "mean"), att=("att", "sum"))
            out[(scen, seed, Wn)] = np.quantile(d0[d0.att == 0].gap, 0.99)
    return out


rows, GA = [], []
for ds in DS:
    idx, cls, rr = runs(ds, "exp_adv_preds")
    VT = val_thresholds(ds)
    att = (idx.label.astype(str) != "normal").to_numpy(); normal = cls.index("normal")
    for _, r in rr.iterrows():
        z = np.load(r.file); flag = z["pred"] != normal
        for Wn in (10, 60, 300):
            win = (idx.ts.to_numpy() // Wn).astype(np.int64)
            g = pd.DataFrame({"w": win, "att": att, "hit": att & flag, "fa": (~att) & flag}).groupby("w").sum()
            aw, bw = g[g.att > 0], g[g.att == 0]
            rows.append(dict(dataset=DS[ds], scen=r.scen, rate=r.rate, model=r.model, strat=r.strat, seed=r.seed, W=Wn,
                             flow_miss_pct=100 * np.mean(z["pred"][att] == normal),
                             window_miss_pct=100 * np.mean(aw.hit == 0),
                             benign_window_fa_pct=100 * np.mean(bw.fa > 0) if len(bw) else np.nan))
    for (scen, model, strat, seed), g in rr[rr.scen.str.contains("bg")].groupby(["scen", "model", "strat", "seed"]):
        if not ((g.rate == 0).any() and (g.rate == 1).any()):
            continue
        z0 = np.load(g[g.rate == 0].file.iloc[0]); z1 = np.load(g[g.rate == 1].file.iloc[0])
        for Wn in (10, 60, 300):
            win = (idx.ts.to_numpy() // Wn).astype(np.int64)
            d0 = pd.DataFrame({"w": win, "gap": z0["gap"], "att": att}).groupby("w").agg(gap=("gap", "mean"), att=("att", "sum"))
            d1 = pd.DataFrame({"w": win, "gap": z1["gap"], "att": att}).groupby("w").agg(gap=("gap", "mean"), att=("att", "sum"))
            thrs = {"test": np.quantile(d0[d0.att == 0].gap, 0.99)}  # attack-free test windows (round 1)
            if (scen, seed, Wn) in VT:
                thrs["val"] = VT[(scen, seed, Wn)]  # attack-free validation windows (round 2)
            for calib, thr in thrs.items():
                GA.append(dict(dataset=DS[ds], scen=scen, model=model, strat=strat, seed=seed, W=Wn, calib=calib, threshold=thr,
                               attack_windows_alarmed_pct=100 * np.mean(d1[d1.att > 0].gap > thr),
                               benign_windows_alarmed_pct=100 * np.mean(d1[d1.att == 0].gap > thr),
                               flow_alarm_benign_fpr_pct=100 * np.mean(z1["gap"][~att])))
WD = pd.DataFrame(rows); WD.to_csv(O / "rev2_window_detection_runs.csv", index=False)
WD["tkind"] = WD.scen.str.replace("adv_", "", regex=False).str.replace(r"^(conn|basic|pktlen)", "primary", regex=True)
(WD[WD.rate == 1.0].groupby(["dataset", "tkind", "W", "strat"])[["flow_miss_pct", "window_miss_pct", "benign_window_fa_pct"]]
 .mean().reset_index().to_csv(O / "rev2_window_detection_table.csv", index=False))
pd.DataFrame(GA).to_csv(O / "rev2_window_gap_alarm.csv", index=False)

# S26-S28: small classes, per-class F1, training regimes with KNN
res, pcl, reg = [], [], []
for ds in DS:
    cnt = json.loads((R / ds / "exp_strong" / "diagnostics.json").read_text())["eval_class_counts"]
    small = [c for c, n in cnt.items() if n < 100]
    t = L(ds, "exp_strong"); v = L(ds, "exp_select")
    t = t[t.rate.isin(sorted(v[v.rate > 0].rate.unique()))].copy(); v = v[v.rate > 0].copy()
    for df in (t, v):
        df["f1_nosmall"] = df.per_class_f1.map(json.loads).map(lambda d: np.mean([x for c, x in d.items() if c not in small]))
    for col in ["macro_f1", "f1_nosmall"]:
        m = t.groupby("strategy")[col].mean(); pick = v.groupby("strategy")[col].mean().idxmax(); rk = m.sort_values(ascending=False)
        res.append(dict(dataset=DS[ds], metric=col, small_classes=", ".join(f"{c} ({cnt[c]})" for c in small) or "none",
                        ranking=" > ".join(rk.index), best=rk.index[0], val_pick=pick, regret_rule=m.max() - m[pick],
                        regret_always_mf=m.max() - m["missforest"], knn=m["knn"], missforest=m["missforest"], median=m["median"]))
    q = t[(t.scenario == "mcar") & (t.rate == 0.4)]
    p = pd.DataFrame(list(q.per_class_f1.map(json.loads)), index=q.index).assign(strategy=q.strategy.values)
    g = p.groupby("strategy").mean().T; g.insert(0, "test_flows", [cnt.get(c, np.nan) for c in g.index]); g.insert(0, "dataset", DS[ds])
    pcl.append(g.reset_index(names="class"))
    for exp, lab in [("exp_strong", "clean"), ("exp_strong_train15", "15% all rows"), ("exp_strong_train30", "30% all rows"),
                     ("exp_strong_train30_rows", "30% half rows")]:
        d = L(ds, exp); d = d[(d.scenario == "mcar") & d.model.isin(["dt", "hgb", "xgb"]) & (d.rate <= 0.6) & (d.rate > 0)]
        for st in ["knn", "missforest", "median"]:
            if st in set(d.strategy):
                reg.append(dict(dataset=DS[ds], regime=lab, strategy=st, macro_f1=d[d.strategy == st].macro_f1.mean()))
pd.DataFrame(res).to_csv(O / "rev2_small_class_sensitivity.csv", index=False)
pd.concat(pcl).to_csv(O / "rev2_per_class_f1_mcar40.csv", index=False)
pd.DataFrame(reg).to_csv(O / "rev2_training_regimes_knn.csv", index=False)
print("written to", O)
