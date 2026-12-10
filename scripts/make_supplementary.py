#!/usr/bin/env python
"""Build the supplement's tables (supplementary_tables.tex) from the study's outputs folder.

usage: python scripts/make_supplementary.py --outputs <root> --analyses <folder> --out supplementary_tables.tex
<root> holds toniot/, unswnb15/, cic_iot_diad24/, edgeiiot/ with the experiment folders (exp_main, exp_main_gpu,
exp_strong, exp_select, exp_adv, exp_adv_defence, ...), as used by scripts/paper_figures.py.
<folder> holds the analysis_*.csv files written by scripts/extended_analyses.py. The Edge-IIoTset checks are
read from <root>/edgeiiot/edge_checks/ (written by scripts/edge_checks.py). Files under the earlier names
(rev2_*.csv; edgeiiot/round2/round2_*) are read too.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ap = argparse.ArgumentParser()
ap.add_argument("--outputs", required=True)
ap.add_argument("--repo", default=str(Path(__file__).resolve().parent.parent),
                help="the code repository (default: the one holding this script)")
ap.add_argument("--out", required=True)
ap.add_argument("--analyses", "--rev2", dest="analyses", required=True,
                help="folder with the analysis_*.csv files from extended_analyses.py")
a = ap.parse_args()
sys.path.insert(0, str(Path(a.repo) / "scripts"))
import matplotlib
matplotlib.use("Agg")
import paper_figures as pf  # noqa: E402

root = Path(a.outputs)
DS = pf.DATASETS  # {folder: display name}
NAME = {"mean": "Mean", "median": "Median", "hotdeck": "Hot-deck", "indicator": "Indicator", "knn": "KNN",
        "locf": "LOCF", "native": "Native", "drop_retrain": "Drop+retrain", "mice": "MICE",
        "missforest": "MissForest", "dae": "DAE"}
SIMPLE = ["mean", "median", "hotdeck", "indicator", "knn", "locf", "native", "drop_retrain"]
STRONG = ["median", "knn", "mice", "missforest", "dae"]
MODEL = {"dt": "DT", "rf": "RF", "hgb": "HGB", "xgb": "XGB", "mlp": "MLP"}


def tex(s):
    return str(s).replace("_", r"\_").replace("%", r"\%").replace("&", r"\&")


def scen_label(s, prim):
    s = s.replace("@primary", prim)
    return r"\texttt{" + tex(s) + "}"


def longtable(caption, label, cols, header, rows, colspec=None, size=r"\scriptsize"):
    colspec = colspec or ("l" * 2 + "r" * (cols - 2))
    out = [r"{" + size, r"\setlength{\tabcolsep}{3pt}",
           r"\begin{longtable}{@{}" + colspec + r"@{}}",
           r"\caption{" + caption + r"}\label{" + label + r"}\\", r"\toprule", header + r" \\", r"\midrule",
           r"\endfirsthead", r"\toprule", header + r" \\", r"\midrule", r"\endhead",
           r"\bottomrule", r"\endfoot"]
    out += [" & ".join(r) + r" \\" for r in rows]
    out += [r"\end{longtable}}", ""]
    return "\n".join(out)


def f3(x):
    return "--" if pd.isna(x) else f"{x:.3f}"


def f1(x):
    return "--" if pd.isna(x) else f"{x:.1f}"


parts = []

# ---------------- S1: simple strategies, exp_main + exp_main_gpu -------------------------------
for ds, dname in DS.items():
    m = pd.concat([pf.load(root, ds, "exp_main"), pf.load(root, ds, "exp_main_gpu")], ignore_index=True)
    prim = pf.primary_group(root, ds)
    m = m[m.rate.isin([0.0, 0.2, 0.4, 0.6, 1.0])]
    g = m.groupby(["scenario", "rate", "strategy"]).macro_f1.mean().unstack()
    clean = m[m.rate == 0].macro_f1.mean()
    rows = []
    for (sc, r), row in g.iterrows():
        if r == 0:
            continue
        rows.append([scen_label(sc, prim), f"{r:.1f}"] + [f3(row.get(s)) for s in SIMPLE])
    header = "Scenario & Rate & " + " & ".join(NAME[s] for s in SIMPLE)
    parts.append(longtable(
        f"{tex(dname)}: macro-F1 of the eight simple strategies, models trained on complete data, mean over 5 models "
        f"$\\times$ 3 seeds (native: 4 models). Clean macro-F1 (no missing data): {clean:.3f}. "
        f"LOCF values on class-clustered data are an artefact (Section 4.2).",
        f"tab:s1-{ds.replace('_', '')}", 10, header, rows))

# ---------------- S2: imputers, exp_strong, per model --------------------------------------------
for ds, dname in DS.items():
    s = pf.load(root, ds, "exp_strong")
    prim = pf.primary_group(root, ds)
    s = s[s.rate.isin([0.2, 0.4, 0.6, 1.0])]
    g = s.groupby(["scenario", "rate", "model", "strategy"]).macro_f1.mean().unstack()
    rows = []
    for (sc, r, mo), row in g.iterrows():
        best = row[STRONG].max()
        cells = []
        for st in STRONG:
            v = row.get(st)
            c = f3(v)
            cells.append(r"\textbf{" + c + "}" if not pd.isna(v) and abs(v - best) < 1e-9 else c)
        rows.append([scen_label(sc, prim), f"{r:.1f}", MODEL[mo]] + cells)
    header = "Scenario & Rate & Model & " + " & ".join(NAME[x] for x in STRONG)
    parts.append(longtable(
        f"{tex(dname)}: macro-F1 of the five imputers per model (mean of 3 seeds), models trained on complete data. "
        "Best imputer per row in bold.",
        f"tab:s2-{ds.replace('_', '')}", 8, header, rows, colspec="lllrrrrr"))

# ---------------- S3: imputers vs KNN, per model (Wilcoxon, Holm) --------------------------------
t3 = []
for ds, dname in DS.items():
    t = pf.paired_vs_knn(pf.load(root, ds, "exp_strong"))
    t["dataset"] = dname
    t3.append(t)
t3 = pd.concat(t3, ignore_index=True)
t3["p_holm"] = pf.holm(t3.p.to_numpy())
rows = [[tex(r.dataset), MODEL.get(r.model, "pooled"), NAME[r.strategy], str(int(r.n)), f"{r['mean']:+.3f}",
         f"[{r.ci_lo:+.3f}, {r.ci_hi:+.3f}]", f"{r.win_pct:.1f}", pf.fmt_p(r.p_holm)] for _, r in t3.iterrows()]
parts.append(longtable(
    "Paired difference in macro-F1 between each model-based imputer and KNN, per model (positive: better than KNN). "
    "$n$: paired runs (seed $\\times$ scenario $\\times$ rate $>0$). 95\\% CI from a bootstrap that resamples whole "
    "scenarios; Wins: share of paired runs in which the imputer is better; $p$: Wilcoxon test on the eight "
    "scenario means, Holm-corrected over the 60 per-model comparisons. With eight scenarios the smallest attainable "
    "$p$ is 0.008, so no per-model comparison can survive the correction; the intervals are the informative part.",
    "tab:s3", 8, "Dataset & Model & Imputer & $n$ & Mean & 95\\% CI & Wins (\\%) & $p_{\\mathrm{Holm}}$", rows,
    colspec="lllrrrrr"))

# ---------------- S15-S19: sensitivity analyses -------------------------------------------------------
M3 = ["dt", "hgb", "xgb"]
FAM = lambda s: s.split(":")[0]  # noqa: E731
FAMN = {"mcar": "MCAR", "mnar": "MNAR", "group": "group loss", "burst": "burst", "feature": "feature loss",
        "all others": "all other families"}


def _val_test(root, ds):
    """Validation runs for DT/HGB/XGB over three seeds (UNSW-NB15: rerun with the PyTorch KNN) and the
    matching test runs."""
    sd = pf.load(root, ds, "exp_select_seeds")
    v0 = sd[sd.seed == 0] if ds == "unswnb15" else pf.load(root, ds, "exp_select").query("model in @M3")
    v = pd.concat([v0, sd[sd.seed != 0]]); v = v[v.rate > 0]
    te = pf.load(root, ds, "exp_strong"); te = te[te.model.isin(M3) & te.rate.isin(sorted(v.rate.unique()))]
    cand = sorted(set(v.strategy) & set(te.strategy))
    return v[v.strategy.isin(cand)], te[te.strategy.isin(cand)]


def _cross_mechanism(root):
    out = []
    for ds, dname in DS.items():
        v, te = _val_test(root, ds)
        v = v.assign(f=v.scenario.map(FAM)); te = te.assign(f=te.scenario.map(FAM))
        tm = te.groupby(["f", "strategy"]).macro_f1.mean().unstack()
        vm = v.groupby(["f", "strategy"]).macro_f1.mean().unstack()
        for b in tm.index:
            loo = v[v.f != b].groupby("strategy").macro_f1.mean().idxmax()
            out.append([dname, b, "all others", loo, tm.loc[b].idxmax(), tm.loc[b].max() - tm.loc[b][loo]])
            for a in vm.index:
                if a != b:
                    pk = vm.loc[a].idxmax()
                    out.append([dname, b, a, pk, tm.loc[b].idxmax(), tm.loc[b].max() - tm.loc[b][pk]])
    return out


rows = [[tex(d), FAMN[b], FAMN[a], NAME[pk], NAME[best], f"{rg:.3f}"] for d, b, a, pk, best, rg in _cross_mechanism(root)]
REV_TABLES = [longtable(
    "Imputer selection across missingness mechanisms (DT, HGB and XGBoost; three validation seeds). The imputer "
    "is chosen by mean validation macro-F1 on the validation runs of one mechanism family (or of all families "
    "except the test family) and scored on the test runs of the test family. Regret: test macro-F1 of the "
    "test-best imputer minus that of the chosen one.",
    "tab:s15", 6, "Dataset & Test family & Chosen on & Chosen & Test-best & Regret", rows, colspec="llllll")]

rows = []
for ds, dname in DS.items():
    v, te = _val_test(root, ds)
    tm = te.groupby("strategy").macro_f1.mean()
    for s in ["0--2", "0", "1", "2"]:
        vv = v if s == "0--2" else v[v.seed == int(s)]
        pk = vv.groupby("strategy").macro_f1.mean().idxmax()
        rows.append([tex(dname), s, NAME[pk], NAME[tm.idxmax()], f"{tm.max() - tm[pk]:.3f}",
                     f"{tm.max() - tm['median']:.3f}"])
REV_TABLES.append(longtable(
    "Imputer chosen by masked validation per validation seed (DT, HGB and XGBoost), with its regret on the test "
    "runs and the regret of always using median imputation. Seed 0 on UNSW-NB15 is the rerun with the PyTorch KNN.",
    "tab:s16", 6, "Dataset & Validation seed & Chosen & Test-best & Regret & Median regret", rows, colspec="llllrr"))

g = pf.load(root, "unswnb15", "exp_global_clean"); rc = pf.load(root, "unswnb15", "exp_random_clean")
st = pf.load(root, "unswnb15", "exp_strong")
pc = st[st.rate == 0].groupby("model").macro_f1.mean()
rows = [[MODEL[m], f"{g[g.model == m].macro_f1.mean():.3f} $\\pm$ {g[g.model == m].macro_f1.std():.3f}",
         f3(pc[m]), f3(rc[rc.model == m].macro_f1.mean())] for m in ["dt", "rf", "hgb", "xgb", "mlp"]]
gs = pf.load(root, "unswnb15", "exp_global_strong")
qg = gs[gs.rate > 0].groupby("strategy").macro_f1.mean()
sp = st[st.model.isin(M3) & st.rate.isin([0, .2, .4, .6, 1.0])]
qp = sp[sp.rate > 0].groupby("strategy").macro_f1.mean()
rows += [[f"Imputer: {NAME[k]}", f3(qg[k]), f3(qp[k]), "--"] for k in ["median", "knn", "mice", "missforest", "dae"]]
REV_TABLES.append(longtable(
    "UNSW-NB15 with one global 70/15/15 time cut for all classes. Model rows: clean macro-F1 "
    "(global cut: mean $\\pm$ s.d. over 3 seeds) under the global cut, the per-class chronological split and the "
    "random split. Imputer rows: mean macro-F1 of each imputer over DT, HGB and XGBoost, 3 seeds, 8 scenarios and "
    "rates 0.2--0.6 (and 1.0 for single features).",
    "tab:s17", 4, "Row & Global cut & Per-class split & Random split", rows, colspec="lrrr"))

rows = []
for ds in ["toniot", "unswnb15"]:
    b = pf.load(root, ds, "exp_knn_budget"); s = pf.load(root, ds, "exp_strong")
    s = s[s.rate.isin([0.2, 0.4, 0.6]) & s.strategy.isin(["missforest"])]
    ne = json.load(open(root / ds / "exp_knn_budget" / "diagnostics.json"))["n_eval"]
    piv = pd.concat([b, s]).pivot_table(index=["model", "seed", "scenario", "rate"], columns="strategy",
                                        values="macro_f1").dropna()      # paired runs only
    for k in ["knn_2000", "knn_5000", "knn_20000"]:
        q = b[b.strategy == k]
        rows.append([tex(DS[ds]), f"{int(k.split('_')[1]):,}", f3(piv[k].mean()),
                     f"{(piv['missforest'] - piv[k]).mean():+.3f}",
                     f1(1e6 * q.impute_s.median() / ne), f1(1e6 * q.impute_s.quantile(0.9) / ne)])
REV_TABLES.append(longtable(
    "KNN with reference samples of 2,000, 5,000 and 20,000 training flows (5 models, 3 seeds, 8 scenarios, "
    "rates 0.2--0.6, PyTorch backend on a T4 GPU): mean macro-F1, MissForest's lead over it, and imputation "
    "time per test flow (median and 90th percentile over runs).",
    "tab:s18", 6, "Dataset & Reference flows & Macro-F1 & MissForest lead & $\\mu$s/flow & p90", rows))

rows = []
k5 = ["model", "seed", "scenario", "rate", "strategy"]
for ds, dname in DS.items():
    a15 = pf.load(root, ds, "exp_strong_train15"); h = pf.load(root, ds, "exp_strong_train30_rows")
    a30 = pf.load(root, ds, "exp_strong_train30")
    excl = ["knn"] if ds == "unswnb15" else []
    for lab, sel in [("complete traffic", lambda d: d.rate == 0), ("40--60\\% missing", lambda d: d.rate >= 0.4)]:
        vals = []
        for d in (a30, a15, h):
            d = d[~d.strategy.isin(excl) & d.strategy.isin(["median", "knn", "missforest", "dae"])]
            vals.append(d[sel(d)].macro_f1.mean())
        rows.append([tex(dname), lab] + [f3(x) for x in vals])
REV_TABLES.append(longtable(
    "Training regimes with the same number of masked cells: 30\\% of the cells in all rows, 15\\% in all rows, and "
    "30\\% in a random half of the rows (DT, HGB and XGBoost; median, KNN, MissForest and DAE; 3 seeds; MCAR and "
    "primary-group scenarios). Mean macro-F1. On UNSW-NB15, KNN is left out because the half-row runs used the "
    "scikit-learn backend.",
    "tab:s19", 5, "Dataset & Test condition & All rows, 30\\% & All rows, 15\\% & Half the rows, 30\\%", rows,
    colspec="llrrr"))

# ---------------- S4: selection rules -----------------------------------------------------------
rows = []
for ds, dname in DS.items():
    f = root / ds / "exp_select" / "SELECTION_REPORT.csv"
    if not f.exists():
        continue
    sr = pd.read_csv(f)
    summ = sr.groupby("rule").apply(lambda d: pd.Series({
        "groups": len(d), "correct": 100 * (d.chosen == d.test_best).mean(),
        "regret": (d.oracle_f1 - d.chosen_f1).mean(), "max_regret": (d.oracle_f1 - d.chosen_f1).max(),
        "gain": (d.chosen_f1 - d.knn_f1).mean()}), include_groups=False)
    for rule, r in summ.loc[["global", "per_model", "per_cell", "recon"]].iterrows():
        rows.append([tex(dname), tex(rule), str(int(r.groups)), f"{r.correct:.0f}", f"{r.regret:.4f}",
                     f"{r.max_regret:.4f}", f"{r.gain:+.4f}"])
parts.append(longtable(
    "Imputer selection by masked validation. For each rule, the choice is made on validation runs only and scored "
    "on test runs. Correct: share of groups in which the chosen imputer is the test-best one. Regret: test macro-F1 of "
    "the test-best imputer minus that of the chosen one (mean and maximum over groups). Gain: chosen minus always-KNN.",
    "tab:s4", 7, "Dataset & Rule & Groups & Correct (\\%) & Regret & Max regret & Gain vs KNN", rows,
    colspec="llrrrrr"))

# ---------------- S5: security at MCAR 40%, all strategies --------------------------------------
rows = []
for ds, dname in DS.items():
    m = pd.concat([pf.load(root, ds, "exp_main"), pf.load(root, ds, "exp_main_gpu")], ignore_index=True)
    s = pf.load(root, ds, "exp_strong")
    x = pd.concat([m[(m.scenario == "mcar") & (m.rate == 0.4)],
                   s[(s.scenario == "mcar") & (s.rate == 0.4) & s.strategy.isin(["mice", "missforest", "dae"])]])
    c0 = s[(s.scenario == "mcar") & (s.rate == 0)]
    g = x.groupby(["strategy", "model"])[["attack_recall", "normal_fpr", "macro_f1"]].mean().groupby("strategy").mean()
    cm = c0.groupby("model")[["attack_recall", "normal_fpr", "macro_f1"]].mean().mean()
    rows.append([tex(dname), "no missing data", f1(100 * (1 - cm.attack_recall)), f1(100 * cm.normal_fpr), f3(cm.macro_f1)])
    for st in SIMPLE + ["mice", "missforest", "dae"]:
        if st in g.index:
            r = g.loc[st]
            rows.append([tex(dname), NAME[st], f1(100 * (1 - r.attack_recall)), f1(100 * r.normal_fpr), f3(r.macro_f1)])
parts.append(longtable(
    "Operational effect at 40\\% MCAR, models trained on complete data: attacks classified as normal, normal flows "
    "flagged as attacks, and macro-F1 (mean over models of the 3-seed means; native: 4 models).",
    "tab:s5", 5, "Dataset & Strategy & Attacks missed (\\%) & Normal flagged (\\%) & Macro-F1", rows,
    colspec="llrrr"))

# ---------------- S6: training regimes ----------------------------------------------------------
tr = pf.training_table(root)
rows = [[tex(r.dataset), tex(r.regime), f"{r.rate:.1f}", f3(r.macro_f1)] for _, r in tr.iterrows()]
parts.append(longtable(
    "Macro-F1 under MCAR at test time for four training regimes (mean over DT, HGB, XGB $\\times$ 3 seeds).",
    "tab:s6", 4, "Dataset & Training regime & Test rate & Macro-F1", rows, colspec="llrr"))

# ---------------- S7: attacker-added evasion, per model -------------------------------------------
at = pf.attack_table(root)
rows = []
for (dname, tgt, mo), d in at.groupby(["dataset", "target", "model"]):
    v = d.set_index("strategy").added
    rows.append([tex(dname), tex(tgt), MODEL[mo]] + [f1(v.get(s)) for s in pf.ADV_S])
parts.append(longtable(
    "Evasion added by the attacker (percentage points) at full budget, per model (mean of 3 seeds): share of "
    "manipulated attack flows classified as normal minus the model's miss rate without manipulation. "
    "``group'': the dataset's primary group; ``all'': every feature suppressed; ``counts'': the packet and byte "
    "counters only (an attacker without model knowledge); ``app'' / ``app\textasciitilde struct'': the "
    "application-layer field group that gives the attacker most evasion, emptied visibly (NaN) or silently "
    "(the log's `no record' values). DAE was not run for the last three targets.",
    "tab:s7", 9, "Dataset & Target & Model & " + " & ".join(NAME[s] for s in pf.ADV_S), rows,
    colspec="lllrrrrrr"))

# ---------------- S8: defences and alarm --------------------------------------------------------
dt = pf.defence_table(root).groupby(["dataset", "training"]).evasion_pct.agg(["mean", "min", "max"]).reset_index()
rows = [[tex(r.dataset), tex(r.training), f"{r['mean']:.2f}", f"{r['min']:.2f}", f"{r['max']:.2f}"]
        for _, r in dt.iterrows()]
if rows:
    parts.append(longtable(
        "Evasion (\\%) of manipulated attack flows at full budget under four training regimes (DT, HGB, XGB "
        "$\\times$ 5 strategies $\\times$ 3 seeds; mean and range over models).",
        "tab:s8", 5, "Dataset & Training & Mean & Min & Max", rows, colspec="llrrr"))
al = pf.alarm_table(root)
rows = [[tex(r.dataset), tex(r.benign_gaps), f1(r.model_fpr_pct), f1(r.alarm_fpr_pct), f3(r.model_recall),
         f3(r.alarm_recall)] for _, r in al.iterrows()]
parts.append(longtable(
    "Log-gap alarm: normal flows flagged (\\%) and attack recall for the model alone and for the model plus an alert "
    "on every flow with a missing value, without and with 10\\% benign gaps.",
    "tab:s9", 6, "Dataset & Benign gaps & FPR model & FPR +alarm & Recall model & Recall +alarm", rows,
    colspec="llrrrr"))

# ---------------- S10: run manifest -------------------------------------------------------------
rows = []
for ds, dname in DS.items():
    for d in sorted(p for p in (root / ds).iterdir() if p.is_dir() and (p / "results.csv").exists()
                    and not pf.left_out(ds, p.name)):
        n = sum(1 for _ in open(d / "results.csv")) - 1
        rows.append([tex(dname), tex(d.name), f"{n:,}"])
parts.append(longtable("Experiment folders and number of runs.", "tab:s10", 3, "Dataset & Experiment & Runs", rows,
                       colspec="llr"))

parts.extend(REV_TABLES)

# ---------------- S20-S26: extended analyses --------------------------------------------------------
rv = Path(a.analyses)


def afile(name):
    """analysis_<name>, or the same file under its earlier rev2_ prefix."""
    f = rv / f"analysis_{name}"
    return f if f.exists() or not (rv / f"rev2_{name}").exists() else rv / f"rev2_{name}"

SN = {"median": "Median", "knn": "KNN", "missforest": "MissForest", "indicator": "Indicator", "native": "Native"}
st = pd.read_csv(afile("silent_table.csv"))
rows = [[tex(r.dataset), r.group, "silent" if r.silent else "visible (NaN)"] + [f3(r[k]) for k in SN]
        for _, r in st.iterrows()]
parts.append(longtable(
    "Visible versus silent loss of an application-layer log in 60\\% of the test flows (TON\\_IoT and "
    "Edge-IIoTset; 5 models, 3 seeds): drop in macro-F1 from complete traffic. Visible: the fields are NaN. "
    "Silent: the same flows carry the log's `no record' values (Zeek's \\texttt{-} and the matching numeric "
    "code), so no gap can be seen. Same random masks in both versions.",
    "tab:s20", 8, "Dataset & Log & Loss & " + " & ".join(SN.values()), rows, colspec="lllrrrrr"))

wt = pd.read_csv(afile("weak_attack_table.csv"))
wt = wt[~wt.target.str.startswith("counts+")]
rows = [[tex(r.dataset), r"\texttt{" + tex(r.target.replace("~struct", " (silent)")) + "}"] + [f1(r[k]) for k in SN]
        for _, r in wt.iterrows()]
parts.append(longtable(
    "Weaker attackers (5 models, 3 seeds, all attack flows manipulated): evasion added (percentage points). "
    "\\texttt{counts}: packet and byte counters suppressed, no model knowledge. Application groups "
    "(capability (i), with 10\\% benign cover): the fields emptied visibly or silently. Benign cover does not "
    "change evasion (it touches normal flows only).",
    "tab:s21", 7, "Dataset & Target & " + " & ".join(SN.values()), rows, colspec="llrrrrr"))

wd = pd.read_csv(afile("window_detection_table.csv"))
wd = wd[~wd.tkind.str.contains("bg")]
rows = []
for (d, tk, W), g in wd.groupby(["dataset", "tkind", "W"]):
    g = g.set_index("strat")
    rows.append([tex(d), tex(tk), f"{W}"] + [f1(g.loc[k, "flow_miss_pct"]) + " / " + f1(g.loc[k, "window_miss_pct"])
                                           if k in g.index else "--" for k in SN])
parts.append(longtable(
    "Flow-level versus window-level detection when the attacker manipulates every attack flow (HGB and XGBoost, "
    "3 seeds). Each cell: attack flows missed (\\%) / attack windows missed (\\%); a window of $W$ seconds "
    "counts as detected if at least one of its attack flows is flagged. Windows are cut on the flow start "
    "time of the test set, whose classes come from separate capture periods, so most attack windows hold "
    "only attack flows.",
    "tab:s22", 8, "Dataset & Target & $W$ (s) & " + " & ".join(SN.values()), rows, colspec="llrrrrrr"))

ga = pd.read_csv(afile("window_gap_alarm.csv"))
CAL = "val" if "calib" in ga and (ga.calib == "val").any() else "test"  # threshold from attack-free validation windows
if "calib" in ga:
    ga = ga[ga.calib == CAL]
g = ga.groupby(["dataset", "W"])[["threshold", "attack_windows_alarmed_pct", "benign_windows_alarmed_pct",
                                  "flow_alarm_benign_fpr_pct"]].mean().reset_index()
rows = [[tex(r.dataset), f"{r.W}", f"{r.threshold:.2f}", f1(r.attack_windows_alarmed_pct),
         f1(r.benign_windows_alarmed_pct), f1(r.flow_alarm_benign_fpr_pct)] for _, r in g.iterrows()]
parts.append(longtable(
    "Window-level gap alarm with 10\\% benign gaps. The alarm fires when a window's share of flows with a "
    "missing value exceeds the 99th percentile of that share in attack-free "
    + ("validation windows with the same benign gaps " if CAL == "val" else "windows in the same scenario without the attacker ")
    + "(threshold). Attack windows alarmed when the attacker suppresses the top-3 features or the primary group of "
    "every attack flow, benign windows alarmed, and, for comparison, the per-flow alarm's false-positive rate "
    "(HGB and XGBoost, 5 strategies, 3 seeds).",
    "tab:s23", 6, "Dataset & $W$ (s) & Threshold & Attack windows (\\%) & Benign windows (\\%) & Per-flow FPR (\\%)",
    rows, colspec="lrrrrr"))

sc = pd.read_csv(afile("small_class_sensitivity.csv"))
rows = [[tex(r.dataset), "all classes" if r.metric == "macro_f1" else "without small classes", tex(r.ranking.replace(" > ", " $>$ ")),
         NAME.get(r.val_pick, r.val_pick), f3(r.regret_rule), f3(r.regret_always_mf)] for _, r in sc.iterrows()]
parts.append(longtable(
    "Sensitivity to classes with fewer than 100 test flows. Small classes: " +
    "; ".join(f"{tex(r.dataset)}: {tex(r.small_classes)}" for _, r in sc[sc.metric == 'macro_f1'].iterrows()) +
    ". Test macro-F1 over the selection grid (5 models, rates 0.2--0.6), imputer ranking, validation choice, and "
    "regret of the choice and of always using MissForest.",
    "tab:s24", 6, "Dataset & Macro-F1 over & Ranking & Chosen & Regret & Always MissForest", rows,
    colspec="llp{5.2cm}lrr"))

pc = pd.read_csv(afile("per_class_f1_mcar40.csv"))
rows = [[tex(r.dataset), tex(r["class"]), f"{int(r.test_flows):,}"] + [f3(r[k]) for k in STRONG]
        for _, r in pc.iterrows()]
parts.append(longtable(
    "Per-class F1 at 40\\% MCAR, models trained on complete data (mean over 5 models and 3 seeds).",
    "tab:s25", 8, "Dataset & Class & Test flows & " + " & ".join(NAME[x] for x in STRONG), rows,
    colspec="llrrrrrr"))

rg = pd.read_csv(afile("training_regimes_knn.csv")).pivot_table(index=["dataset", "regime"], columns="strategy",
                                                                   values="macro_f1").reset_index()
rows = [[tex(r.dataset), tex(r.regime)] + [f3(r[k]) for k in ["median", "knn", "missforest"]] for _, r in rg.iterrows()]
parts.append(longtable(
    "Training regimes with median, KNN and MissForest at deployment: macro-F1 under MCAR at test rates 0.1--0.6 "
    "(DT, HGB and XGBoost, 3 seeds).",
    "tab:s26", 5, "Dataset & Training & Median & KNN & MissForest", rows, colspec="llrrr"))

# ---- additional Edge-IIoTset checks (scripts/edge_checks.py) ----
r2 = Path(a.outputs) / "edgeiiot" / "edge_checks"
PFX = "edge_"
if not r2.exists() and (Path(a.outputs) / "edgeiiot" / "round2").exists():  # earlier folder and file names
    r2, PFX = Path(a.outputs) / "edgeiiot" / "round2", "round2_"
if r2.exists():
    pl = pd.read_csv(r2 / f"{PFX}plateau_by_class.csv", index_col=0)
    sm = json.loads((r2 / f"{PFX}plateau_summary.json").read_text())
    rows = [[tex(c), f"{int(r.test_flows):,}", f"{int(r.missed):,}", f"{int(r.no_info_outside_conn):,}",
             f"{int(r.missed_and_no_info):,}"] for c, r in pl.iterrows()]
    parts.append(longtable(
        "Edge-IIoTset: attack flows missed when the \\texttt{conn} group of every attack flow is suppressed "
        f"(full budget, with and without 10\\% benign gaps), in all {sm['runs']} KNN and MissForest runs (HGB and XGBoost, "
        f"3 seeds; {sm['missed_in_any_run']:,} flows are missed in at least one run). ``No value outside conn'': every field of the "
        "dns, http, ssl and weird groups is empty (missing, the structural code, or Zeek's 0 for an absent log). "
        f"{sm['normal_test_flows_with_no_info_outside_conn_pct']:.1f}\\% of the normal test flows have no value outside conn either.",
        "tab:s29", 5, "Class & Test flows & Missed & No value outside conn & Both", rows, colspec="lrrrr"))
    cl = pd.read_csv(r2 / f"{PFX}symfilter_clean.csv")
    rep = pd.read_csv(r2 / f"{PFX}symfilter_report.csv", index_col=0)
    trees = {t: json.loads((r2 / f"{PFX}{t}_binary_tree.txt").read_text().split("\n")[0]) for t in ("main", "symmetric")}
    rows = [[tex(r.iloc[0]), r.model.upper(), f3(r.macro_f1), f3(r.binary_f1), f"{100 * r.attack_recall:.2f}",
             f"{100 * r.normal_fpr:.2f}"] for _, r in cl.iterrows()]
    rows += [[tex(t if t == "main" else "symmetric filter"), "depth-3 tree", "", "", f"{100 * v['depth3_attack_recall']:.2f}",
              f"{100 * v['depth3_normal_fpr']:.2f}"] for t, v in trees.items()]
    svc = pd.read_csv(r2 / f"{PFX}main_service_by_class.csv", index_col=0)
    mq = svc["mqtt"] if "mqtt" in svc else 0
    parts.append(longtable(
        "Edge-IIoTset on complete traffic, with the background filter applied to the attack captures only (main) and to "
        f"the normal captures too (symmetric filter, which removes {int(rep.loc['all', 'dropped']):,} of "
        f"{int(rep.loc['all', 'normal_flows']):,} normal-capture flows: multicast/broadcast destinations and testbed hosts "
        "to public addresses, mostly DNS, NTP and flows without a service). Mean over 3 seeds; attack recall and normal "
        "flows flagged in \\%. The last rows give a binary depth-3 decision tree, whose first split is the MQTT service: "
        f"{100 * mq.get('normal', 0):.1f}\\% of the normal flows are MQTT and no attack flow is.",
        "tab:s30", 6, "Dataset & Model & Macro-F1 & Binary F1 & Attack recall & Normal flagged", rows, colspec="llrrrr"))

Path(a.out).write_text("\n".join(parts))
print("wrote", a.out, len(parts), "tables")
