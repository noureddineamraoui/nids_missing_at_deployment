#!/usr/bin/env python
"""Additional Edge-IIoTset checks (Tables S29 and S30 of the supplement).

  plateau   Which attack flows stay missed when the whole conn group is suppressed (the 37.7-point floor),
            and whether they carry any information outside conn.
  symfilter Apply the attack-capture background filter (multicast / broadcast destinations, a testbed
            host to a public IPv4 address) to the normal captures too, and write a flows folder that
            build_dataset.py can read.
  separate  What separates normal from attack flows: service / proto / conn_state per class, and the
            rules of a depth-3 binary decision tree.

usage:
  python scripts/edge_checks.py plateau   --parquet <edge parquet> --preds <exp_adv_preds>/preds --out <dir>
  python scripts/edge_checks.py symfilter --flows <flows dir> --raw <Edge-IIoTset folder> --out <new flows dir>
                                         [--report <csv>]  (default: <new flows dir>/../edge_symfilter_report.csv)
  python scripts/edge_checks.py separate  --parquet <edge parquet> [--parquet2 <other parquet>] --out <dir>
"""
import argparse
import json
import os
import shutil
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
TARGET, SPLIT = "type", "split_chrono"


def meta_of(parquet: Path) -> dict:
    m = Path(str(parquet).replace(".parquet", ".meta.json"))
    return json.loads(m.read_text())


def empty_cell(s: pd.Series) -> np.ndarray:
    """True where a field holds no information: NaN, the structural code (-1 / '-'), or Zeek's 0 for an
    absent numeric dns / http field (TON_IoT convention, kept by edge_zeek_flows.py)."""
    if isinstance(s.dtype, pd.CategoricalDtype) or s.dtype == object:
        v = s.astype(str).str.strip().str.lower()
        return (s.isna() | v.isin(["-", "", "nan", "none"])).to_numpy()
    return (s.isna() | s.isin([-1.0, 0.0])).to_numpy()


def plateau(a):
    df = pd.read_parquet(a.parquet); meta = meta_of(a.parquet)
    feats = meta["numeric_features"] + meta["categorical_features"]
    other = [c for c in feats if meta["group_of"].get(c) != "conn"]
    te = df[df[SPLIT] == "test"]; tr = df[df[SPLIT] == "train"]
    idx = pd.read_parquet(Path(a.preds) / "test_index.parquet")
    assert len(idx) == len(te) and np.allclose(idx.ts.to_numpy(), te.ts.to_numpy()), "test order differs from the preds"
    cls = json.loads((Path(a.preds) / "classes.json").read_text()); normal = cls.index("normal")
    att = (te[TARGET].astype(str) != "normal").to_numpy()

    # flows missed under full conn suppression by every KNN / MissForest run
    miss = []
    for f in Path(a.preds).glob("*.npz"):
        _, seed, scen, rate, model, strat = f.stem.split("__")
        if scen in ("adv_conn", "adv_conn+bg0.1") and float(rate) == 1.0 and strat in ("knn", "missforest"):
            z = np.load(f); miss.append((z["pred"] == normal) & z["adv"].astype(bool))
    assert miss, "no full-budget conn runs in the preds folder"
    miss_all, miss_any = np.logical_and.reduce(miss), np.logical_or.reduce(miss)

    # information outside conn
    empty = np.column_stack([empty_cell(te[c]) for c in other]).all(axis=1)
    empty_tr = np.column_stack([empty_cell(tr[c]) for c in other]).all(axis=1)
    sig = lambda d: d[other].astype(str).agg("|".join, axis=1)  # noqa: E731
    s_tr, s_te = sig(tr), sig(te)
    maj = pd.crosstab(s_tr, tr[TARGET].astype(str)).idxmax(axis=1)
    maj_te = s_te.map(maj).fillna("unseen").to_numpy()

    out = pd.DataFrame({"class": te[TARGET].astype(str).to_numpy(), "missed_all_runs": miss_all, "missed_any_run": miss_any,
                        "no_info_outside_conn": empty, "outside_conn_vector_mostly_normal_in_train": maj_te == "normal"})
    per = out[att].groupby("class").agg(test_flows=("class", "size"), missed=("missed_all_runs", "sum"),
                                        no_info_outside_conn=("no_info_outside_conn", "sum"),
                                        vector_mostly_normal=("outside_conn_vector_mostly_normal_in_train", "sum"))
    per["missed_and_no_info"] = out[att & miss_all].groupby("class").no_info_outside_conn.sum()
    per = per.fillna(0).astype(int).sort_values("missed", ascending=False)
    per.loc["all attack"] = per.sum()
    O = Path(a.out); O.mkdir(parents=True, exist_ok=True)
    per.to_csv(O / "edge_plateau_by_class.csv")
    nrm = out[~att]
    summary = dict(
        runs=len(miss), attack_flows=int(att.sum()), missed_in_all_runs=int(miss_all[att].sum()),
        missed_in_any_run=int(miss_any[att].sum()),
        missed_pct=round(100 * miss_all[att].mean(), 2),
        missed_with_no_info_outside_conn=int((miss_all & empty)[att].sum()),
        missed_whose_vector_is_mostly_normal_in_train=int((miss_all & (maj_te == "normal"))[att].sum()),
        not_missed_with_no_info_outside_conn=int((~miss_any & empty)[att].sum()),
        normal_test_flows_with_no_info_outside_conn_pct=round(100 * nrm.no_info_outside_conn.mean(), 2),
        train_flows_with_no_info_outside_conn=int(empty_tr.sum()),
        train_share_normal_among_them_pct=round(100 * float((tr[TARGET].astype(str)[empty_tr] == "normal").mean()), 2)
        if empty_tr.any() else None,
        fields_outside_conn=other)
    (O / "edge_plateau_summary.json").write_text(json.dumps(summary, indent=1))
    print(per.to_string()); print(json.dumps({k: v for k, v in summary.items() if k != "fields_outside_conn"}, indent=1))


def symfilter(a):
    import edge_zeek_flows as ez
    raw, src, dst = Path(a.raw), Path(a.flows), Path(a.out)
    normal_stems = {p.stem for p in raw.rglob("*.pcap")
                    if not ("attack" in str(p.parent).lower() or p.stem.lower().endswith("_attack"))}
    print(len(normal_stems), "normal pcaps:", sorted(normal_stems))
    dst.mkdir(parents=True, exist_ok=True)
    rep = []
    for f in sorted(src.glob("edge_flows_*.csv")):
        pc = pd.read_csv(f, usecols=["pcap"], dtype=str).pcap
        out = dst / f.name
        if out.exists() or out.is_symlink():  # left over from an earlier run (a dangling link counts too)
            out.unlink()
        if not pc.isin(normal_stems).any():
            shutil.copyfile(f, out)  # unchanged attack capture (a copy: links into Drive can dangle)
            continue
        tmp = dst / (f.name + ".part")
        tmp.unlink(missing_ok=True)
        for k, ch in enumerate(pd.read_csv(f, dtype=str, chunksize=250_000)):
            isn = ch.pcap.isin(normal_stems).to_numpy()
            grp = ch.dst_ip.map(ez.is_group_addr).to_numpy()
            pub = ez.outbound_internet(ch)
            drop = isn & (grp | pub)
            rep.append(pd.DataFrame({"file": f.name, "service": ch.service[isn], "group_addr": grp[isn], "to_public": pub[isn],
                                     "dropped": drop[isn]}))
            ch[~drop].to_csv(tmp, mode="a", header=(k == 0), index=False)
        tmp.rename(dst / f.name)
    r = pd.concat(rep)
    s = r.groupby("service").agg(normal_flows=("dropped", "size"), dropped=("dropped", "sum"))
    s.loc["all"] = s.sum()
    rp = Path(a.report) if a.report else dst.parent / "edge_symfilter_report.csv"
    rp.parent.mkdir(parents=True, exist_ok=True)
    s.to_csv(rp)
    print(s.sort_values("normal_flows", ascending=False).to_string())


def separate(a):
    from sklearn.tree import DecisionTreeClassifier, export_text
    O = Path(a.out); O.mkdir(parents=True, exist_ok=True)
    for tag, p in [("main", a.parquet), ("symmetric", a.parquet2)]:
        if not p:
            continue
        df = pd.read_parquet(p); meta = meta_of(p)
        y = df[TARGET].astype(str)
        for col in ["service", "proto", "conn_state"]:
            t = pd.crosstab(y, df[col].astype(str), normalize="index").round(3)
            t.insert(0, "flows", y.value_counts()); t.to_csv(O / f"edge_{tag}_{col}_by_class.csv")
        num = [c for c in meta["numeric_features"]]
        X = df[num].fillna(-1).copy()
        for col in meta["categorical_features"]:
            X = X.join(pd.get_dummies(df[col].astype(str), prefix=col, dtype=np.uint8))
        tr = (df[SPLIT] == "train").to_numpy(); te = (df[SPLIT] == "test").to_numpy()
        yb = (y != "normal").to_numpy()
        dt = DecisionTreeClassifier(max_depth=3, class_weight="balanced", random_state=0).fit(X[tr], yb[tr])
        pr = dt.predict(X[te])
        res = dict(dataset=tag, depth3_attack_recall=float(pr[yb[te]].mean()), depth3_normal_fpr=float(pr[~yb[te]].mean()),
                   n_test=int(te.sum()))
        rules = export_text(dt, feature_names=list(X.columns))
        (O / f"edge_{tag}_binary_tree.txt").write_text(json.dumps(res) + "\n\n" + rules)
        print(tag, res); print(rules)


ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
sub = ap.add_subparsers(dest="cmd", required=True)
p1 = sub.add_parser("plateau"); p1.add_argument("--parquet", required=True); p1.add_argument("--preds", required=True)
p1.add_argument("--out", required=True)
p2 = sub.add_parser("symfilter"); p2.add_argument("--flows", required=True); p2.add_argument("--raw", required=True)
p2.add_argument("--out", required=True); p2.add_argument("--report")
p3 = sub.add_parser("separate"); p3.add_argument("--parquet", required=True); p3.add_argument("--parquet2")
p3.add_argument("--out", required=True)
a = ap.parse_args()
{"plateau": plateau, "symfilter": symfilter, "separate": separate}[a.cmd](a)
