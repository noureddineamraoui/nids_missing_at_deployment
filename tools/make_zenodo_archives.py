#!/usr/bin/env python
"""Build the two Zenodo archives from the outputs folder.

  nids_missing_at_deployment_results.zip  every experiment folder the paper uses (results.csv, config.json,
                                           diagnostics.json, reports, summary tables and plots), the datasets' build
                                           metadata and leakage audits, the extended analyses and the Edge-IIoTset checks
  nids_missing_at_deployment_preds.zip    the per-flow predictions (preds/ folders) behind the window-level analyses

Left out: the sanity-check folders (exp_quick, strong_quick, adv_quick), edgeiiot/sens_mismatch (not used in the
paper), the datasets themselves (.parquet, except each preds folder's test_index.parquet), the Edge-IIoTset flows
(except their label report), TON_IoT's raw-data audit (toniot/audit), logs and zip files.

The build stops unless the results files hold exactly the paper's runs (--runs) and check runs (--checks).
Run tools/rename_old_output_names.py --apply first if the folder still has the first, working names.
usage: python tools/make_zenodo_archives.py --outputs <outputs root> --dest <folder> [--work /content]
"""
import argparse
import shutil
import zipfile
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument("--outputs", required=True, type=Path)
ap.add_argument("--dest", required=True, type=Path, help="where the zips go (e.g. a Drive folder)")
ap.add_argument("--work", type=Path, help="local folder to write the zips first (faster than writing to Drive)")
ap.add_argument("--runs", type=int, default=130_574)
ap.add_argument("--checks", type=int, default=33)
ap.add_argument("--dry-run", action="store_true", help="list and count only")
a = ap.parse_args()
OUT = a.outputs
DS = ["toniot", "unswnb15", "cic_iot_diad24", "edgeiiot"]
SKIP_EXP = {"exp_quick", "strong_quick", "adv_quick"}
SKIP_DIRS = {"edgeiiot/sens_mismatch", "edgeiiot/flows", "toniot/audit"}
KEEP_FILES = {"edgeiiot/flows/label_report.csv"}
SKIP_EXT = {".parquet", ".zip", ".log"}
CHECK_DIRS = ("exp_adv_preds_val", "edge_sym/exp_clean")  # the 33 check runs (Tables S25 and S30)

if (OUT / "rev2_round2").exists() or (OUT / "edgeiiot" / "round2").exists():
    raise SystemExit("old folder names found: run tools/rename_old_output_names.py --outputs ... --apply first")


def wanted(rel: Path) -> bool:
    s = rel.as_posix()
    if s in KEEP_FILES:
        return True
    if any(p in SKIP_EXP or p == ".ipynb_checkpoints" for p in rel.parts):
        return False
    if any(s.startswith(d + "/") for d in SKIP_DIRS):
        return False
    if rel.suffix in SKIP_EXT and rel.name != "test_index.parquet":
        return False
    return True


res, prd = [], []
for p in sorted(OUT.rglob("*")):
    rel = p.relative_to(OUT)
    if not p.is_file() or not (rel.parts[0] in DS + ["analyses"] or len(rel.parts) == 1):
        continue
    if wanted(rel):
        (prd if "preds" in rel.parts[:-1] else res).append(rel)

runs = checks = 0
for r in res:
    if r.name == "results.csv":
        n = sum(1 for _ in open(OUT / r, "rb")) - 1
        if any(c in r.as_posix() for c in CHECK_DIRS):
            checks += n
        else:
            runs += n
size = lambda fs: sum((OUT / f).stat().st_size for f in fs) / 1e6  # noqa: E731
print(f"results archive: {len(res):,} files, {size(res):,.1f} MB, {runs:,} runs + {checks} check runs")
print(f"preds archive:   {len(prd):,} files, {size(prd):,.1f} MB")
assert (runs, checks) == (a.runs, a.checks), \
    f"expected {a.runs:,} runs + {a.checks} check runs, found {runs:,} + {checks}: check the folder before uploading"

README_RES = f"""# Missing at Deployment: per-run results

Result files for the paper "Missing at Deployment: A Leakage-Aware Evaluation of Missing Flow Features and Recovery
Strategies for Intrusion Detection in IoT Networks" (N. Amraoui). Code and notebooks:
https://github.com/noureddineamraoui/nids_missing_at_deployment

The {runs:,} experimental runs of the paper are the rows of the results.csv files in this archive, plus {checks} check
runs (exp_adv_preds_val in each dataset folder, edgeiiot/edge_sym/exp_clean) for Tables S25 and S30.

- toniot/, unswnb15/, cic_iot_diad24/, edgeiiot/: one folder per experiment, with results.csv (one row per run),
  config.json (exact settings), diagnostics.json (split sizes, class counts), EXPERIMENT_REPORT.md and summary tables
  and plots; the dataset's build metadata (*.meta.json) and leakage audit (*.audit.md; TON_IoT's in
  toniot/audit_rebuild/); environment_*.txt (software and GPU of each batch of runs).
- cic_iot_diad24/diad_label_check.*: the label check of CIC IoT-DIAD 2024.
- edgeiiot/flows/label_report.csv: how the Edge-IIoTset Zeek flows were labelled, per capture.
- edgeiiot/edge_checks/, edgeiiot/edge_sym/: the additional Edge-IIoTset checks (Tables S29 and S30).
- analyses/: the extended analyses (Tables S22-S28).

The notebooks in the code repository (one per dataset) give the command that made each folder. With this archive
unpacked as out/ (and the predictions archive unpacked into the same folder), notebooks/05_paper_outputs.ipynb or
  python scripts/paper_figures.py --outputs out/ --out paper/
  python scripts/extended_analyses.py --outputs out/ --preds out/ --out out/analyses
  python scripts/make_supplementary.py --outputs out/ --analyses out/analyses --out paper/supplementary_tables.tex
regenerate the paper's figures and tables and the supplement's tables. The datasets are not included; download them
from their providers (see the code repository's README).
"""
README_PRD = """# Missing at Deployment: per-flow predictions

Per-flow predictions (run_experiments.py --save-preds) of the attack and gap experiments, for the window-level
analyses (Tables S24, S25 and S29). Each preds/ folder holds one .npz per run (pred: predicted class index; gap: the
flow has a missing value; adv: the flow was manipulated by the attacker), test_index.parquet (start time and label of
each evaluated flow, in the same order) and classes.json. Unpack into the same folder as
nids_missing_at_deployment_results.zip.
"""
if a.dry_run:
    raise SystemExit(0)
a.dest.mkdir(parents=True, exist_ok=True)
for name, files, readme, comp in [("nids_missing_at_deployment_results.zip", res, README_RES, zipfile.ZIP_DEFLATED),
                                  ("nids_missing_at_deployment_preds.zip", prd, README_PRD, zipfile.ZIP_STORED)]:
    path = (a.work or a.dest) / name
    with zipfile.ZipFile(path, "w", comp) as z:
        z.writestr("README.md", readme)
        for r in files:
            z.write(OUT / r, r.as_posix())
    if a.work:
        shutil.copy(path, a.dest / name)
    print(f"{name}: {path.stat().st_size / 1e6:,.1f} MB -> {a.dest / name}")
