# Missing at Deployment

Code for the paper **“Missing at Deployment: A Leakage-Aware Evaluation of Missing Flow Features and Recovery
Strategies for Intrusion Detection in IoT Networks”** (N. Amraoui, LIAM, University of M'Sila; submitted to
*Computer Networks*).

Flow-based intrusion detectors are trained on complete flow records. In deployment, values go missing: exporters,
collectors and log streams fail, and an attacker can suppress fields of their own flows. This repository builds the
datasets, injects missing values, applies recovery strategies, trains the detectors and produces every figure and
table in the paper.

## What the study covers

- **Four public datasets with flow timestamps:** TON_IoT, Edge-IIoTset (rebuilt here as Zeek flows from its packet
  captures), UNSW-NB15 and CIC IoT-DIAD 2024.
- **A leakage-aware protocol:** deduplication, a per-class chronological 70/15/15 split, a leakage audit
  (identifiers, timestamps, behaviour) and label checks for datasets labelled by capture.
- **Six missingness mechanisms:** MCAR, MNAR, loss of a feature group (visible as `NaN` or *silent*, written as
  Zeek's “no record” values), bursts, permanent feature loss, and attacker-induced suppression.
- **Recovery strategies:** mean, median, hot-deck, LOCF, missing-value indicators, native handling, drop-and-retrain,
  KNN, MICE, MissForest and a denoising autoencoder.
- **Five classifiers:** decision tree, random forest, histogram gradient boosting, XGBoost and an MLP.
- **Defences and measures:** imputer selection by masked validation, training with random gaps, a per-flow and a
  per-window log-gap alarm, and detection per time window.

## Repository layout

```
src/toniot_study/      library code
  datasets.py            dataset specifications (columns, feature groups, labels)
  dataset.py             build: dedup, per-class cap, chronological split, metadata
  dataset_audit.py       leakage and signal audit written with each build
  missingness.py         missingness mechanisms, attacker targets, silent (~struct) loss
  recovery.py            simple strategies and the encoder
  strong_imputers.py     MICE, MissForest, DAE; gpu.py: PyTorch KNN
  models.py              DT, RF, HGB, XGBoost, MLP
  experiments.py         experiment runner and presets
scripts/
  build_dataset.py       build a study dataset (+ leakage audit)
  run_experiments.py     run a preset; resumable, appends to results.csv
  selection_report.py    imputer selection by masked validation
  diad_label_check.py    label check for CIC IoT-DIAD
  edge_zeek_flows.py     Edge-IIoTset pcaps -> Zeek flows -> labelled CSVs
  edge_checks.py         Edge-IIoTset checks: the conn plateau, the background filter, class separation
  extended_analyses.py   silent loss, weaker attackers, window-level detection, small classes, training regimes
  paper_figures.py       figures, main tables and statistical tests
  make_supplementary.py  the supplement's tables (S1-S30)
  env_report.py          record package and GPU versions
  run_audit.py           TON_IoT raw-data inventory and audit
tools/
  inventory_outputs.py, rename_old_output_names.py, make_zenodo_archives.py   the Zenodo archives
  make_mock_toniot.py    a small synthetic TON_IoT-like dataset for testing
notebooks/             Colab notebooks: one per dataset (01-04), paper outputs (05), Zenodo archives (06)
REPRODUCE.md           every experiment folder with its preset, run count and the figures and tables it feeds
```

## Installation

Tested with Python 3.13 (the versions used for the paper are listed in its Methods section).

```bash
git clone https://github.com/noureddineamraoui/nids_missing_at_deployment.git
cd nids_missing_at_deployment
pip install -r requirements.txt
export PYTHONPATH=$PWD/src
```

PyTorch is needed for the GPU KNN, the DAE and the MLP (it is preinstalled on Colab). Building Edge-IIoTset also
needs [Zeek](https://zeek.org) (notebook 04 installs it on Colab).

All experiments in the paper ran on Google Colab with a Tesla T4 GPU; the notebooks are written for Colab and Google
Drive but the scripts run anywhere.

## Data

The datasets are not redistributed here. Download them from their providers:

| Dataset | What to download |
|---|---|
| [TON_IoT](https://research.unsw.edu.au/projects/toniot-datasets) | network dataset, processed Zeek flow CSVs |
| [UNSW-NB15](https://research.unsw.edu.au/projects/unsw-nb15-dataset) | `UNSW-NB15_1.csv` … `UNSW-NB15_4.csv` |
| [CIC IoT-DIAD 2024](https://www.unb.ca/cic/datasets/iot-diad-2024.html) | anomaly-detection flow features (CICFlowMeter CSVs) |
| [Edge-IIoTset](https://doi.org/10.21227/mbc1-1h68) | the packet captures (`Normal traffic/`, `Attack traffic/` with their per-attack CSVs) |

## Quick start

Build a dataset, then run a small experiment on it:

```bash
# 1. dedup, cap 50,000 flows per class, chronological split, leakage audit
python scripts/build_dataset.py --dataset toniot --data-root /path/to/ton_iot \
    --out out/toniot/toniot_nf_cap50k.parquet

# 2. a quick experiment (resumable; results go to out/toniot/exp_quick/results.csv)
python scripts/run_experiments.py --dataset out/toniot/toniot_nf_cap50k.parquet \
    --out-dir out/toniot/exp_quick --preset quick
```

Each build writes `<name>.meta.json` and `<name>.audit.md` next to the parquet file. Dataset names for
`--dataset` are `toniot`, `unsw_nb15`, `cic_diad_clean` (run `diad_label_check.py` first) and `edgeiiot`
(build the flows first with `edge_zeek_flows.py`, see notebook 04).

Useful options of `run_experiments.py`:

| Option | Meaning |
|---|---|
| `--preset` | `main`, `main_gpu`, `strong`, `select`, `adv`, `adv_defence`, `silent`, `adv_weak`, … (see `experiments.py`) |
| `--models`, `--seeds`, `--rates`, `--strategies` | override the preset |
| `--scenarios` | e.g. `mcar`, `mnar`, `group:@primary`, `burst`, `feature:@k1`, `adv:top3+bg0.1`, `adv:counts`; add `~struct` for silent loss (`group:dns~struct`) |
| `--inject` | where gaps go: `test`, `both`, `train@0.3`, `train@0.3/rows0.5/mcar` |
| `--split` | `chrono` (default), `random` or `global` |
| `--device`, `--knn-backend` | `cuda` and `torch` reproduce the paper's GPU runs |
| `--save-preds` | write per-flow predictions for window-level analysis |

## Per-run results

The result files of all 130,574 runs (and 33 additional check runs) are archived separately on Zenodo:
[doi:10.5281/zenodo.25056858](https://doi.org/10.5281/zenodo.25056858). The archive holds one folder per dataset, one experiment folder per
preset (`results.csv`, one row per run, with `config.json` and `diagnostics.json`), the datasets' build metadata and
leakage audits, the extended analyses and the Edge-IIoTset checks. The per-flow predictions used for the window-level
analyses are in a second file of the same record. With them, every figure and table can be regenerated without
rerunning the experiments (step 3 below).

## Reproducing the paper

1. Download the datasets (above) into a Drive folder `data/`.
2. Run the dataset notebooks `01_toniot`, `02_unsw_nb15`, `03_cic_iot_diad` and `04_edge_iiotset` on Colab. Each
   builds its dataset (with the leakage audit) and runs that dataset's experiments in the paper's order; cells
   resume after a disconnect. [`REPRODUCE.md`](REPRODUCE.md) lists every experiment folder with its preset, run
   count and the figures and tables it feeds.
3. Produce the figures and tables (notebook `05_paper_outputs`, or):

```bash
python scripts/extended_analyses.py --outputs out/ --preds out/ --out out/analyses
python scripts/paper_figures.py --outputs out/ --out paper/
python scripts/make_supplementary.py --outputs out/ --analyses out/analyses --out paper/supplementary_tables.tex
```

`out/` is the outputs folder written by the notebooks, or both Zenodo archives unpacked into one folder: one folder
per dataset (`toniot`, `unswnb15`, `cic_iot_diad24`, `edgeiiot`) with the experiment folders and the build metadata.
Statistical tests aggregate runs into (model, scenario) blocks: Friedman tests across imputers, Wilcoxon signed-rank
tests against KNN with Holm correction, and 95% intervals from a bootstrap over scenarios.

Notebook `06_zenodo_archives` builds the two archives from the outputs folder. Known sources of variation (KNN
backend, GPU non-determinism, seed-sensitive models) are listed at the end of `REPRODUCE.md`. Record your environment
with `python scripts/env_report.py`.

## Citation

If you use this code, please cite the paper (details will be updated on publication):

```bibtex
@article{Amraoui_MissingAtDeployment,
  author  = {Amraoui, Noureddine},
  title   = {Missing at Deployment: A Leakage-Aware Evaluation of Missing Flow Features and Recovery
             Strategies for Intrusion Detection in {IoT} Networks},
  journal = {Computer Networks},
  note    = {Submitted},
  year    = {2026}
}
```

Please also cite the datasets you use, as their providers request.

## AI assistance

The experimental and analysis code, including the statistical tests and the scripts that generate the figures and
tables, was developed with the assistance of Claude Opus 5.5 (Anthropic), as disclosed in Section 3.11 of the paper.
All AI-generated suggestions incorporated into the code were reviewed and tested by the author, who independently
executed all experiments and verified the results. All reported numerical results, figures and statistical tests are
generated from the released scripts and result files and are reproducible without the use of AI tools. No AI tool was
used to generate or modify the experimental data.

## Contact

Noureddine Amraoui, Laboratory of Informatics and Its Applications of M'Sila (LIAM), University of M'Sila, Algeria.
