# Reproducing the study

Everything in the paper is produced by this repository from four public datasets. The experiments ran on Google
Colab with a Tesla T4 GPU; a full pass over the four datasets takes several days of GPU time. The per-run results of
every experiment are on Zenodo (see the README), so the figures and tables can be regenerated without rerunning
anything (step 4).

## 1. Data

| Dataset | What to download | Folder (`data/…`) |
|---|---|---|
| TON_IoT | the network dataset's processed Zeek flow CSVs (the folder that contains `Processed_datasets/`) | `toniot` |
| UNSW-NB15 | `UNSW-NB15_1.csv` … `UNSW-NB15_4.csv` (headerless) and `NUSW-NB15_features.csv` | `unswnb15` |
| CIC IoT-DIAD 2024 | the anomaly-detection flow features (CICFlowMeter CSVs, one folder per attack) | `cic_iot_diad24` |
| Edge-IIoTset | *Edge-IIoTset dataset.zip* (DOI 10.21227/mbc1-1h68), unzipped: `Normal traffic/`, `Attack traffic/` | `edgeiiot` |

The notebooks expect a Drive folder `BASE` holding `data/` and `outputs/`; set `BASE` in each notebook's setup cell.

## 2. Notebooks

| Notebook | What it does | Runtime |
|---|---|---|
| `01_toniot` | build, all TON_IoT experiments, the leakage audit by rebuild, the raw-data audit | GPU |
| `02_unsw_nb15` | build and leakage audit, all UNSW-NB15 experiments (with the global time cut) | GPU |
| `03_cic_iot_diad` | label check, build and leakage audit, all CIC IoT-DIAD experiments | GPU |
| `04_edge_iiotset` | Zeek flows from the pcaps, build and leakage audit, all Edge-IIoTset experiments, the Edge-IIoTset checks | CPU for the flows and checks, GPU for the experiments |
| `05_paper_outputs` | extended analyses, figures, main tables, statistical tests, supplementary tables | CPU |
| `06_zenodo_archives` | inventory of the outputs folder and the two Zenodo archives | CPU |

Each dataset notebook follows the paper's order: (1) build and audit; (2) complete-data baselines and the main grid;
(3) strong imputers and imputer selection; (4) training with missing data; (5) attacker-induced missingness,
defences and silent loss; (6) per-flow predictions for the window-level analyses; (7) dataset-specific checks.
Every `run_experiments.py` call appends one row per run to `<folder>/results.csv` and skips the runs already there,
so a cell can be re-run after a disconnect.

## 3. Experiment folders

`python scripts/run_experiments.py --dataset <parquet> --out-dir outputs/<dataset>/<folder> --preset <preset> [options]`.
The notebooks give the exact command of every folder. "GPU" below means `--device cuda --knn-backend torch`.
Runs per dataset: TON_IoT / UNSW-NB15 / CIC IoT-DIAD / Edge-IIoTset.

| Folder | Preset and options | Runs | Used in |
|---|---|---|---|
| `exp_main` | `main`, one call per model (DT, HGB, RF) | 5,904 each | Table 7, Tables S1–S4, S11 |
| `exp_main_gpu` | `main_gpu --device cuda` (XGBoost, MLP) | 3,690 each | Table 7, Tables S1–S4, S11 |
| `exp_random_clean` | `random_clean` (stratified random split, 5 models × 3 seeds) | 15 each | Table 4 |
| `exp_main_random` | `main --split random` (TON_IoT: `--models hgb --seeds 0`; Edge-IIoTset: `--models rf`) | 656 / – / 5,904 / 1,968 | Table S16 (robustness of the rankings) |
| `sens_conn_mcar`, `sens_knn_ref` | presets of the same name (TON_IoT) | 504, 102 | Table S16 (sensitivity checks) |
| `exp_strong` | `strong`: MICE, MissForest, DAE against median and KNN, 5 models | 4,425 each | Figs. 1–5, Tables 4, 6–8, S5–S12, S17, S20, S26–S28 |
| `exp_select` | `select`, then `selection_report.py --val-dir … --test-dir …/exp_strong` | 675 each | Fig. 3, Tables S10, S17, S26 |
| `exp_select_seeds` | `select --models dt hgb xgb --seeds 1 2` (UNSW-NB15: `0 1 2`), GPU | 810 / 1,215 / 810 / 810 | Table S18 |
| `exp_knn_budget` | `strong --strategies knn_2000 knn_5000 knn_20000 --rates 0.2 0.4 0.6`, GPU | 1,215 / 1,215 / – / – | Table S20 |
| `exp_global_clean`, `exp_global_strong`, `exp_global_select` | `--split global` (UNSW-NB15), GPU | 15, 1,575, 405 | Table S19 |
| `exp_train_missing` | `train_missing` (matched rate in training and test) | 432 each | Table S16 |
| `sens_mismatch` | `sens_mismatch` (train at 30%, test at 0–60%) | 630 / 630 / 630 / – | Table S16 |
| `exp_strong_train30` | `strong_train30` | 630 each | Fig. 4, Tables S12, S21, S28 |
| `exp_strong_train30_rows` | `strong_train30_rows` | 504 each | Fig. 4, Tables S12, S21, S28 |
| `exp_strong_train15` | `strong_train30 --inject train@0.15 --strategies median knn missforest dae`, GPU | 504 each | Tables S21, S28 |
| `exp_adv` | `adv` | 3,480 each | Figs. 6, 7, Tables S13–S15, S23 |
| `exp_adv_weak` | `adv_weak --scenarios …` (black box; application-layer fields, visible and silent), GPU, `--save-preds` | 2,880 / 1,440 / 720 / 2,880 | Fig. 6, Tables S13, S23 |
| `exp_adv_defence` | `adv_defence` | 2,250 each | Fig. 7, Table S14 |
| `exp_adv_defence15` | `adv_defence15`, GPU | 1,125 each | Fig. 7, Table S14 |
| `exp_silent` | `silent` (TON_IoT, Edge-IIoTset), GPU | 3,024 / – / – / 3,024 | Table 5, Table S22 |
| `exp_adv_preds` | `adv --models hgb xgb --scenarios … --save-preds`, GPU | 600 each | Tables S24, S25, S29 |
| `exp_gap_preds` | `strong --models hgb xgb --scenarios mcar group:@primary --save-preds`, GPU | 144 each | Table S16 |
| `exp_adv_preds_val` | `adv --models hgb --strategies median --rates 0 --eval-on val --save-preds`, CPU | 6 each (check runs) | Table S25 |
| `edgeiiot/edge_sym/exp_clean` | `main --rates 0 --scenarios mcar --strategies median` on the symmetric-filter build, CPU | 9 (check runs) | Table S30 |

Total: 130,574 runs, plus 33 check runs (`exp_adv_preds_val`, `edge_sym/exp_clean`). Each folder also holds
`config.json` (the exact settings), `diagnostics.json` (split sizes, class counts) and `EXPERIMENT_REPORT.md`.

Other outputs:

| Path | Made by | Used in |
|---|---|---|
| `<dataset>/<name>.meta.json`, `<name>.audit.md` | `build_dataset.py` | Table 2 |
| `toniot/audit_rebuild/` | `build_dataset.py` (rebuild of TON_IoT with the audit, row-identical) | Table 2 |
| `cic_iot_diad24/diad_label_check.*` | `diad_label_check.py` | Section 3 (CIC IoT-DIAD labels) |
| `edgeiiot/flows/label_report.csv` | `edge_zeek_flows.py` | Section 3 (Edge-IIoTset labels) |
| `edgeiiot/edge_checks/` | `edge_checks.py` and notebook 04, section 7 | Tables S29, S30 |
| `analyses/analysis_*.csv` | `extended_analyses.py` | Tables S22–S28 |
| `environment_*.txt` | `env_report.py` | Section 3.11 (software versions) |

The short sanity-check runs made before each grid (`exp_quick`, `strong_quick`, `adv_quick`) and Edge-IIoTset's
`sens_mismatch` are not part of the results.

## 4. Figures, tables and statistics

With the outputs folder (or both Zenodo archives unpacked into one folder) as `out/`:

```bash
python scripts/extended_analyses.py --outputs out/ --preds out/ --out out/analyses
python scripts/paper_figures.py --outputs out/ --out paper/
python scripts/make_supplementary.py --outputs out/ --analyses out/analyses --out paper/supplementary_tables.tex
```

`paper_figures.py` writes `fig1`–`fig7` (PNG and PDF, full page width), the main tables (CSV) and `TABLES.md`.
Statistical tests: runs are aggregated into (model, scenario) blocks; Friedman tests across the five imputers per
dataset; Wilcoxon signed-rank tests against KNN on the blocks with Holm correction; 95% CIs from a bootstrap that
resamples whole scenarios (4,000 resamples, seed 0). Notebook `05_paper_outputs` runs the three commands.

## 5. Environment

`python scripts/env_report.py > outputs/<dataset>/environment_main.txt` records the package and GPU versions once
per runtime; requirements are in `requirements.txt`.

## Known sources of variation

- **KNN backend:** on a GPU runtime KNN imputation runs in PyTorch (float32); on a CPU runtime scikit-learn is used.
  On tie-heavy flood traffic (CIC IoT-DIAD) the two pick different tied neighbours (HGB −0.023 macro-F1 on average).
  The imputer experiments all used the PyTorch backend; compare strategies within a run.
- **GPU non-determinism:** XGBoost (CUDA) and the MLP can differ in the third decimal between runs.
- **HGB on CIC IoT-DIAD** is seed-sensitive (clean macro-F1 0.747 / 0.805 / 0.802).
