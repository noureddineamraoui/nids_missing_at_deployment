#!/usr/bin/env python
"""Give the outputs that still carry their first, working names the names the code now writes (run once).

  rev2_round2/              -> analyses/                 rev2_<x>.csv   -> analysis_<x>.csv
  edgeiiot/round2/          -> edgeiiot/edge_checks/     round2_<x>     -> edge_<x>
  <dataset>/ENVIRONMENT.txt -> <dataset>/environment_main.txt
  ENVIRONMENT_revision.txt          -> environment_extended_1.txt   (global time cut, 15% training, KNN budget, seeds)
  ENVIRONMENT_major_revision.txt    -> environment_extended_2.txt   (silent loss, weaker attackers, predictions, 15% defence)

Only names change; no file content is touched. Without --apply it prints what it would do.
usage: python tools/rename_old_output_names.py --outputs <outputs root> [--apply]
"""
import argparse
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument("--outputs", required=True, type=Path)
ap.add_argument("--apply", action="store_true")
a = ap.parse_args()
O = a.outputs
moves = []


def folder(old, new, prefix_old, prefix_new):
    if not old.exists():
        return
    if new.exists():
        raise SystemExit(f"both {old} and {new} exist: merge them by hand first")
    moves.append((old, new))
    for f in sorted(old.iterdir()):
        if f.name.startswith(prefix_old):
            moves.append((new / f.name, new / (prefix_new + f.name[len(prefix_old):])))


folder(O / "rev2_round2", O / "analyses", "rev2_", "analysis_")
folder(O / "edgeiiot" / "round2", O / "edgeiiot" / "edge_checks", "round2_", "edge_")
for ds in ["toniot", "unswnb15", "cic_iot_diad24", "edgeiiot"]:
    if (O / ds / "ENVIRONMENT.txt").exists():
        moves.append((O / ds / "ENVIRONMENT.txt", O / ds / "environment_main.txt"))
for old, new in [("ENVIRONMENT_revision.txt", "environment_extended_1.txt"),
                 ("ENVIRONMENT_major_revision.txt", "environment_extended_2.txt")]:
    if (O / old).exists():
        moves.append((O / old, O / new))

for src, dst in moves:
    print(("" if a.apply else "would rename ") + f"{src.relative_to(O)} -> {dst.relative_to(O)}")
    if a.apply:
        if dst.exists():
            raise SystemExit(f"{dst} exists already")
        src.rename(dst)
print(f"{len(moves)} renames" + ("" if a.apply else " (dry run: add --apply)") if moves else "nothing to rename")
