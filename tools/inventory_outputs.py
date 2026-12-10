#!/usr/bin/env python
"""Inventory of an outputs folder: one row per folder with its files, size, results.csv rows and .npz files.

usage: python tools/inventory_outputs.py --outputs <outputs root> [--out-dir <folder>]
Writes outputs_inventory.csv and outputs_inventory.txt (a readable tree) to --out-dir (default: the parent of
<outputs root>) and prints the text version. It only reads; nothing is changed or moved.
"""
import argparse
import os
from collections import Counter, defaultdict
from pathlib import Path

import pandas as pd

ap = argparse.ArgumentParser()
ap.add_argument("--outputs", required=True, type=Path)
ap.add_argument("--out-dir", type=Path)
ap.add_argument("--max-depth", type=int, default=4, help="deeper folders are summed into their ancestor at this depth")
a = ap.parse_args()
OUT = a.outputs
DEST = a.out_dir or OUT.parent
DEST.mkdir(parents=True, exist_ok=True)
MAX_DEPTH = a.max_depth

def mb(b):
    return f'{b / 1e6:,.1f} MB'

rows = []
agg = defaultdict(lambda: dict(files=0, bytes=0, ext=Counter(), runs=0, npz=0, links=0))
for root, dirs, files in os.walk(OUT, followlinks=False):
    rel = Path(root).relative_to(OUT)
    key = Path(*rel.parts[:MAX_DEPTH]) if rel.parts else Path('.')
    a = agg[key]
    for d in dirs:
        if os.path.islink(os.path.join(root, d)):
            a['links'] += 1
    for f in files:
        p = Path(root) / f
        try:
            st = p.lstat()
        except OSError:
            continue
        if p.is_symlink():
            a['links'] += 1
            continue
        a['files'] += 1
        a['bytes'] += st.st_size
        ext = ''.join(p.suffixes[-2:]) if p.suffix in ('.gz', '.zip') else p.suffix
        a['ext'][ext or '(none)'] += 1
        if f == 'results.csv':
            try:
                a['runs'] += sum(1 for _ in open(p, 'rb')) - 1
            except OSError:
                pass
        if f.endswith('.npz'):
            a['npz'] += 1

for key, a in sorted(agg.items(), key=lambda kv: str(kv[0])):
    rows.append(dict(folder=str(key), depth=len(key.parts), files=a['files'], size_mb=round(a['bytes'] / 1e6, 2),
                     results_rows=a['runs'], npz_files=a['npz'], links=a['links'],
                     extensions='; '.join(f'{e} {n}' for e, n in a['ext'].most_common(8))))
inv = pd.DataFrame(rows)
inv.to_csv(DEST / 'outputs_inventory.csv', index=False)

# readable tree: totals per top-level folder, then each subfolder
lines = [f'OUT = {OUT}',
         f'total: {inv.files.sum():,} files, {mb(inv.size_mb.sum() * 1e6)}, results.csv rows {inv.results_rows.sum():,}, '
         f'npz {inv.npz_files.sum():,}', '']
inv['top'] = inv.folder.str.split('/').str[0]
for top, g in inv.groupby('top', sort=True):
    lines.append(f'[{top}]  {g.files.sum():,} files, {mb(g.size_mb.sum() * 1e6)}, runs {g.results_rows.sum():,}, npz {g.npz_files.sum():,}')
    for _, r in g.iterrows():
        if r.folder == top:
            lines.append(f'    (files directly here) {r.files} files, {mb(r.size_mb * 1e6)}: {r.extensions}')
        else:
            lines.append(f'    {"  " * (r.depth - 2)}{r.folder[len(top) + 1:]}: {r.files} files, {mb(r.size_mb * 1e6)}'
                         + (f', runs {r.results_rows:,}' if r.results_rows else '') + (f', npz {r.npz_files}' if r.npz_files else '')
                         + (f', links {r.links}' if r.links else '') + f'  [{r.extensions}]')
    lines.append('')
# the 40 largest single files, to spot anything that should not be archived (datasets, scratch)
big = []
for root, _, files in os.walk(OUT):
    for f in files:
        p = Path(root) / f
        if not p.is_symlink():
            try:
                big.append((p.stat().st_size, str(p.relative_to(OUT))))
            except OSError:
                pass
lines.append('largest files:')
lines += [f'    {mb(s):>12}  {p}' for s, p in sorted(big, reverse=True)[:40]]
txt = '\n'.join(lines)
(DEST / 'outputs_inventory.txt').write_text(txt)
print(txt)
print('\nwritten:', DEST / 'outputs_inventory.csv', 'and', DEST / 'outputs_inventory.txt')
