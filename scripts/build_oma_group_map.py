#!/usr/bin/env python
"""Build an accession -> OMA-group TSV for a FoldTree2 HDF5 dataset.

Resolves every struct key (accession) against the local OMA server database
via pyoma and writes:

  <out>.tsv           accession <TAB> group   (group 0 = OMA-known, ungrouped)
  <out>.summary.json  coverage stats + timing

Unresolvable accessions (InvalidId etc.) are omitted from the TSV; the
training-side loader (foldtree2/src/training/training_protocol.py:
load_oma_group_map) treats missing/0 entries as singletons, so partial
coverage degrades gracefully instead of failing.

Accessions prefixed 'addH_' are retried with the prefix stripped (the FoldTree2
datasets contain both forms for some accessions).

Example:
    python scripts/build_oma_group_map.py \
        --dataset /mnt/data2/datasets/ft2_train_half.h5 \
        --out runs/oma_groups/ft2_train_half_oma_groups.tsv
"""
import argparse
import json
import time
from collections import Counter

import h5py


def resolve_one(db, acc):
    """Return (group, error_kind). group is None on failure."""
    from pyoma.browser.models import ProteinEntry
    candidates = [acc]
    if acc.startswith('addH_'):
        candidates.append(acc[len('addH_'):])
    last_err = None
    for cand in candidates:
        try:
            nr = db.id_resolver.search_xrefs(cand)
            return ProteinEntry.from_entry_nr(db, nr).oma_group, None
        except Exception as exc:  # InvalidId, resolution errors, ...
            last_err = type(exc).__name__
    return None, last_err or 'Unknown'


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--dataset', default='/mnt/data2/datasets/ft2_train_half.h5')
    ap.add_argument('--oma-db', default='/mnt/data2/OMA/OmaServer.May2026.h5')
    ap.add_argument('--out', required=True, help='output TSV path (summary -> <out>.summary.json)')
    ap.add_argument('--limit', type=int, default=0, help='only resolve the first N accessions (smoke)')
    args = ap.parse_args()

    t0 = time.time()
    from pyoma.browser.db import Database
    db = Database(args.oma_db)
    print(f'oma db open: {time.time() - t0:.1f}s', flush=True)

    with h5py.File(args.dataset, 'r', locking=False) as f:
        accs = sorted(f['structs'].keys())
    if args.limit:
        accs = accs[:args.limit]
    print(f'accessions to resolve: {len(accs)}', flush=True)

    groups = {}
    err_kinds = Counter()
    t1 = time.time()
    for i, acc in enumerate(accs):
        g, err = resolve_one(db, acc)
        if err is None:
            groups[acc] = int(g)
        else:
            err_kinds[err] += 1
        if (i + 1) % 200 == 0:
            dt = time.time() - t1
            print(f'  {i + 1}/{len(accs)} resolved, {dt:.0f}s elapsed '
                  f'({dt / (i + 1):.3f}s/ac, ETA {(len(accs) - i - 1) * dt / (i + 1) / 60:.1f} min)',
                  flush=True)
    dt = time.time() - t1

    import os
    os.makedirs(os.path.dirname(args.out) or '.', exist_ok=True)
    with open(args.out, 'w') as fh:
        fh.write('# accession\toma_group\n')
        for acc in accs:
            if acc in groups:
                fh.write(f'{acc}\t{groups[acc]}\n')

    size_counter = Counter(groups.values())
    summary = {
        'dataset': args.dataset,
        'oma_db': args.oma_db,
        'n_accessions': len(accs),
        'n_resolved': len(groups),
        'hit_rate': round(len(groups) / max(len(accs), 1), 4),
        'error_kinds': dict(err_kinds),
        'n_distinct_groups': len(size_counter),
        'n_zero_group': size_counter.get(0, 0),
        'top_group_sizes': size_counter.most_common(10),
        'timing_s': round(dt, 1),
        's_per_accession': round(dt / max(len(accs), 1), 4),
    }
    with open(args.out + '.summary.json', 'w') as fh:
        json.dump(summary, fh, indent=2)
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == '__main__':
    main()