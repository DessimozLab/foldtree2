#!/usr/bin/env python
"""P2-3 feasibility analysis: can a family-aware contrastive term work at bs=8?

Reads the OMA-group TSV produced by scripts/build_oma_group_map.py and answers:
  1. Coverage — hit rate overall and by accession prefix (TrEMBL A0A* gap).
  2. Group sizes — how many structs sit in usable (size >= 2) OMA groups.
  3. Batch co-occurrence — simulated random batches of 8 (training regime):
     fraction of batches containing >= 1 same-group pair, and the pair-count
     distribution. Low co-occurrence => contrastive training needs
     group-aware batching, not just a loss term.

Usage:
    python scripts/analyze_oma_groups.py TSV [--summary SUMMARY.json]
                                             [--batch-size 8] [--seed 0]
                                             [--json OUT.json]
"""

import argparse
import json
import random
import re
from collections import Counter, defaultdict


def load_tsv(path):
    """-> {accession: group_id or None}; skips '#' comments and unparseables."""
    mapping = {}
    with open(path) as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith('#'):
                continue
            parts = line.split('\t')
            if len(parts) != 2:
                continue
            acc, grp = parts
            try:
                g = int(grp)
            except ValueError:
                g = None
            mapping[acc] = g if (g is not None and g > 0) else None
    return mapping


def prefix_of(acc):
    if acc.startswith('A0A'):
        return 'A0A'  # TrEMBL cascade — the accession class missing from OMA releases
    m = re.match(r'^([A-Za-z]+)', acc)
    return m.group(1) if m else '?'


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('tsv')
    ap.add_argument('--summary', help='build_oma_group_map.py summary JSON (optional)')
    ap.add_argument('--batch-size', type=int, default=8)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--json', help='write full results to this path')
    args = ap.parse_args()

    mapping = load_tsv(args.tsv)
    n = len(mapping)
    if n == 0:
        print(f'ERROR: {args.tsv} has no usable rows — is the build job still running?')
        return 1
    mapped = {a: g for a, g in mapping.items() if g is not None}
    print(f'structs: {n} | mapped to OMA group>0: {len(mapped)} '
          f'({100.0 * len(mapped) / n:.1f}%) | singleton/unmapped: {n - len(mapped)}')

    # 1. coverage by prefix
    by_prefix = defaultdict(lambda: [0, 0])  # prefix -> [total, mapped]
    for a, g in mapping.items():
        p = prefix_of(a)
        by_prefix[p][0] += 1
        if g is not None:
            by_prefix[p][1] += 1
    print('\ncoverage by accession prefix:')
    for p, (tot, mp) in sorted(by_prefix.items(), key=lambda kv: -kv[1][0]):
        print(f'  {p:<6} {mp:>6}/{tot:<6} ({100.0 * mp / tot:5.1f}%)')

    # 2. group sizes
    groups = defaultdict(list)
    for a, g in mapped.items():
        groups[g].append(a)
    sizes = Counter(len(v) for v in groups.values())
    usable = sum(k * v for k, v in sizes.items() if k >= 2)
    print(f'\nOMA groups (size>=2 members): {len(groups)} | structs in usable groups: {usable}')
    print('group size distribution:')
    for k in sorted(sizes):
        label = str(k) if k < 10 else ('10-49' if k < 50 else '50+')
        print(f'  size {label:>5}: {sizes[k]} groups')
    big = sorted(sizes.items())
    top = sorted(groups.items(), key=lambda kv: -len(kv[1]))[:5]
    print('largest groups: ' + ', '.join(f'{len(v)} members' for _, v in top))

    # 3. batch co-occurrence simulation (random shuffle, chunks of batch-size)
    rng = random.Random(args.seed)
    accs = list(mapping.keys())
    rng.shuffle(accs)
    group_of = mapping
    n_batches = (len(accs) + args.batch_size - 1) // args.batch_size
    batches_with_pair = 0
    pair_counts = []
    cooccur = Counter()  # group -> times its members shared a batch
    multi_groups = {g for g, v in groups.items() if len(v) >= 2}
    for i in range(0, len(accs), args.batch_size):
        chunk = accs[i:i + args.batch_size]
        cnt = Counter(group_of[a] for a in chunk if group_of[a] is not None)
        pairs = sum(k * (k - 1) // 2 for k in cnt.values())
        pair_counts.append(pairs)
        if pairs > 0:
            batches_with_pair += 1
        for g, k in cnt.items():
            if k >= 2:
                cooccur[g] += 1
    mean_pairs = sum(pair_counts) / len(pair_counts)
    frac_batches = batches_with_pair / n_batches
    ever_co = len(cooccur)
    print(f'\nbatch simulation (bs={args.batch_size}, seed={args.seed}, {n_batches} batches):')
    print(f'  batches with >=1 same-group pair: {batches_with_pair}/{n_batches} ({100.0 * frac_batches:.1f}%)')
    print(f'  same-group pairs per batch: mean {mean_pairs:.2f}, '
          f'max {max(pair_counts)}, zero-pair batches {100.0 * (1 - frac_batches):.1f}%')
    if multi_groups:
        print(f'  multi-member groups ever co-occurring in a batch: '
              f'{ever_co}/{len(multi_groups)} ({100.0 * ever_co / len(multi_groups):.1f}%)')

    verdict = ('FEASIBLE at bs=8: contrastive positives appear in most batches'
               if frac_batches >= 0.5 else
               'MARGINAL at bs=8: consider group-aware batching or larger bs'
               if frac_batches >= 0.1 else
               'NOT FEASIBLE at bs=8 with random batching: group-aware batching required')
    print(f'\nVERDICT: {verdict}')

    if args.json:
        out = {
            'n_structs': n, 'n_mapped': len(mapped),
            'coverage_by_prefix': {p: {'total': t, 'mapped': m} for p, (t, m) in by_prefix.items()},
            'group_sizes': {str(k): v for k, v in sizes.items()},
            'n_groups': len(groups), 'structs_in_usable_groups': usable,
            'batch_sim': {'batch_size': args.batch_size, 'seed': args.seed,
                          'n_batches': n_batches,
                          'batches_with_pair': batches_with_pair,
                          'frac_batches_with_pair': frac_batches,
                          'mean_pairs': mean_pairs, 'max_pairs': max(pair_counts),
                          'multi_groups_ever_cooccurring': ever_co,
                          'n_multi_groups': len(multi_groups)},
            'verdict': verdict,
        }
        if args.summary:
            try:
                out['build_summary'] = json.load(open(args.summary))
            except (OSError, json.JSONDecodeError):
                pass
        with open(args.json, 'w') as f:
            json.dump(out, f, indent=1)
        print(f'JSON written to {args.json}')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())