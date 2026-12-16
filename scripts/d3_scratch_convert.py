"""Build a scratch mk2 subset for D3 (Tier-1/2 recovery) testing + rarity stats.

Samples PDBs from the source universe (size-capped, known-bad excluded,
fixed seed), converts them with the mk2 multiprocess pool, and reports
target-rarity statistics needed to judge D3 loss balancing before GPU
runs: chi-slot validity, disulfide/pi-stacking/ionic/hbond edge rates on
contactPoints edges, and structure-level event presence.

Usage:
    python scripts/d3_scratch_convert.py                 # sample+convert+stats
    python scripts/d3_scratch_convert.py --stats-only    # stats on existing h5
"""
import argparse
import json
import os
import random
import sys
import time

import numpy as np

# Repo root on sys.path so the script works whether or not the package is pip-installed.
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

SRC_DIR = '/mnt/data2/datasets/structs'
EXCLUDE = {'I0EY06.pdb'}  # known conversion failure
CONTACT_ET = ('res', 'contactPoints', 'res')
BOND_COL_NAMES = ('peptide_bond', 'contact', 'pi_stacking', 'ionic', 'disulfide', 'hbond')
DEFAULT_OUT_DIR = 'runs/d3_scratch_mk2'


def sample_pdbs(n, max_bytes, seed):
    entries = []
    for name in sorted(os.listdir(SRC_DIR)):
        if not name.endswith('.pdb') or name in EXCLUDE:
            continue
        try:
            size = os.path.getsize(os.path.join(SRC_DIR, name))
        except OSError:
            continue
        if size <= max_bytes:
            entries.append((name, size))
    rng = random.Random(seed)
    picked = rng.sample(entries, min(n, len(entries)))
    print(f'universe: {len(entries)} PDBs <= {max_bytes} bytes; sampled {len(picked)} (seed={seed})')
    return picked


def convert(picked, out_h5, ncpu):
    from foldtree2.src.graphs.pdbgraphmk2 import PDB2PyG
    pdbfiles = [os.path.join(SRC_DIR, name) for name, _ in picked]
    converter = PDB2PyG()
    t0 = time.time()
    converter.store_pyg_mp_pool(pdbfiles, filename=out_h5, ncpu=ncpu,
                                verbose=True, chunksize=8)
    print(f'conversion done in {time.time() - t0:.1f}s -> {out_h5}')


def stats(out_h5, out_json):
    from foldtree2.src.graphs.pdbgraphmk2 import StructureDataset
    ds = StructureDataset(out_h5)
    n = len(ds)
    res_counts = []
    chi_slots = 0
    chi_zero = 0
    edge_counts = 0
    bond_pos = np.zeros(6, dtype=np.int64)
    structs_with = {name: 0 for name in BOND_COL_NAMES}
    for i in range(n):
        d = ds[i]
        res_counts.append(int(d['res'].x.shape[0]))
        if 'chi' in d.node_types:
            chi = d['chi'].x.reshape(-1, 4, 2)
            chi_slots += chi.shape[0] * 4
            chi_zero += int((chi.norm(dim=-1) == 0).sum())
        if CONTACT_ET in d.edge_types:
            ea = getattr(d[CONTACT_ET], 'edge_attr', None)
            if ea is not None and ea.dim() == 2 and ea.shape[1] >= 12:
                edge_counts += int(ea.shape[0])
                pos = (ea[:, 6:12] > 0.5).sum(dim=0).numpy()
                bond_pos += pos
                for j, name in enumerate(BOND_COL_NAMES):
                    if pos[j] > 0:
                        structs_with[name] += 1
    summary = {
        'h5': out_h5,
        'n_structures': n,
        'residues_per_structure': {
            'min': int(min(res_counts)),
            'median': float(np.median(res_counts)),
            'max': int(max(res_counts)),
        },
        'chi_slots_total': chi_slots,
        'chi_slots_zero_frac': round(chi_zero / max(chi_slots, 1), 4),
        'contact_edges_total': edge_counts,
        'bond_pos_counts': {name: int(c) for name, c in zip(BOND_COL_NAMES, bond_pos)},
        'bond_pos_rate_per_edge': {
            name: round(float(c) / max(edge_counts, 1), 6)
            for name, c in zip(BOND_COL_NAMES, bond_pos)
        },
        'structures_with_bond': structs_with,
        'structures_with_bond_frac': {
            name: round(v / max(n, 1), 4) for name, v in structs_with.items()
        },
    }
    with open(out_json, 'w') as f:
        json.dump(summary, f, indent=2)
    print(json.dumps(summary, indent=2))


def main():
    ap = argparse.ArgumentParser(description='D3 scratch mk2 subset builder')
    ap.add_argument('--n', type=int, default=400)
    ap.add_argument('--max-bytes', type=int, default=400_000)
    ap.add_argument('--seed', type=int, default=20261215)
    ap.add_argument('--ncpu', type=int, default=6)
    ap.add_argument('--out-dir', type=str, default=DEFAULT_OUT_DIR)
    ap.add_argument('--stats-only', action='store_true',
                    help='skip sampling/conversion; run stats on the existing h5')
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    out_h5 = os.path.join(args.out_dir, 'scratch_mk2_subset.h5')
    out_json = os.path.join(args.out_dir, 'rarity_stats.json')

    if not args.stats_only:
        picked = sample_pdbs(args.n, args.max_bytes, args.seed)
        list_path = os.path.join(args.out_dir, 'pdb_list.txt')
        with open(list_path, 'w') as f:
            for name, size in picked:
                f.write(f'{size}\t{name}\n')
        print(f'pdb list -> {list_path}')
        convert(picked, out_h5, args.ncpu)
    stats(out_h5, out_json)
    print(f'stats -> {out_json}')


if __name__ == '__main__':
    main()
