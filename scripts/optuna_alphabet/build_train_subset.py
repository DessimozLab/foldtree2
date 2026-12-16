"""One-off: build a seeded 50% subset of ft2_train_final.h5 for the fast Optuna loop.

Rationale: production training is ~13.2 min/epoch (2,260 it/epoch, batch 8, full
20,089-structure set). The Optuna loop needs per-trial training in the tens of
minutes, so every trial trains on the SAME seeded half-set (fair across trials).
Winning configs can be re-validated on the full set afterwards.

StructureDataset (pdbgraphmk2.py:1393) reads only h5['structs'], and
learn_monodecoder.py touches nothing else in the file, so a subset h5 containing
just the 'structs' group is fully compatible.

NOTE: h5py Group.copy() (H5Ocopy) fails on this pair of files with
"Unable to synchronously copy object (no write intent on file)" and then
segfaults during cleanup (observed 2026-12-15). We therefore copy datasets
manually, recursively. Each accession group is edge/<rel>/{edge_index[,edge_attr]}
+ node/<type>/x, all fixed-shape numeric datasets, so a plain dataset-to-dataset
assignment preserves shape/dtype exactly.
"""
import argparse
import os
import random
import time

import h5py
import numpy as np

SRC = '/mnt/data2/datasets/ft2_train_final.h5'


def copy_group(src_group, dst_group):
    """Recursively copy groups/datasets (data only, no attrs) from src to dst."""
    for key in src_group.keys():
        s_obj = src_group[key]
        d_obj = dst_group.create_group(key) if isinstance(s_obj, h5py.Group) else dst_group.create_dataset(
            key, shape=s_obj.shape, dtype=s_obj.dtype)
        if isinstance(s_obj, h5py.Group):
            copy_group(s_obj, d_obj)
        else:
            # chunked source? copy raw; fixed-shape numeric arrays assign fine
            d_obj[...] = s_obj[...]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--src', default=SRC)
    ap.add_argument('--dst', default='/mnt/data2/datasets/ft2_train_half.h5')
    ap.add_argument('--frac', type=float, default=0.5)
    ap.add_argument('--seed', type=int, default=20261215)
    args = ap.parse_args()

    src = h5py.File(args.src, 'r')
    structs = src['structs']
    keys = sorted(structs.keys())
    n = len(keys)
    rnd = random.Random(args.seed)
    keep = sorted(rnd.sample(keys, int(round(n * args.frac))))
    print(f'src structs: {n}, keeping {len(keep)} -> {args.dst}', flush=True)

    if os.path.exists(args.dst):
        os.remove(args.dst)
    dst = h5py.File(args.dst, 'w')
    out = dst.create_group('structs')
    t0 = time.time()
    for i, k in enumerate(keep):
        copy_group(structs[k], out.create_group(k))
        if (i + 1) % 500 == 0:
            el = time.time() - t0
            print(f'{i + 1}/{len(keep)} elapsed {el:.0f}s '
                  f'({(i + 1) / el:.1f} structs/s, eta {(len(keep) - i - 1) / max((i + 1) / el, 1e-9) / 60:.1f} min)',
                  flush=True)
    dst.close()
    src.close()

    # verify: count + spot-check dataset equality on 20 random keys
    chk = h5py.File(args.dst, 'r')
    got = list(chk['structs'].keys())
    assert sorted(got) == keep, f'count mismatch: {len(got)} != {len(keep)}'
    src2 = h5py.File(args.src, 'r')
    rnd2 = random.Random(args.seed + 1)
    bad = 0
    for k in rnd2.sample(got, min(20, len(got))):
        a = np.asarray(src2['structs'][k]['node']['res']['x'])
        b = np.asarray(chk['structs'][k]['node']['res']['x'])
        if a.shape != b.shape or not np.array_equal(a, b):
            bad += 1
            print(f'SPOT-CHECK FAIL {k}', flush=True)
    chk.close()
    src2.close()
    assert bad == 0, f'{bad} spot-checks failed'
    print(f'DONE kept={len(got)} elapsed {time.time() - t0:.0f}s', flush=True)


if __name__ == '__main__':
    main()