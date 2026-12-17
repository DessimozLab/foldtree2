#!/usr/bin/env python
"""Build an mk2-schema subset of structs_training_mk2.h5 restricted to the
exact accessions of /mnt/data2/datasets/ft2_train_half.h5, written in the
half-set's key order.

Purpose: clean A/B of converter generation (legacy 857-feat/1-D-attr/hbond-edge
schema vs mk2 865-feat/12-channel-bond-attr schema) on identical structures.
Same accession set + same key order + same val_seed => held_out_split
recomputes to the identical train/val split as runs/gpuq_p2_rarity.

Usage: python scripts/build_mk2_half_subset.py [--out runs/mk2_ab/ft2_train_half_mk2.h5]
"""
import argparse
import os
import sys
import time

import h5py

SRC = '/home/dmoi/projects/foldtree2/structs_training_mk2.h5'
HALF = '/mnt/data2/datasets/ft2_train_half.h5'


def copy_group(src, dst):
    """Recursive group copy (attrs + datasets + subgroups)."""
    for k, v in src.attrs.items():
        dst.attrs[k] = v
    for name, item in src.items():
        if isinstance(item, h5py.Group):
            copy_group(item, dst.create_group(name))
        else:
            dst.create_dataset(name, data=item[...])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--src', default=SRC)
    ap.add_argument('--half', default=HALF)
    ap.add_argument('--out', default='runs/mk2_ab/ft2_train_half_mk2.h5')
    args = ap.parse_args()

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    if os.path.exists(args.out):
        print(f'removing existing {args.out}')
        os.remove(args.out)

    t0 = time.time()
    half = h5py.File(args.half, 'r', locking=False)
    half_keys = list(half['structs'].keys())
    half.close()
    print(f'half-set: {len(half_keys)} accessions')

    src = h5py.File(args.src, 'r', locking=False)
    src_keys = set(src['structs'].keys())
    missing = [k for k in half_keys if k not in src_keys]
    if missing:
        print(f'FATAL: {len(missing)} half-set accessions missing from mk2 src: {missing[:10]}')
        sys.exit(1)
    print(f'mk2 src: {len(src_keys)} structures; all half-set accessions present')

    out = h5py.File(args.out, 'w')
    structs_out = out.create_group('structs')
    for n, acc in enumerate(half_keys):
        copy_group(src['structs'][acc], structs_out.create_group(acc))
        if (n + 1) % 2000 == 0:
            print(f'  copied {n+1}/{len(half_keys)} [{time.time()-t0:.0f}s]', flush=True)
    out.close()
    src.close()
    print(f'copy done [{time.time()-t0:.0f}s]')

    # ---- verification ----
    chk = h5py.File(args.out, 'r', locking=False)
    out_keys = list(chk['structs'].keys())
    assert out_keys == half_keys, 'key order mismatch after write!'
    g = chk['structs'][half_keys[0]]
    res_dim = g['node']['res']['x'].shape[1]
    cp_attr = g['edge']['res_contactPoints_res']['edge_attr'].shape
    n_nodes = len(out_keys)
    size_gb = os.path.getsize(args.out) / 1e9
    chk.close()
    print(f'verified: {n_nodes} structs, key order == half-set, res/x width={res_dim}, '
          f'contactPoints edge_attr={cp_attr}, size={size_gb:.1f} GB, '
          f'total {time.time()-t0:.0f}s')


if __name__ == '__main__':
    main()