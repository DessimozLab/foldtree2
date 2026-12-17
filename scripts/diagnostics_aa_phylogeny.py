#!/usr/bin/env python
"""AA accuracy vs phylogenetic signal diagnostic.

For a completed run (best checkpoint), re-evaluates validation AA accuracy
per structure (batch_size=1 so attribution is exact and pooled accuracy is
comparable to the trainer's bs=1 re-evaluation), then compares it against:
  1. best-train 6-mer recall: fraction of a val sequence's 6-mers shared
     with its single most-related train sequence,
  2. train coverage recall: fraction of the val sequence's 6-mers present
     in ANY train sequence (family-level relatedness proxy),
  3. OMA group membership/size (limited resolution: ~11% of accessions),
  4. per-residue accuracy binned by training-set amino-acid frequency
     (shows what the rarity weighting actually bought).

Outputs: per-structure TSV, summary JSON, console tables.
Usage:
  python scripts/diagnostics_aa_phylogeny.py --run-dir runs/gpuq_p2_rarity --device cuda:1
"""
import argparse
import json
import os
import sys
import time
import warnings
from collections import Counter, defaultdict

import numpy as np
import torch
from torch.utils.data import Subset

warnings.filterwarnings('ignore')
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from foldtree2.src.graphs import pdbgraph
from torch_geometric.data import DataLoader


def spearman(x, y):
    """Rank correlation without scipy dependency."""
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    mask = np.isfinite(x) & np.isfinite(y)
    x, y = x[mask], y[mask]
    if len(x) < 3:
        return float('nan'), 0
    rx = np.argsort(np.argsort(x)).astype(float)
    ry = np.argsort(np.argsort(y)).astype(float)
    rx -= rx.mean()
    ry -= ry.mean()
    denom = np.sqrt((rx ** 2).sum() * (ry ** 2).sum())
    rho = float((rx * ry).sum() / denom) if denom > 0 else float('nan')
    return rho, int(mask.sum())


def bucket_report(values, acc, edges, labels, title):
    finite = np.isfinite(values)
    if not finite.any():
        return []
    bi = np.digitize(values[finite], edges)
    a_f = acc[finite]
    print(f'\n--- {title} ---')
    print(f'{"bucket":>10} {"n":>6} {"mean acc":>9} {"median acc":>10}')
    table = []
    for b in range(len(labels)):
        sel = bi == b
        if sel.sum():
            print(f'{labels[b]:>10} {int(sel.sum()):>6} {a_f[sel].mean():>9.4f} {np.median(a_f[sel]):>10.4f}')
            table.append({'bucket': labels[b], 'n': int(sel.sum()),
                          'mean_accuracy': float(a_f[sel].mean()),
                          'median_accuracy': float(np.median(a_f[sel]))})
    return table


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--run-dir', required=True, help='e.g. runs/gpuq_p2_rarity')
    ap.add_argument('--device', default='cuda:1')
    ap.add_argument('--num-workers', type=int, default=4)
    ap.add_argument('--k', type=int, default=6)
    ap.add_argument('--oma-tsv', default='runs/oma_groups/ft2_train_half_oma_groups.tsv')
    ap.add_argument('--out-dir', default=None)
    ap.add_argument('--skip-sequences', action='store_true',
                    help='skip the train k-mer overlap analysis (OMA-only)')
    args = ap.parse_args()

    t_start = time.time()
    run_dir = args.run_dir.rstrip('/')
    model_name = os.path.basename(run_dir)
    split = json.load(open(os.path.join(run_dir, 'checkpoints', f'{model_name}_split.json')))
    metrics = json.load(open(os.path.join(run_dir, 'training_metrics.json')))
    cfg = metrics['config']
    dataset_path = cfg['dataset']
    if args.device.startswith('cuda') and not torch.cuda.is_available():
        device = torch.device('cpu')
        print('CUDA unavailable — falling back to CPU')
    else:
        device = torch.device(args.device)
    out_dir = args.out_dir or os.path.join('runs', 'diagnostics_aa_phylogeny', model_name)
    os.makedirs(out_dir, exist_ok=True)
    print(f'run={model_name} dataset={dataset_path} device={device}')
    print(f'split: train={len(split["training_indices"])} val={len(split["validation_indices"])} '
          f'protocol={split["protocol"]}')

    # ---- sequences straight from the h5 (index order == structlist order) ----
    struct_dat = pdbgraph.StructureDataset(dataset_path)
    structlist = struct_dat.structlist
    converter = pdbgraph.PDB2PyG()
    idx2aa = {v: k for k, v in converter.aaindex.items()}
    print(f'alphabet: {len(idx2aa)} letters: {"".join(idx2aa[i] for i in sorted(idx2aa))}')

    # reuse the StructureDataset's own handle (a second open with different
    # locking flags on the same file raises OSError)
    h5 = struct_dat.h5dataset

    def read_seq(i):
        acc = structlist[i]
        x = h5['structs'][acc]['node/AA/x'][...]
        return acc, ''.join(idx2aa[int(j)] for j in x.argmax(axis=1))

    train_accs, train_seqs = [], []
    for i in split['training_indices']:
        a, s = read_seq(i)
        train_accs.append(a)
        train_seqs.append(s)
    val_accs, val_seqs, val_idx = [], [], []
    for i in split['validation_indices']:
        a, s = read_seq(i)
        val_accs.append(a)
        val_seqs.append(s)
        val_idx.append(i)
    print(f'sequences read: train={len(train_seqs)} val={len(val_seqs)} '
          f'(median val len {int(np.median([len(s) for s in val_seqs]))}) [{time.time()-t_start:.0f}s]')

    # ---- train AA frequency table (for per-residue rarity binning) ----
    freq = Counter(''.join(train_seqs))
    total_res = sum(freq.values())
    aa_freq = {a: c / total_res for a, c in freq.items()}
    letters_sorted = sorted(aa_freq, key=aa_freq.get)  # ascending frequency
    rank = {a: r for r, a in enumerate(letters_sorted)}
    quintile_of = {a: min(4, 5 * rank[a] // max(1, len(letters_sorted))) for a in letters_sorted}

    # ---- train k-mer inverted index (phylo relatedness proxies) ----
    k = args.k
    best_recall, cover_recall, best_train_match = [], [], []
    if not args.skip_sequences:
        t0 = time.time()
        inverted = defaultdict(list)
        train_kmer_counts = []
        for si, s in enumerate(train_seqs):
            km = {s[j:j + k] for j in range(len(s) - k + 1)}
            train_kmer_counts.append(len(km))
            for m in km:
                inverted[m].append(si)
        print(f'inverted index: {len(inverted)} distinct {k}-mers from {len(train_seqs)} train seqs '
              f'[{time.time()-t0:.0f}s]')
        t0 = time.time()
        for s in val_seqs:
            vm = {s[j:j + k] for j in range(len(s) - k + 1)}
            if not vm:
                best_recall.append(float('nan'))
                cover_recall.append(float('nan'))
                best_train_match.append(-1)
                continue
            votes = Counter()
            covered = 0
            for m in vm:
                hits = inverted.get(m)
                if hits:
                    covered += 1
                    for si in hits:
                        votes[si] += 1
            cover_recall.append(covered / len(vm))
            if votes:
                si, shared = votes.most_common(1)[0]
                denom = min(len(vm), train_kmer_counts[si])
                best_recall.append(shared / max(denom, 1))
                best_train_match.append(si)
            else:
                best_recall.append(0.0)
                best_train_match.append(-1)
        print(f'overlap computed for {len(val_seqs)} val seqs [{time.time()-t0:.0f}s]')
    else:
        best_recall = [float('nan')] * len(val_seqs)
        cover_recall = [float('nan')] * len(val_seqs)
        best_train_match = [-1] * len(val_seqs)

    # ---- OMA join ----
    oma_group = {}
    if os.path.exists(args.oma_tsv):
        with open(args.oma_tsv) as f:
            next(f, None)
            for line in f:
                p = line.rstrip('\n').split('\t')
                if len(p) >= 2:
                    oma_group[p[0]] = p[1]
    group_sizes = Counter(oma_group.values())
    print(f'OMA: {len(oma_group)} accessions mapped, {len(group_sizes)} distinct groups, '
          f'{group_sizes.get("0", 0)} in group 0 (singleton/unresolved)')

    # ---- per-structure inference with the best checkpoint (bs=1) ----
    enc_path = os.path.join(run_dir, 'checkpoints', f'{model_name}_best_encoder.pt')
    dec_path = os.path.join(run_dir, 'checkpoints', f'{model_name}_best_decoder.pt')
    encoder = torch.load(enc_path, map_location=device, weights_only=False)
    decoder = torch.load(dec_path, map_location=device, weights_only=False)
    encoder.eval()
    decoder.eval()

    val_sub = Subset(struct_dat, split['validation_indices'])
    loader = DataLoader(val_sub, batch_size=1, shuffle=False, num_workers=args.num_workers)
    t0 = time.time()
    per_struct_correct = np.zeros(len(val_seqs), dtype=np.int64)
    per_struct_total = np.zeros(len(val_seqs), dtype=np.int64)
    q_right = np.zeros(5, dtype=np.int64)   # accuracy by train-freq quintile
    q_total = np.zeros(5, dtype=np.int64)
    with torch.no_grad():
        for j, data in enumerate(loader):
            data = data.to(device)
            z, _ = encoder(data)
            data['res'].x = z
            out = decoder(data, None)
            aa_true = data['AA'].x.argmax(dim=1)
            aa_pred = out['aa'].argmax(dim=1)
            correct = (aa_true == aa_pred).cpu().numpy().astype(np.int64)
            per_struct_correct[j] = int(correct.sum())
            per_struct_total[j] = len(correct)
            true_letters = [idx2aa[int(i)] for i in aa_true.cpu().numpy()]
            bins = np.array([quintile_of.get(a, 4) for a in true_letters], dtype=np.int64)
            np.add.at(q_right, bins, correct)
            np.add.at(q_total, bins, np.ones_like(correct, dtype=np.int64))
            if (j + 1) % 250 == 0:
                print(f'  {j+1}/{len(val_seqs)} structures [{time.time()-t0:.0f}s]', flush=True)
    print(f'inference done: {len(val_seqs)} structures [{time.time()-t0:.0f}s]')

    acc = per_struct_correct / np.maximum(per_struct_total, 1)
    pooled = per_struct_correct.sum() / max(per_struct_total.sum(), 1)
    ref = metrics['validation'].get('aa_accuracy', float('nan'))
    print(f'pooled val AA accuracy: {pooled:.4f} (metrics json: {ref:.4f}, '
          f'delta {abs(pooled - ref):.4f})')

    # ---- assemble per-structure table ----
    rows = []
    for j in range(len(val_seqs)):
        g = oma_group.get(val_accs[j], '')
        gsz = group_sizes.get(g, 0) if g else 0
        rows.append({
            'accession': val_accs[j], 'val_index': int(val_idx[j]), 'seq_len': len(val_seqs[j]),
            'n_res': int(per_struct_total[j]), 'n_correct': int(per_struct_correct[j]),
            'aa_accuracy': float(acc[j]),
            'best_kmer_recall': float(best_recall[j]),
            'train_coverage_recall': float(cover_recall[j]),
            'best_train_index': int(best_train_match[j]),
            'oma_group': g, 'oma_group_size': int(gsz),
        })
    tsv_path = os.path.join(out_dir, 'per_structure.tsv')
    with open(tsv_path, 'w') as f:
        cols = list(rows[0].keys())
        f.write('\t'.join(cols) + '\n')
        for r in rows:
            f.write('\t'.join(str(r[c]) for c in cols) + '\n')

    # ---- analyses ----
    summary = {
        'run': model_name, 'pooled_val_aa_accuracy': float(pooled),
        'metrics_json_aa_accuracy': float(ref), 'n_val': len(val_seqs),
        'mean_per_struct_accuracy': float(np.nanmean(acc)),
        'median_per_struct_accuracy': float(np.nanmedian(acc)),
        'p10': float(np.nanpercentile(acc, 10)), 'p90': float(np.nanpercentile(acc, 90)),
    }

    edges = [0.02, 0.05, 0.10, 0.20, 0.40, 0.60, 0.80]
    labels = ['<.02', '.02-.05', '.05-.10', '.10-.20', '.20-.40', '.40-.60', '.60-.80', '>=.80']
    br = np.array(best_recall)
    cr = np.array(cover_recall)
    rho_b, n_b = spearman(acc, br)
    rho_c, n_c = spearman(acc, cr)
    summary['spearman_accuracy_vs_best_kmer_recall'] = rho_b
    summary['spearman_accuracy_vs_train_coverage_recall'] = rho_c
    summary['spearman_n'] = [n_b, n_c]
    print(f'\nspearman(acc, best-train {k}-mer recall)   = {rho_b:.4f} (n={n_b})')
    print(f'spearman(acc, train coverage recall) = {rho_c:.4f} (n={n_c})')
    if not args.skip_sequences:
        summary['best_kmer_recall_buckets'] = bucket_report(
            br, acc, edges, labels, f'accuracy by best-train {k}-mer recall')
        summary['train_coverage_buckets'] = bucket_report(
            cr, acc, edges, labels, f'accuracy by train coverage recall')

    resolved = np.array([bool(r['oma_group']) and r['oma_group'] != '0' for r in rows])
    if resolved.any():
        print('\n--- OMA group membership (limited: ~11% resolved) ---')
        print(f'resolved-in-group n={int(resolved.sum())} mean acc={acc[resolved].mean():.4f} | '
              f'group0/unresolved n={int((~resolved).sum())} mean acc={acc[~resolved].mean():.4f}')
        summary['oma_resolved_n'] = int(resolved.sum())
        summary['oma_resolved_mean_acc'] = float(acc[resolved].mean())
        summary['oma_unresolved_mean_acc'] = float(acc[~resolved].mean())
        resolved_sizes = np.array([r['oma_group_size'] for r, res in zip(rows, resolved) if res],
                                  dtype=float)
        if len(resolved_sizes) >= 3:
            rho_g, ng = spearman(acc[resolved], resolved_sizes)
            summary['spearman_accuracy_vs_oma_group_size'] = rho_g
            summary['spearman_oma_n'] = ng
            print(f'spearman(acc, group size) among resolved = {rho_g:.4f} (n={ng})')

    print('\n--- per-residue accuracy by train-frequency quintile '
          '(Q1=rarest 4 letters ... Q5=most frequent 4 letters) ---')
    q_table = []
    for q in range(5):
        if q_total[q] > 0:
            aq = q_right[q] / q_total[q]
            print(f'  Q{q+1}: {aq:.4f}  (n residues {int(q_total[q])})')
            q_table.append({'quintile': q + 1, 'accuracy': float(aq), 'n_residues': int(q_total[q])})
    summary['accuracy_by_freq_quintile'] = q_table
    summary['quintile_definition'] = ('Q1=rarest 4 letters ... Q5=most frequent 4 letters '
                                      'by training-set frequency')

    summary['train_aa_freq_top5'] = {a: round(aa_freq[a], 4) for a in letters_sorted[-5:][::-1]}
    summary['train_aa_freq_bottom5'] = {a: round(aa_freq[a], 4) for a in letters_sorted[:5]}
    summary['timing_s'] = round(time.time() - t_start, 1)
    json_path = os.path.join(out_dir, 'summary.json')
    with open(json_path, 'w') as f:
        json.dump(summary, f, indent=2)
    print(f'\nwrote {tsv_path}\nwrote {json_path}')
    print(f'total {time.time()-t_start:.0f}s')


if __name__ == '__main__':
    main()