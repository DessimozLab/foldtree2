#!/usr/bin/env python
"""Stage-0 diagnostics for the FT2-vs-AA TCS gap. CPU-only; nothing re-trained.

Background
----------
The F-1 grid (runs/optuna_alphabet/grid_prod40) exhausted the MAFFT/RAxML knob
space on a fixed bundle: 10/25 families are knob-invariant and the mean TCS
delta vs the AA baseline stays negative. This script localises WHERE the gap
comes from before more GPU levers are spent:

  D1 code_usage      Encode each family's cohort STRUCTURES with the bundle
                     encoder (exact remote_runner.learned_alignment path) and
                     measure alphabet usage / perplexity / dead codes, plus
                     code length vs sequence length (encoding fidelity).
  D2 signal          Code alignment (mafft --text, learned mafftmat) vs AA
                     alignment (mafft --amino, reused from aa_baseline):
                     pairwise p-distance correlation (do codes track sequence
                     divergence?), column entropy, alignment length.
  D3 matrix_health   Learned submat (PAML exchangeabilities + pi) and mafftmat
                     (log-odds) internal structure vs a BLOSUM62 reference;
                     effective alphabet from pi; compilation consistency.
  D4 family_profiles Per-family AA alignment stats + grid deltas; which family
                     properties correlate with the TCS gap; worst/best cases.

Inputs (all existing artifacts):
  bundle  runs/optuna_alphabet/prod40_bundle  (sha-verified == grid provenance)
  grid    runs/optuna_alphabet/grid_prod40    (aa_baseline scores + 12 combos)
  cohort  .../aa_baseline/families/<fid>/cohort/{structs/*.pdb, aa.fasta}

Outputs runs/diagnostics_tcs_gap/{results.json, report.md, encode/<fid>/...}

Usage:
  python scripts/diagnostics_tcs_gap.py --sections d3,d4             # fast
  python scripts/diagnostics_tcs_gap.py --families 1059708,1067279   # smoke
  python scripts/diagnostics_tcs_gap.py                              # all
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import subprocess
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / 'scripts' / 'optuna_alphabet'))

DEFAULT_BUNDLE = REPO / 'runs/optuna_alphabet/prod40_bundle'
DEFAULT_GRID = REPO / 'runs/optuna_alphabet/grid_prod40'
DEFAULT_OUT = REPO / 'runs/diagnostics_tcs_gap'
MAFFT = '/usr/bin/mafft'


# ------------------------------------------------------------------ fasta/align

def parse_fasta(path: Path) -> dict:
    seqs, name, chunks = {}, None, []
    for line in Path(path).read_text().splitlines():
        line = line.strip()
        if line.startswith('>'):
            if name is not None:
                seqs[name] = ''.join(chunks)
            name, chunks = line[1:].split()[0], []
        elif line and name is not None:
            chunks.append(line.upper())
    if name is not None:
        seqs[name] = ''.join(chunks)
    return seqs


def pdist_vector(seqs: dict, taxa: list):
    """Pairwise p-distances over columns where both sequences have a character."""
    pairs, vals = [], []
    for a in range(len(taxa)):
        for b in range(a + 1, len(taxa)):
            sa, sb = seqs[taxa[a]], seqs[taxa[b]]
            n = min(len(sa), len(sb))
            both = diff = 0
            for k in range(n):
                ca, cb = sa[k], sb[k]
                if ca == '-' or cb == '-':
                    continue
                both += 1
                if ca != cb:
                    diff += 1
            if both:
                pairs.append(f'{taxa[a]}|{taxa[b]}')
                vals.append(diff / both)
    return pairs, vals


def _ranks(v):
    order = sorted(range(len(v)), key=lambda i: v[i])
    ranks = [0.0] * len(v)
    i = 0
    while i < len(order):
        j = i
        while j + 1 < len(order) and v[order[j + 1]] == v[order[i]]:
            j += 1
        avg = (i + j) / 2.0 + 1.0
        for k in range(i, j + 1):
            ranks[order[k]] = avg
        i = j + 1
    return ranks


def pearson(x, y):
    x, y = np.asarray(x, float), np.asarray(y, float)
    if len(x) < 3 or x.std() == 0 or y.std() == 0:
        return float('nan')
    return float(np.corrcoef(x, y)[0, 1])


def spearman(x, y):
    return pearson(_ranks(list(x)), _ranks(list(y)))


def col_stats(seqs: dict):
    """Mean per-column entropy (bits, gaps excluded), variable-column fraction."""
    names = list(seqs)
    ncol = min(len(seqs[n]) for n in names)
    ent_sum, n_var = 0.0, 0
    chars = set()
    for k in range(ncol):
        col = Counter(seqs[n][k] for n in names)
        chars.update(col)
        tot = sum(c for ch, c in col.items() if ch not in ('-', '.'))
        if tot == 0:
            continue
        h = 0.0
        for ch, c in col.items():
            if ch in ('-', '.'):
                continue
            p = c / tot
            h -= p * math.log2(p)
        ent_sum += h
        if len([ch for ch in col if ch not in ('-', '.')]) > 1:
            n_var += 1
    chars.discard('-')
    return ent_sum / max(ncol, 1), n_var / max(ncol, 1), len(chars), ncol


def align_stats(seqs: dict) -> dict:
    taxa = list(seqs)
    ent, varfrac, nchars, ncol = col_stats(seqs)
    _, pd = pdist_vector(seqs, taxa)
    cells = sum(len(seqs[t]) for t in taxa)
    gaps = sum(seqs[t].count('-') for t in taxa)
    return {
        'n_taxa': len(taxa), 'alignment_length': ncol,
        'mean_pdist': float(np.mean(pd)) if pd else float('nan'),
        'mean_identity': 1.0 - float(np.mean(pd)) if pd else float('nan'),
        'gap_fraction': gaps / max(cells, 1),
        'mean_entropy_bits': ent, 'variable_fraction': varfrac,
        'distinct_chars': nchars,
    }


# --------------------------------------------------------------------- matrices

def parse_submat(path: Path):
    """PAML format: lower-triangle exchangeabilities (rows i=1..n-1) + pi(n)."""
    values = np.array(Path(path).read_text().split(), dtype=float)
    n = int(round((math.isqrt(8 * len(values) + 1) - 1) / 2))
    if n * (n + 1) // 2 != len(values):
        raise ValueError(f'{path}: not a valid PAML matrix ({len(values)} values)')
    s = np.zeros((n, n))
    off = 0
    for i in range(1, n):
        s[i, :i] = values[off:off + i]
        s[:i, i] = s[i, :i]
        off += i
    pi = values[off:]
    return s, pi / pi.sum()


def parse_mafftmat(path: Path, size: int):
    """MAFFT textmatrix sparse triplets '0xNN 0xMM value' -> dense matrix in
    codebook order. Reserved bytes are replaced in the codebook (e.g. code 33
    -> 248), so raw hex indices are NOT 0..size-1; map through codebook_bytes."""
    from remote_runner import codebook_bytes
    codes = codebook_bytes(size)
    pos = {c: i for i, c in enumerate(codes)}
    m = np.full((size, size), np.nan)
    n_entries = 0
    for line in Path(path).read_text().splitlines():
        line = line.strip()
        if not line:
            continue
        a, b, v = line.split()
        ia, ib = int(a, 16), int(b, 16)
        if ia in pos and ib in pos:
            m[pos[ia], pos[ib]] = float(v)
            n_entries += 1
    # the file may list pairs in either order; symmetrize by averaging any
    # finite values found for (i, j) / (j, i)
    for i in range(size):
        for j in range(i + 1, size):
            vals = [x for x in (m[i, j], m[j, i]) if np.isfinite(x)]
            if vals:
                v = float(np.mean(vals))
                m[i, j] = m[j, i] = v
    return m, n_entries


def matrix_block_stats(m: np.ndarray, mask_diag=True):
    diag = np.diag(m)
    off = m[~np.eye(m.shape[0], dtype=bool)]
    off = off[np.isfinite(off)]
    d = {
        'diag_mean': float(diag.mean()), 'diag_std': float(diag.std()),
        'diag_min': float(diag.min()), 'diag_max': float(diag.max()),
        'off_mean': float(off.mean()), 'off_std': float(off.std()),
        'off_min': float(off.min()), 'off_max': float(off.max()),
        'separation': float(diag.mean() - off.mean()),
        'snr': float((diag.mean() - off.mean()) / off.std()) if off.std() > 0 else float('nan'),
        'off_positive_frac': float((off > 0).mean()),
    }
    return d


def blosum_reference_stats():
    sys.path.insert(0, str(REPO / 'foldtree2' / 'src' / 'losses'))
    from blosum import BLOSUM62_GRID
    m = np.array(BLOSUM62_GRID, dtype=float)
    return matrix_block_stats(m)


def q_validity(s: np.ndarray, pi: np.ndarray):
    """Mirror remote_runner.read_paml validation; return diagnostics."""
    out = {'all_nonneg': bool((s >= 0).all()), 'pi_pos': bool((pi > 0).all()),
           'pi_sum_1': bool(np.isclose(pi.sum(), 1, atol=1e-5))}
    q = s * pi[None, :]
    np.fill_diagonal(q, -q.sum(axis=1))
    out['reversible'] = bool(np.allclose(pi @ q, 0, atol=1e-10))
    out['rate_positive'] = bool(-pi @ np.diag(q) > 0)
    return out


# ------------------------------------------------------------------- D1: encode

def encode_family(fid: str, cfg: dict, bundle: dict, size: int,
                  cohort: Path, dest: Path, threads: int, maxiterate: int,
                  force: bool) -> dict:
    import torch
    # prod40.pt predates the P2-4 encoder change: pickle restores __dict__
    # without re-running __init__, so the new `structure_only_quantizer`
    # attribute is missing and forward() raises. Patch it to False (= legacy
    # behaviour, which is what the prod40 encoder ran with) so the grid's
    # encode path is reproduced faithfully via remote_runner.learned_alignment.
    _orig_load = torch.load

    def _patched_load(*a, **k):
        m = _orig_load(*a, **k)
        for mod in (m.modules() if hasattr(m, 'modules') else []):
            if type(mod).__name__ == 'mk1_Encoder' \
                    and not hasattr(mod, 'structure_only_quantizer'):
                mod.structure_only_quantizer = False
        return m

    torch.load = _patched_load
    try:
        from remote_runner import learned_alignment
        dest.mkdir(parents=True, exist_ok=True)
        have = ((dest / 'alignment.fasta').exists()
                and (dest / 'encoded.hex').exists())
        if have and not force:
            return {'status': 'cached'}
        t0 = time.time()
        learned_alignment(cfg, bundle, size, cohort, dest, threads, maxiterate)
        return {'status': 'encoded', 'seconds': round(time.time() - t0, 1)}
    finally:
        torch.load = _orig_load


def code_usage_from_hex(encoded_hex: Path, size: int) -> dict:
    from remote_runner import codebook_bytes
    rev = {c: i for i, c in enumerate(codebook_bytes(size))}
    usage = Counter()
    lengths = {}
    name = None
    for line in Path(encoded_hex).read_text().splitlines():
        line = line.strip()
        if not line:
            continue
        if line.startswith('>'):
            name = line[1:].split()[0]
            lengths[name] = 0
        else:
            toks = [int(t, 16) for t in line.split()]
            idxs = [rev[t] for t in toks]
            usage.update(idxs)
            if name is not None:
                lengths[name] = len(idxs)
    return {'usage': usage, 'lengths': lengths}


def d1_code_usage(families, cfg, bundle, size, grid, out, threads, maxiterate,
                  force) -> dict:
    res = {}
    pooled = Counter()
    for fid in families:
        cohort = grid / 'aa_baseline' / 'families' / fid / 'cohort'
        dest = out / 'encode' / fid
        status = encode_family(fid, cfg, bundle, size, cohort, dest,
                               threads, maxiterate, force)
        if not (dest / 'encoded.hex').exists():
            res[fid] = {'error': 'encoding failed', **status}
            continue
        cu = code_usage_from_hex(dest / 'encoded.hex', size)
        usage, lengths = cu['usage'], cu['lengths']
        pooled.update(usage)
        total = sum(usage.values())
        p = np.array([usage.get(i, 0) / total for i in range(size)])
        p = p[p > 0]
        H = float(-(p * np.log2(p)).sum())
        aa = parse_fasta(cohort / 'aa.fasta')
        exact = rel = 0
        rels = []
        for taxon, n in lengths.items():
            if taxon in aa and len(aa[taxon]) > 0:
                exact += int(n == len(aa[taxon]))
                rels.append(abs(n - len(aa[taxon])) / len(aa[taxon]))
        n_cmp = len(rels)
        res[fid] = {
            **status, 'n_taxa': len(lengths), 'total_tokens': total,
            'dead_codes': size - len(usage),
            'perplexity_effective_alphabet': round(float(2 ** H), 2),
            'entropy_bits': round(H, 3),
            'top5_code_share': round(float(np.sort(p)[-5:].sum()), 3),
            'top_code_share': round(float(p.max()), 3),
            'length_exact_match_frac': round(exact / n_cmp, 3) if n_cmp else None,
            'length_mean_rel_diff': round(float(np.mean(rels)), 4) if rels else None,
            'usage_hist': {str(i): usage.get(i, 0) for i in range(size)},
        }
        print(f'  D1 {fid}: eff_alphabet={res[fid]["perplexity_effective_alphabet"]} '
              f'dead={res[fid]["dead_codes"]} len_exact={res[fid]["length_exact_match_frac"]} '
              f'({status.get("seconds", status["status"])}s)')
    # pooled
    total = sum(pooled.values())
    p = np.array([pooled.get(i, 0) / total for i in range(size)])
    pp = p[p > 0]
    H = float(-(pp * np.log2(pp)).sum())
    pooled_res = {
        'total_tokens': total, 'dead_codes': size - len(pooled),
        'perplexity_effective_alphabet': round(float(2 ** H), 2),
        'entropy_bits': round(H, 3),
        'top5_code_share': round(float(np.sort(p)[-5:].sum()), 3),
        'usage_hist': {str(i): pooled.get(i, 0) for i in range(size)},
    }
    return {'per_family': res, 'pooled': pooled_res}


# -------------------------------------------------------------------- D2: signal

def d2_signal(families, grid, out, maxiterate) -> dict:
    res = {}
    for fid in families:
        code_aln = out / 'encode' / fid / 'alignment.fasta'
        aa_aln = grid / 'aa_baseline' / 'families' / fid / 'AA' / 'alignment.fasta'
        if not code_aln.exists() or not aa_aln.exists():
            res[fid] = {'error': f'missing alignment (code={code_aln.exists()}, '
                                 f'aa={aa_aln.exists()})'}
            continue
        code = parse_fasta(code_aln)
        aa = parse_fasta(aa_aln)
        taxa = sorted(set(code) & set(aa))
        if not taxa:
            res[fid] = {'error': 'no common taxa'}
            continue
        try:
            pairs_c, pd_c = pdist_vector(code, taxa)
            pairs_a, pd_a = pdist_vector(aa, taxa)
            # align on pairs with comparable columns on BOTH sides (an
            # all-gap pair on one side only would desync the vectors)
            da = dict(zip(pairs_a, pd_a))
            xs = [pd_c[i] for i, p in enumerate(pairs_c) if p in da]
            ys = [da[p] for p in pairs_c if p in da]
            r = pearson(xs, ys)
            rho = spearman(xs, ys)
        except Exception as exc:  # keep one bad family from killing the run
            res[fid] = {'error': f'{type(exc).__name__}: {exc}'}
            print(f'  D2 {fid}: ERROR {res[fid]["error"]}')
            continue
        res[fid] = {
            'n_taxa': len(taxa), 'n_pairs_compared': len(xs),
            'pdist_corr_pearson': round(r, 3) if r == r else None,
            'pdist_corr_spearman': round(rho, 3) if rho == rho else None,
            'code': align_stats({t: code[t] for t in taxa}),
            'aa': align_stats({t: aa[t] for t in taxa}),
        }
        c, a = res[fid]['code'], res[fid]['aa']
        print(f'  D2 {fid}: r={res[fid]["pdist_corr_pearson"]} rho={res[fid]["pdist_corr_spearman"]} '
              f'| code pdist={c["mean_pdist"]:.3f} len={c["alignment_length"]} '
              f'| aa pdist={a["mean_pdist"]:.3f} len={a["alignment_length"]}')
    ok = [v for v in res.values() if 'pdist_corr_pearson' in v and v['pdist_corr_pearson'] is not None]
    summary = {}
    if ok:
        rs = np.array([v['pdist_corr_pearson'] for v in ok])
        summary = {
            'n_families': len(ok),
            'mean_pearson': round(float(rs.mean()), 3),
            'median_pearson': round(float(np.median(rs)), 3),
            'frac_r_ge_0.7': round(float((rs >= 0.7).mean()), 2),
            'frac_r_lt_0.4': round(float((rs < 0.4).mean()), 2),
        }
    return {'per_family': res, 'summary': summary}


# --------------------------------------------------------- D3: matrix health

def d3_matrix_health(bundle: Path) -> dict:
    submat_path = next(bundle.glob('*_submat.txt'))
    mtx_path = next(bundle.glob('*_mafftmat.mtx'))
    metrics_path = bundle / next((p for p in bundle.glob('*_metrics.json')), '')\
        if any(bundle.glob('*_metrics.json')) else None
    s, pi = parse_submat(submat_path)
    n = s.shape[0]
    H_pi = float(-(pi[pi > 0] * np.log2(pi[pi > 0])).sum())
    off = s[~np.eye(n, dtype=bool)]
    m, n_entries = parse_mafftmat(mtx_path, s.shape[0])
    diag = np.diag(m)
    offm = m[~np.eye(n, dtype=bool)]
    offm = offm[np.isfinite(offm)]
    blosum = blosum_reference_stats()
    # consistency: mafftmat diag vs submat pi; mafftmat pairs vs exchangeabilities
    pairs = [(i, j) for i in range(n) for j in range(i + 1, n)
             if np.isfinite(m[i, j]) and np.isfinite(m[j, i])]
    mm_off = np.array([0.5 * (m[i, j] + m[j, i]) for i, j in pairs])
    sm_off = np.array([s[i, j] for i, j in pairs])
    consistency = {
        'n_pairs': len(pairs),
        'corr_mafftmat_diag_vs_pi': round(pearson(diag, pi), 3),
        'corr_mafftmat_offdiag_vs_exchangeability': round(pearson(mm_off, sm_off), 3),
        'mafftmat_symmetric': bool(all(np.isfinite(m[i, j]) == np.isfinite(m[j, i])
                                       for i in range(n) for j in range(n))),
    }
    return {
        'submat': {
            'path': str(submat_path), 'size': n,
            'pi_entropy_bits': round(H_pi, 3),
            'pi_effective_codes': round(float(2 ** H_pi), 2),
            'pi_min': round(float(pi.min()), 5), 'pi_max': round(float(pi.max()), 5),
            'pi_dead_codes_lt_0.005': int((pi < 0.005).sum()),
            'pi_top5_share': round(float(np.sort(pi)[-5:].sum()), 3),
            'exchangeability_mean': round(float(off.mean()), 5),
            'exchangeability_std': round(float(off.std()), 5),
            'exchangeability_min': round(float(off.min()), 5),
            'exchangeability_max': round(float(off.max()), 5),
            'exchangeability_range_ratio': round(float(off.max() / max(off.min(), 1e-12)), 1),
            'q_validity': q_validity(s, pi),
        },
        'mafftmat': {
            'path': str(mtx_path), 'size': n, 'entries': n_entries,
            **{k: round(v, 3) for k, v in matrix_block_stats(m).items()},
        },
        'blosum62_reference': {k: round(v, 3) for k, v in blosum.items()},
        'separation_ratio_learned_vs_blosum': round(
            (diag.mean() - offm.mean()) / blosum['separation'], 3),
        'snr_ratio_learned_vs_blosum': round(
            ((diag.mean() - offm.mean()) / offm.std()) / blosum['snr'], 3),
        'consistency': consistency,
        'compile_metrics': json.loads(metrics_path.read_text()) if metrics_path else None,
    }


# ------------------------------------------------------- D4: family profiles

def d4_family_profiles(families, grid, out) -> dict:
    # AA baseline scores
    scores = {}
    with open(grid / 'aa_baseline' / 'scores.csv') as fh:
        for row in csv.DictReader(fh):
            scores[row['family']] = row
    # grid deltas
    g = json.loads((grid / 'grid_results.json').read_text())
    combos = g.get('combos', [])
    delta_by_fid = {fid: [] for fid in families}
    for c in combos:
        for e in c.get('per_family', []):
            fid = e.get('family')
            if fid in delta_by_fid and e.get('delta_score') is not None:
                delta_by_fid[fid].append(e['delta_score'])
    res = {}
    for fid in families:
        row = scores.get(fid, {})
        aa_aln = grid / 'aa_baseline' / 'families' / fid / 'AA' / 'alignment.fasta'
        cohort_fa = grid / 'aa_baseline' / 'families' / fid / 'cohort' / 'aa.fasta'
        fs_path = REPO / 'runs/optuna_alphabet/local_cohort/family_status' / f'{fid}.json'
        deltas = delta_by_fid.get(fid, [])
        entry = {
            'aa_score': int(row['score']) if row.get('score') else None,
            'aa_root_score': int(row['root_score']) if row.get('root_score') else None,
            'aa_root_score_nr': int(row['root_score_nr']) if row.get('root_score_nr') else None,
            'n_taxa': int(row['n_taxa']) if row.get('n_taxa') else None,
            'score_status': row.get('score_status'),
            'grid_mean_delta': round(float(np.mean(deltas)), 2) if deltas else None,
            'grid_best_delta': max(deltas) if deltas else None,
            'grid_worst_delta': min(deltas) if deltas else None,
            'grid_n_positive': int(sum(1 for d in deltas if d > 0)) if deltas else None,
            'grid_n_combos': len(deltas),
        }
        if aa_aln.exists():
            entry['aa_alignment'] = align_stats(parse_fasta(aa_aln))
        if cohort_fa.exists():
            lens = [len(v) for v in parse_fasta(cohort_fa).values()]
            entry['cohort_seq_len_min_med_max'] = [min(lens), int(np.median(lens)), max(lens)]
        if fs_path.exists():
            fs = json.loads(fs_path.read_text())
            entry['status'] = fs.get('status')
            entry['anomalies'] = fs.get('anomalies')
        res[fid] = entry
    # correlations vs mean delta
    feats = ['n_taxa']
    def getv(e, key):
        if key == 'n_taxa':
            return e.get('n_taxa')
        if key == 'aa_root_score':
            return math.log(e['aa_root_score']) if e.get('aa_root_score') else None
        al = e.get('aa_alignment') or {}
        return al.get(key)
    corr = {}
    for key in ['n_taxa', 'mean_identity', 'gap_fraction', 'variable_fraction',
                'alignment_length', 'aa_root_score']:
        xs, ys = [], []
        for e in res.values():
            if e.get('grid_mean_delta') is None:
                continue
            v = getv(e, key)
            if v is None:
                continue
            xs.append(v)
            ys.append(e['grid_mean_delta'])
        if len(xs) >= 5:
            r = pearson(xs, ys)
            corr[key] = {'pearson_r': round(r, 3) if r == r else None, 'n': len(xs)}
    return {'per_family': res, 'correlations_vs_mean_delta': corr}


# --------------------------------------------------------------------- report

def fmt_table(headers, rows):
    out = ['| ' + ' | '.join(headers) + ' |',
           '|' + '|'.join('---' for _ in headers) + '|']
    for r in rows:
        out.append('| ' + ' | '.join(str(c) for c in r) + ' |')
    return '\n'.join(out)


def write_report(out: Path, results: dict, args):
    lines = ['# Stage-0 TCS-gap diagnostics', '',
             f'Bundle: `{args.bundle}` | Grid: `{args.grid}` | Sections: {args.sections}', '']
    d1 = results.get('d1')
    if d1:
        pooled = d1['pooled']
        lines += ['## D1 — Codebook usage (cohort structures → bundle encoder)', '',
                  f"Pooled: effective alphabet **{pooled['perplexity_effective_alphabet']} / 40** "
                  f"(entropy {pooled['entropy_bits']} bits), dead codes **{pooled['dead_codes']}**, "
                  f"top-5 share {pooled['top5_code_share']}.", '',
                  fmt_table(['family', 'eff_alphabet', 'dead', 'top5_share',
                             'len_exact_frac', 'len_mean_rel_diff', 'status'],
                            [[fid, v.get('perplexity_effective_alphabet'),
                              v.get('dead_codes'), v.get('top5_code_share'),
                              v.get('length_exact_match_frac'),
                              v.get('length_mean_rel_diff'), v.get('status')]
                             for fid, v in d1['per_family'].items()]), '']
    d2 = results.get('d2')
    if d2:
        s = d2.get('summary', {})
        lines += ['## D2 — Signal preservation (code alignment vs AA alignment)', '']
        if s:
            lines += [f"p-distance correlation across {s['n_families']} families: "
                      f"mean Pearson **{s['mean_pearson']}**, median {s['median_pearson']}; "
                      f"frac r≥0.7: {s['frac_r_ge_0.7']}, frac r<0.4: {s['frac_r_lt_0.4']}.", '']
        lines += [fmt_table(['family', 'r', 'rho', 'code_pdist', 'code_len',
                             'aa_pdist', 'aa_len', 'code_ent', 'aa_ent'],
                            [[fid, v.get('pdist_corr_pearson'), v.get('pdist_corr_spearman'),
                              round(v['code']['mean_pdist'], 3) if 'code' in v else None,
                              v['code']['alignment_length'] if 'code' in v else None,
                              round(v['aa']['mean_pdist'], 3) if 'aa' in v else None,
                              v['aa']['alignment_length'] if 'aa' in v else None,
                              round(v['code']['mean_entropy_bits'], 2) if 'code' in v else None,
                              round(v['aa']['mean_entropy_bits'], 2) if 'aa' in v else None]
                             for fid, v in d2['per_family'].items()]), '']
    d3 = results.get('d3')
    if d3:
        sm, mm, bl = d3['submat'], d3['mafftmat'], d3['blosum62_reference']
        lines += ['## D3 — Matrix health', '',
                  fmt_table(['metric', 'learned_submat', 'learned_mafftmat', 'BLOSUM62_ref'],
                            [['size / entries', sm['size'], mm['size'], 20],
                             ['effective codes (pi entropy)', sm['pi_effective_codes'], '—', '—'],
                             ['dead codes (pi<0.005)', sm['pi_dead_codes_lt_0.005'], '—', '—'],
                             ['top-5 share', sm['pi_top5_share'], '—', '—'],
                             ['diag mean±std', '—', f"{mm['diag_mean']}±{mm['diag_std']}",
                              f"{bl['diag_mean']}±{bl['diag_std']}"],
                             ['off-diag mean±std', f"{sm['exchangeability_mean']}±{sm['exchangeability_std']}",
                              f"{mm['off_mean']}±{mm['off_std']}",
                              f"{bl['off_mean']}±{bl['off_std']}"],
                             ['separation (diag−off)', '—', mm['separation'], bl['separation']],
                             ['SNR (sep/off_std)', '—', mm['snr'], bl['snr']],
                             ['range ratio (max/min)', sm['exchangeability_range_ratio'], '—', '—']]),
                  '',
                  f"Separation ratio learned/BLOSUM: **{d3['separation_ratio_learned_vs_blosum']}** | "
                  f"SNR ratio: **{d3['snr_ratio_learned_vs_blosum']}**", '',
                  f"Consistency: corr(mafftmat diag, pi) = {d3['consistency']['corr_mafftmat_diag_vs_pi']}, "
                  f"corr(mafftmat offdiag, exchangeability) = "
                  f"{d3['consistency']['corr_mafftmat_offdiag_vs_exchangeability']}, "
                  f"symmetric = {d3['consistency']['mafftmat_symmetric']}", '',
                  f"Q validity: {d3['submat']['q_validity']}", '']
    d4 = results.get('d4')
    if d4:
        lines += ['## D4 — Family profiles vs TCS gap', '',
                  fmt_table(['family', 'mean_Δ', 'best_Δ', 'worst_Δ', 'n_pos/12',
                             'n_taxa', 'aa_score', 'aa_ident', 'gap_frac', 'var_frac', 'aln_len'],
                            [[fid, v.get('grid_mean_delta'), v.get('grid_best_delta'),
                              v.get('grid_worst_delta'),
                              f"{v.get('grid_n_positive')}/{v.get('grid_n_combos')}",
                              v.get('n_taxa'), v.get('aa_score'),
                              round(v['aa_alignment']['mean_identity'], 3) if v.get('aa_alignment') else None,
                              round(v['aa_alignment']['gap_fraction'], 3) if v.get('aa_alignment') else None,
                              round(v['aa_alignment']['variable_fraction'], 3) if v.get('aa_alignment') else None,
                              v['aa_alignment']['alignment_length'] if v.get('aa_alignment') else None]
                             for fid, v in sorted(d4['per_family'].items(),
                                                  key=lambda kv: (kv[1].get('grid_mean_delta') is None,
                                                                  kv[1].get('grid_mean_delta') or 0))]),
                  '',
                  'Correlations of mean Δ with family properties: '
                  + json.dumps(d4['correlations_vs_mean_delta']), '']
    (out / 'report.md').write_text('\n'.join(lines))
    print(f'report -> {out / "report.md"}')


# ----------------------------------------------------------------------- main

def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--sections', default='d1,d2,d3,d4')
    ap.add_argument('--families', default='all', help='comma list or "all"')
    ap.add_argument('--bundle', default=str(DEFAULT_BUNDLE))
    ap.add_argument('--grid', default=str(DEFAULT_GRID))
    ap.add_argument('--out', default=str(DEFAULT_OUT))
    ap.add_argument('--threads', type=int, default=2)
    ap.add_argument('--maxiterate', type=int, default=1000,
                    help='mafft maxiterate for code alignment (AA chain uses 1000)')
    ap.add_argument('--force', action='store_true', help='re-encode even if cached')
    args = ap.parse_args()

    sections = [s.strip().lower() for s in args.sections.split(',') if s.strip()]
    bundle, grid, out = Path(args.bundle), Path(args.grid), Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    if args.families == 'all':
        families = [l.strip() for l in (grid / 'families.txt').read_text().split() if l.strip()]
    else:
        families = [f.strip() for f in args.families.split(',') if f.strip()]

    # bundle encoder path + size
    pts = sorted(bundle.glob('*.pt'))
    if not pts:
        sys.exit(f'no encoder .pt in {bundle}')
    encoder = pts[0]
    size = int(json.loads((bundle / 'bundle.json').read_text()).get('num_embeddings', 40)) \
        if (bundle / 'bundle.json').exists() else 40
    cfg = {'foldtree2_repo': str(REPO), 'device': 'cpu', 'mafft': MAFFT}
    bundle_d = {'encoder': str(encoder), 'mafftmat': str(next(bundle.glob('*_mafftmat.mtx')))}

    results = {}
    t0 = time.time()
    if 'd1' in sections or 'd2' in sections:
        print(f'D1/D2 encoding {len(families)} families (size={size}, '
              f'maxiterate={args.maxiterate}, threads={args.threads})')
    if 'd1' in sections:
        print('== D1 code usage ==')
        results['d1'] = d1_code_usage(families, cfg, bundle_d, size, grid, out,
                                      args.threads, args.maxiterate, args.force)
    if 'd2' in sections:
        print('== D2 signal ==')
        results['d2'] = d2_signal(families, grid, out, args.maxiterate)
    if 'd3' in sections:
        print('== D3 matrix health ==')
        results['d3'] = d3_matrix_health(bundle)
        sm = results['d3']['submat']
        print(f"  submat: eff_codes={sm['pi_effective_codes']}/40 dead_pi={sm['pi_dead_codes_lt_0.005']} "
              f"top5={sm['pi_top5_share']} range_ratio={sm['exchangeability_range_ratio']}")
        print(f"  mafftmat vs BLOSUM: sep_ratio={results['d3']['separation_ratio_learned_vs_blosum']} "
              f"snr_ratio={results['d3']['snr_ratio_learned_vs_blosum']}")
    if 'd4' in sections:
        print('== D4 family profiles ==')
        results['d4'] = d4_family_profiles(families, grid, out)
        for k, v in results['d4']['correlations_vs_mean_delta'].items():
            print(f'  corr(mean_delta, {k}) = {v["pearson_r"]} (n={v["n"]})')

    results['meta'] = {'args': vars(args), 'seconds': round(time.time() - t0, 1),
                       'bundle_encoder': str(encoder), 'size': size}
    (out / 'results.json').write_text(json.dumps(results, indent=1, default=str))
    print(f'results -> {out / "results.json"} ({results["meta"]["seconds"]}s)')
    write_report(out, results, args)


if __name__ == '__main__':
    main()
