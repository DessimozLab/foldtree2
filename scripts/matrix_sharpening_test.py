#!/usr/bin/env python
"""Matrix-sharpening (A) + GTR-oracle (B) tests on the cohort families.

A — compilation-side sharpening on the EXISTING prod40 bundle (no retraining).
  D3 diagnostics found the learned mafftmat ~3x flatter than BLOSUM62
  (separation ratio 0.33, SNR ratio 0.63). Variants (2x2 factorial):
    v0_orig         original mafftmat + submat  (control; determinism check:
                    must reproduce grid PROD40_m0__I rooted-tree shas)
    v1_mtx3         mafftmat log-odds x --scale (default 3.0 ~ BLOSUM-
                    equivalent separation 3.06), submat original
    v2_sublam       mafftmat original, submat exchangeabilities smoothed
                    toward their mean by --lambda (default 0.5); pi untouched
    v3_mtx3_sublam  both
  Inference chain = the grid's FT2 path with the encoder step REUSED from
  runs/diagnostics_tcs_gap/encode/<fid>/encoded.hex (encoder output is
  matrix-independent), then hex2maffttext -> mafft --text (variant matrix)
  -> maffttext2hex -> raxml-ng MULTI40_GTR{variant submat}+I.
  Knobs match the grid's most common best combo: maxiterate=0, +I,
  starts=10, seed=42, threads=1.

B — GTR-oracle arms on the AA alignments (reuse aa_baseline alignment.fasta,
  i.e. the AA chain's own maxiterate-1000 output):
    b1_lg           LG+G+I       (sanity: must reproduce aa_baseline scores)
    b2_gtr_sharp    MULTI20_GTR{BLOSUM-mapped, T=--sharp-T}   (range ratio
                    exp(15/T) ~= 148 = learned-submat dynamic range)
    b3_gtr_flat     MULTI20_GTR{T=--flat-T}                   (range ~3.5)
    b4_gtr_uniform  MULTI20_GTR{uniform exchangeabilities}    (structure-free)
  Synthetic 20-state submats: s(i,j) = exp((BLOSUM62_ij - min)/T), mean-
  normalized to 1.0; pi = empirical AA frequencies pooled over the cohort's
  AA alignments. PAML layout mirrors prod40_submat.txt (triangle rows + pi).

Inference and scoring replicate remote_runner (infer_family_method +
score_family_method) exactly: identical tool invocations, negative-branch
clip on node.dist, clipped tree in tcs/tree.nwk, mad -n -s rooting (mad
writes <tree>.rooted itself), TCS via the four baseline functions from
plan.json's baseline_score_source, lineages from plan.json.

Outputs runs/matrix_sharpening_test/{variants/, oracle_matrices/,
results/<mode>/<combo>/<fid>/..., results_<mode>.json, report.md}

Usage:
  python scripts/matrix_sharpening_test.py --smoke     # 1 fam: v0 + b1 sanity
  python scripts/matrix_sharpening_test.py --mode a    # A bulk
  python scripts/matrix_sharpening_test.py --mode b    # B bulk
  python scripts/matrix_sharpening_test.py             # A+B bulk
"""
from __future__ import annotations

import argparse
import json
import math
import shutil
import subprocess
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / 'scripts' / 'optuna_alphabet'))
sys.path.insert(0, str(REPO / 'foldtree2' / 'src' / 'losses'))

from remote_runner import (AA_ORDER, MULTI_ORDER, codebook_bytes, digest,
                           read_fasta, read_paml, run, scoring_functions,
                           splits, tcs, write_fasta, write_json)

# raxml-ng MULTI{n} models use the internal character order MULTI_ORDER
# (digits, then uppercase, ...), NOT amino-acid identity — that is why the
# FT2 codebook maps codes onto MULTI_ORDER. For the B arms on AA alignments,
# relabel state k = AA_ORDER[k] to MULTI_ORDER[k] so the synthetic matrix's
# AA_ORDER-space indices line up with raxml-ng's state indices. Non-standard
# characters (X from U-normalization, B/Z, ...) become gaps.
AA_TO_MULTI = {c: MULTI_ORDER[AA_ORDER.index(c)] for c in AA_ORDER}

BUNDLE = REPO / 'runs/optuna_alphabet/prod40_bundle'
GRID = REPO / 'runs/optuna_alphabet/grid_prod40'
DIAG_ENCODE = REPO / 'runs/diagnostics_tcs_gap/encode'
PLAN = REPO / 'runs/optuna_alphabet/local_cohort/plan.json'
DEFAULT_OUT = REPO / 'runs/matrix_sharpening_test'

# grid m0__I convention (provenance-verified knobs)
KNOBS = {'mafft_maxiterate': 0, 'raxml_starts': 10, 'raxml_seed': 42,
         'raxml_rate_het': '+I', 'threads': 1}

SMOKE_FAMILIES = ['1059708']
DEFAULT_FAMILIES = ['1067279', '1067310', '1049256', '1066375',   # worst 4
                    '1067291', '1067302',                          # mid negatives
                    '1058813', '1059708', '1067301', '1067286',    # best 4
                    '1044643']                                     # +1 in 12/12

ALL_VARIANTS = ['v0_orig', 'v1_mtx3', 'v2_sublam', 'v3_mtx3_sublam']
ALL_ARMS = ['b1_lg', 'b2_gtr_sharp', 'b3_gtr_flat', 'b4_gtr_uniform']


# ------------------------------------------------------------------ plan/util

def load_plan():
    plan = json.loads(PLAN.read_text())
    cfg = plan['config']
    return {
        'families': plan['families'],
        'mafft': cfg['mafft'],
        'mad': cfg['mad'],
        'raxml_ng': cfg['raxml_ng'],
        'baseline_score_source': cfg['baseline_score_source'],
    }


# ------------------------------------------------------------ variant matrices

def scale_mafftmat(src: Path, dst: Path, factor: float):
    """Scale every log-odds value, preserving the file's line/pair structure."""
    out_lines = []
    for line in src.read_text().splitlines():
        line = line.strip()
        if not line:
            out_lines.append('')
            continue
        a, b, v = line.split()
        out_lines.append(f'{a} {b} {float(v) * factor!r}')
    dst.parent.mkdir(parents=True, exist_ok=True)
    dst.write_text('\n'.join(out_lines) + '\n')


def smooth_submat(src: Path, dst: Path, lam: float, size: int):
    """s' = (1-lam)*s + lam*mean(s) over exchangeabilities; pi untouched.
    Mirrors the source file's line structure exactly."""
    read_paml(src, size)  # validate source first
    lines = src.read_text().splitlines()
    rows = [ln.split() for ln in lines if ln.strip()]
    tri_vals = [float(v) for row in rows[:-1] for v in row]
    mean_s = float(np.mean(tri_vals))
    out_lines = []
    for row in rows[:-1]:
        out_lines.append(' ' + ' '.join(
            f'{(1.0 - lam) * float(v) + lam * mean_s:.6f}' for v in row))
    out_lines.append(' ' + ' '.join(f'{float(v):.6f}' for v in rows[-1]))
    dst.parent.mkdir(parents=True, exist_ok=True)
    dst.write_text('\n'.join(out_lines) + '\n')
    read_paml(dst, size)  # validate output


def cohort_aa_frequencies(families) -> tuple:
    """Empirical 20-state AA frequencies pooled over cohort AA alignments."""
    from blosum import AA_ORDER, BLOSUM62_GRID
    counts = np.zeros(20)
    for fid in families:
        aln = GRID / 'aa_baseline' / 'families' / fid / 'AA' / 'alignment.fasta'
        for line in aln.read_text().splitlines():
            if line.startswith('>') or not line.strip():
                continue
            for ch in line.strip().upper():
                if ch in AA_ORDER:
                    counts[AA_ORDER.index(ch)] += 1
    if counts.min() <= 0:
        raise ValueError(f'cohort AA alignment missing some state: {counts}')
    return counts / counts.sum(), BLOSUM62_GRID


def blosum_gtr_submat(dst: Path, pi: np.ndarray, B, T: float | None,
                      uniform: bool = False):
    """Write a 20-state PAML-format GTR submat from BLOSUM62.

    s(i,j) = exp((B_ij - B_min)/T); uniform=True -> s=1 everywhere.
    Mean-normalized to 1.0. Layout mirrors prod40_submat.txt: leading blank
    line, triangle rows with leading space, pi row.
    """
    B = np.array(B, dtype=float)
    if uniform or T is None:
        s = np.ones((20, 20))
    else:
        s = np.exp((B - B.min()) / T)
    np.fill_diagonal(s, 0.0)
    s = s / s[~np.eye(20, dtype=bool)].mean()
    lines = ['']
    for i in range(1, 20):
        lines.append(' ' + ' '.join(f'{s[i, j]:.6f}' for j in range(i)))
    lines.append(' ' + ' '.join(f'{p:.6f}' for p in pi))
    dst.parent.mkdir(parents=True, exist_ok=True)
    dst.write_text('\n'.join(lines) + '\n')
    read_paml(dst, 20)  # validate


def build_variants(out: Path, scale: float, lam: float, size: int) -> dict:
    vdir = out / 'variants'
    vdir.mkdir(parents=True, exist_ok=True)
    src_mtx = next(BUNDLE.glob('*_mafftmat.mtx'))
    src_sub = next(BUNDLE.glob('*_submat.txt'))
    variants = {
        'v0_orig': {'mafftmat': str(src_mtx), 'submat': str(src_sub)},
        'v1_mtx3': {'mafftmat': str(vdir / f'mtx_x{scale:g}.mtx'),
                    'submat': str(src_sub)},
        'v2_sublam': {'mafftmat': str(src_mtx),
                      'submat': str(vdir / f'sub_lam{lam:g}_submat.txt')},
        'v3_mtx3_sublam': {'mafftmat': str(vdir / f'mtx_x{scale:g}.mtx'),
                           'submat': str(vdir / f'sub_lam{lam:g}_submat.txt')},
    }
    scale_mafftmat(src_mtx, Path(variants['v1_mtx3']['mafftmat']), scale)
    smooth_submat(src_sub, Path(variants['v2_sublam']['submat']), lam, size)
    return variants


def build_oracle_matrices(out: Path, families, T_sharp: float,
                          T_flat: float) -> dict:
    pi, B = cohort_aa_frequencies(families)
    mdir = out / 'oracle_matrices'
    mdir.mkdir(parents=True, exist_ok=True)
    blosum_gtr_submat(mdir / 'gtr_sharp.txt', pi, B, T_sharp)
    blosum_gtr_submat(mdir / 'gtr_flat.txt', pi, B, T_flat)
    blosum_gtr_submat(mdir / 'gtr_uniform.txt', pi, B, None, uniform=True)
    return {'b2_gtr_sharp': str(mdir / 'gtr_sharp.txt'),
            'b3_gtr_flat': str(mdir / 'gtr_flat.txt'),
            'b4_gtr_uniform': str(mdir / 'gtr_uniform.txt')}


# ------------------------------------------------------------------- inference

def parse_aligned_hex(path: Path, size: int) -> dict:
    codes = codebook_bytes(size)
    mapping = {code: MULTI_ORDER[i] for i, code in enumerate(codes)}
    aligned, name = {}, None
    for line in path.read_text().splitlines():
        if line.startswith('>'):
            name = line[1:].strip()
            if name in aligned:
                raise ValueError('MAFFT repeated an identifier')
            aligned[name] = ''
        elif line.strip():
            if name is None:
                raise ValueError('Missing aligned hex header')
            aligned[name] += ''.join(
                '-' if t == '--' else mapping[int(t, 16)]
                for t in line.split())
    return aligned


def raxml_infer(dest: Path, alignment: Path, model: str, cfg: dict,
                knobs: dict) -> Path:
    """Mirror remote_runner.infer_ml + BL-opt nr_safe recovery exactly."""
    prefix = dest / 'ml'
    cmd = [cfg['raxml_ng'], '--search', '--redo', '--msa', alignment,
           '--model', model,
           '--tree', f"rand{{{knobs['raxml_starts']}}},"
           f"pars{{{knobs['raxml_starts']}}}",
           '--seed', knobs['raxml_seed'], '--threads', knobs['threads'],
           '--workers', '1', '--prefix', prefix]
    log = Path(str(prefix) + '.command.log')
    try:
        run(cmd, log)
    except subprocess.CalledProcessError as error:
        if (not error.cmd or Path(str(error.cmd[0])).name != 'raxml-ng'
                or '--blopt' in error.cmd or not log.is_file()
                or 'BL opt converged to a worse likelihood score'
                not in log.read_text().rsplit('\nCOMMAND ', 1)[-1]):
            raise
        shutil.copy2(log, dest / 'ml.nr_fast.failed.log')
        run([*cmd, '--blopt', 'nr_safe'], log)
    tree = Path(str(prefix) + '.raxml.bestTree')
    if not tree.is_file():
        raise RuntimeError(f'raxml produced no bestTree for {dest}')
    return tree


def score_combo(dest: Path, family_entry: dict, model: str, cfg: dict,
                knobs: dict, meta: dict) -> dict:
    """Inference + the exact remote_runner scoring chain. Idempotent."""
    from ete3 import Tree
    from remote_runner import write_fasta  # noqa: F401  (alignment written by caller)
    dest.mkdir(parents=True, exist_ok=True)
    score_path = dest / 'tcs' / 'score.json'
    if score_path.is_file():
        return json.loads(score_path.read_text())
    labels = family_entry['labels']
    # alignment taxa check (mirror score_family_method line 348)
    if set(read_fasta(dest / 'alignment.fasta', aligned=True)) != set(labels):
        raise ValueError('Alignment taxa differ from the frozen cohort')
    tree = raxml_infer(dest, dest / 'alignment.fasta', model, cfg, knobs)
    shutil.copy2(tree, dest / 'tree.nwk')
    splits(Tree(str(dest / 'tree.nwk'), format=1), labels)
    # scoring stage (mirror score_family_method): clip on node.dist, clipped
    # tree goes to tcs/tree.nwk, mad writes tcs/tree.nwk.rooted itself
    tcs_dir = dest / 'tcs'
    tcs_dir.mkdir(parents=True, exist_ok=True)
    unrooted = Tree(str(dest / 'tree.nwk'), format=1)
    names = unrooted.get_leaf_names()
    if (len(names) != len(set(names)) or set(names) != set(labels)
            or set(names) != set(family_entry['lineages'])):
        raise ValueError('Tree taxa differ from frozen taxonomy; pruning is forbidden')
    if any(not lineage for lineage in family_entry['lineages'].values()):
        raise ValueError('Missing taxonomy')
    clipped = 0
    for node in unrooted.traverse():
        if not math.isfinite(node.dist):
            raise ValueError('Nonfinite branch length')
        if node.dist < 0:
            node.dist = 0
            clipped += 1
    unrooted.write(outfile=str(tcs_dir / 'tree.nwk'), format=1)
    if sum(node.dist > 0 for node in unrooted.traverse()
           if not node.is_root()) < 3:
        result = {'family': meta['family'],
                  'dataset': family_entry['dataset'], 'method': meta['combo'],
                  'n_taxa': len(labels), 'rooting': 'undefined',
                  'negative_branches_clipped': clipped, 'score': None,
                  'root_score': None, 'root_score_nr': None,
                  'plan_sha256': None, 'rooted_tree_sha256': None,
                  'score_status': 'undefined',
                  'undefined_reason': 'mad_insufficient_positive_branches'}
    else:
        run([cfg['mad'], '-n', '-s', tcs_dir / 'tree.nwk'],
            tcs_dir / 'rooting.log')
        rooted = tcs_dir / 'tree.nwk.rooted'
        rtree = Tree(str(rooted), format=1)
        for node in rtree.traverse():
            if not math.isfinite(node.dist) or node.dist < 0:
                raise ValueError('Invalid rooted branch length')
        result = {'family': meta['family'],
                  'dataset': family_entry['dataset'], 'method': meta['combo'],
                  'n_taxa': len(labels), 'rooting': 'MAD',
                  'negative_branches_clipped': clipped,
                  **tcs(rtree, family_entry['lineages'],
                        scoring_functions(cfg['baseline_score_source'])),
                  'plan_sha256': None, 'rooted_tree_sha256': digest(rooted),
                  'score_status': 'defined', 'undefined_reason': ''}
    result.update({'mode': meta['mode'], 'model': model, 'knobs': knobs,
                   'extra': {k: v for k, v in meta.items()
                             if k not in ('combo', 'family', 'mode')}})
    write_json(score_path, result)
    return result


# ------------------------------------------------------------------ combo runs

def run_a_combo(fid: str, family_entry: dict, variant: str, matrices: dict,
                cfg: dict, out: Path, size: int) -> dict:
    dest = out / 'results' / 'A' / variant / fid
    if (dest / 'tcs' / 'score.json').is_file():
        return json.loads((dest / 'tcs' / 'score.json').read_text())
    src_hex = DIAG_ENCODE / fid / 'encoded.hex'
    if not src_hex.is_file():
        raise FileNotFoundError(f'no cached encoded.hex for {fid} '
                                '(run diagnostics_tcs_gap.py first)')
    dest.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src_hex, dest / 'encoded.hex')
    tools = REPO / 'foldtree2' / 'mafft_tools'
    log = dest / 'command.log'
    run([tools / 'hex2maffttext', dest / 'encoded.hex'], log,
        dest / 'encoded.ASCII')
    run([cfg['mafft'], '--text', '--thread', str(KNOBS['threads']),
         '--localpair', '--maxiterate', str(KNOBS['mafft_maxiterate']),
         '--textmatrix', matrices[variant]['mafftmat'],
         dest / 'encoded.ASCII'], log, dest / 'aligned.ASCII')
    run([tools / 'maffttext2hex', dest / 'aligned.ASCII'], log,
        dest / 'aligned.hex')
    aligned = parse_aligned_hex(dest / 'aligned.hex', size)
    write_fasta(dest / 'alignment.fasta', aligned)  # sorted keys, like runner
    model = (f'MULTI{size}_GTR{{{matrices[variant]["submat"]}}}'
             f'{KNOBS["raxml_rate_het"]}')
    return score_combo(dest, family_entry, model, cfg, KNOBS,
                       {'combo': variant, 'family': fid, 'mode': 'A'})


def run_b_combo(fid: str, family_entry: dict, arm: str, oracle_submats: dict,
                cfg: dict, out: Path) -> dict:
    dest = out / 'results' / 'B' / arm / fid
    if (dest / 'tcs' / 'score.json').is_file():
        return json.loads((dest / 'tcs' / 'score.json').read_text())
    src_aln = GRID / 'aa_baseline' / 'families' / fid / 'AA' / 'alignment.fasta'
    if not src_aln.is_file():
        raise FileNotFoundError(f'no AA alignment for {fid}')
    dest.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src_aln, dest / 'aa_alignment.fasta')  # provenance
    if arm == 'b1_lg':
        model = 'LG+G+I'
        shutil.copy2(src_aln, dest / 'alignment.fasta')
    else:
        # relabel AA -> MULTI_ORDER states for raxml-ng MULTI20 (see header)
        out_lines = []
        for line in src_aln.read_text().splitlines():
            if line.startswith('>'):
                out_lines.append(line)
            else:
                out_lines.append(''.join(AA_TO_MULTI.get(ch, '-')
                                         for ch in line.strip()))
        (dest / 'alignment.fasta').write_text('\n'.join(out_lines) + '\n')
        model = f'MULTI20_GTR{{{oracle_submats[arm]}}}'
    return score_combo(dest, family_entry, model, cfg, KNOBS,
                       {'combo': arm, 'family': fid, 'mode': 'B'})


def family_task(args):
    fid, variants, arms, matrices, oracle_submats, out, size = args
    plan = load_plan()
    entry = plan['families'][fid]
    results = {}
    for variant in variants:
        t0 = time.time()
        try:
            results[variant] = {**run_a_combo(fid, entry, variant, matrices,
                                              plan, out, size),
                                'seconds': round(time.time() - t0, 1)}
        except Exception as exc:
            results[variant] = {'error': f'{type(exc).__name__}: {exc}'}
            print(f'  A {fid}/{variant}: ERROR {results[variant]["error"]}',
                  flush=True)
    for arm in arms:
        t0 = time.time()
        try:
            results[arm] = {**run_b_combo(fid, entry, arm, oracle_submats,
                                          plan, out),
                            'seconds': round(time.time() - t0, 1)}
        except Exception as exc:
            results[arm] = {'error': f'{type(exc).__name__}: {exc}'}
            print(f'  B {fid}/{arm}: ERROR {results[arm]["error"]}',
                  flush=True)
    return fid, results


# -------------------------------------------------------------------- reporting

def aa_reference():
    import csv
    ref = {}
    with open(GRID / 'aa_baseline' / 'scores.csv') as fh:
        for row in csv.DictReader(fh):
            ref[row['family']] = row
    return ref


def grid_v0_reference():
    ref = {}
    for fid_dir in sorted((GRID / 'PROD40_m0__I' / 'families').iterdir()):
        p = fid_dir / 'PROD40' / 'tcs' / 'score.json'
        if p.is_file():
            ref[fid_dir.name] = json.loads(p.read_text())
    return ref


def fmt(headers, rows):
    out = ['| ' + ' | '.join(headers) + ' |',
           '|' + '|'.join('---' for _ in headers) + '|']
    for r in rows:
        out.append('| ' + ' | '.join(str(c) for c in r) + ' |')
    return '\n'.join(out)


def write_report(out: Path, families, mode, results_by_fid):
    ref = aa_reference()
    lines = ['# Matrix-sharpening (A) + GTR-oracle (B) results', '']
    ran_a = mode in ('a', 'both')
    ran_b = mode in ('b', 'both')

    if ran_a:
        gref = grid_v0_reference()
        matches = mism = 0
        for fid in families:
            v0 = results_by_fid.get(fid, {}).get('v0_orig', {})
            g = gref.get(fid)
            if g and v0.get('rooted_tree_sha256'):
                if v0['rooted_tree_sha256'] == g.get('rooted_tree_sha256'):
                    matches += 1
                else:
                    mism += 1
        lines += [f'**Sanity (A)**: V0 vs grid PROD40_m0__I rooted-tree sha: '
                  f'{matches} match, {mism} mismatch (of {len(families)}).', '']
    if ran_b:
        ok = bad = 0
        for fid in families:
            b1 = results_by_fid.get(fid, {}).get('b1_lg', {})
            r = ref.get(fid, {})
            if b1.get('score') is not None and r.get('score'):
                if int(b1['score']) == int(r['score']):
                    ok += 1
                else:
                    bad += 1
        lines += [f'**Sanity (B)**: B1 (LG+G+I) score == aa_baseline score: '
                  f'{ok} match, {bad} mismatch.', '']

    def table(combo, baseline_key):
        rows = []
        for fid in families:
            e = results_by_fid.get(fid, {}).get(combo, {})
            base = (results_by_fid.get(fid, {}).get(baseline_key, {})
                    if baseline_key else {})
            aa = ref.get(fid, {})
            d_aa = (int(e['score']) - int(aa['score'])
                    if e.get('score') is not None and aa.get('score') else None)
            d_base = (int(e['score']) - int(base['score'])
                      if baseline_key and e.get('score') is not None
                      and base.get('score') is not None else None)
            rows.append([fid, e.get('score'), e.get('root_score'),
                         e.get('root_score_nr'), d_aa, d_base,
                         e.get('error', '')[:60]])
        return fmt(['family', 'score', 'root_score', 'root_nr', 'Δ vs AA',
                    'Δ vs ' + (baseline_key or '—'), 'err'], rows)

    if ran_a:
        lines += ['## A — sharpening variants (Δ columns: vs AA baseline, vs V0)', '']
        for v in ALL_VARIANTS[1:]:
            lines += [f'### {v}', '', table(v, 'v0_orig'), '']
        scores = {v: [int(results_by_fid[f][v]['score']) for f in families
                      if results_by_fid.get(f, {}).get(v, {}).get('score')
                      is not None] for v in ALL_VARIANTS}
        lines += ['**Mean score per variant**: ' + json.dumps(
            {v: round(float(np.mean(s)), 2) if s else None
             for v, s in scores.items()}), '']
    if ran_b:
        lines += ['## B — GTR-oracle arms on AA alignments (Δ vs B1)', '']
        for arm in ALL_ARMS[1:]:
            lines += [f'### {arm}', '', table(arm, 'b1_lg'), '']
        scores = {a: [int(results_by_fid[f][a]['score']) for f in families
                      if results_by_fid.get(f, {}).get(a, {}).get('score')
                      is not None] for a in ALL_ARMS}
        lines += ['**Mean score per arm**: ' + json.dumps(
            {a: round(float(np.mean(s)), 2) if s else None
             for a, s in scores.items()}), '']
    (out / 'report.md').write_text('\n'.join(lines))
    print(f'report -> {out / "report.md"}')


# ------------------------------------------------------------------------ main

def main():
    ap = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--mode', choices=['a', 'b', 'both'], default='both')
    ap.add_argument('--families', default=None,
                    help='comma list (default: 11-family set)')
    ap.add_argument('--workers', type=int, default=3)
    ap.add_argument('--out', default=str(DEFAULT_OUT))
    ap.add_argument('--scale', type=float, default=3.0)
    ap.add_argument('--lambda', dest='lam', type=float, default=0.5)
    ap.add_argument('--sharp-T', type=float, default=3.0)
    ap.add_argument('--flat-T', type=float, default=12.0)
    ap.add_argument('--smoke', action='store_true',
                    help='1 family, v0 + b1 only (determinism sanity)')
    args = ap.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    if args.smoke:
        families, mode = SMOKE_FAMILIES, 'both'
        variants, arms = ['v0_orig'], ['b1_lg']
    else:
        families = ([f.strip() for f in args.families.split(',') if f.strip()]
                    if args.families else DEFAULT_FAMILIES)
        mode = args.mode
        variants = ALL_VARIANTS if mode in ('a', 'both') else []
        arms = ALL_ARMS if mode in ('b', 'both') else []

    size = int(json.loads((BUNDLE / 'bundle.json').read_text())['num_embeddings'])
    matrices = build_variants(out, args.scale, args.lam, size) if variants else {}
    oracle_submats = (build_oracle_matrices(out, families, args.sharp_T,
                                            args.flat_T) if arms else {})
    plan = load_plan()
    missing = [f for f in families if f not in plan['families']]
    if missing:
        sys.exit(f'families not in plan.json: {missing}')

    tasks = [(fid, variants, arms, matrices, oracle_submats, out, size)
             for fid in families]
    results = {}
    t0 = time.time()
    if args.workers <= 1:
        for task in tasks:
            fid, res = family_task(task)
            results[fid] = res
    else:
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            futures = {pool.submit(family_task, t): t[0] for t in tasks}
            for fut in as_completed(futures):
                fid, res = fut.result()
                results[fid] = res
                done = {k: ('ok' if 'error' not in v else 'ERR')
                        for k, v in res.items()}
                print(f'{fid}: {done} ({time.time() - t0:.0f}s elapsed)',
                      flush=True)

    (out / f'results_{mode}.json').write_text(
        json.dumps(results, indent=1, default=str))
    print(f'results -> {out / f"results_{mode}.json"} '
          f'({time.time() - t0:.0f}s)')
    write_report(out, families, mode, results)


if __name__ == '__main__':
    main()
