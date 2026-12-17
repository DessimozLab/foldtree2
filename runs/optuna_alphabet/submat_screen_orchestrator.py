#!/usr/bin/env python
"""Submat knob OAT screen orchestrator (2026-12-17).

Screens the four never-tested makesubmat knobs one-at-a-time on the FIXED
prod40 encoder + knob-invariant encoded pool (no retraining):

    FID020    fident_thresh 0.30 -> 0.20   (stricter identity filter)
    FID045    fident_thresh 0.30 -> 0.45   (looser identity filter)
    PAIRBEST  pair_row first -> best       (highest bits-score row per pair)
    BGUNIF    bg_mode accession -> uniform (uniform 1/k background)
    SCALE07   scaling_factor 1.0 -> 0.7    (RAxML-side matrix scaling only)
    SCALE13   scaling_factor 1.0 -> 1.3    (RAxML-side matrix scaling only)

Everything else stays at production defaults (weight_mode none, pseudocount
1e-20, alignment seed 42). Reference arm: prod40-none compiled with the same
defaults, evaluated in grid_prod40/PROD40_m100__I (aggregate delta vs AA:
-6.2 / -38.04 / -20.04). Henikoff arms (+0.4..0.6 vs none) are in
hen_eval/comparison.json for context.

Compile: makesubmat WITHOUT --encode_alns on the prod40 encoder (hardlinked
as <stem>.pt) and the byte-identical prod40c_none encoded fasta; device cpu;
~3 min/variant. Outputs land flat in submat_screen/ (outdir_base = modeldir).

Eval protocol identical to hen_eval: 25 sorted cohort families, mafft
maxiterate 100, RAxML-NG +I, 10 starts, seed 42, threads 1, GPU 1 (encode
bursts), 60 s stagger, idempotent per-family stages via remote_runner.

Stages: preflight -> compile -> bundle -> eval -> aggregate. Aggregate writes
comparison.json + report.md: paired deltas vs the shared AA baseline AND vs
the none reference, plus matrix-level diagnostics (pair counts, log-odds
range, distance of each variant's submat to the none submat) as a cheap
interpretation layer.

Usage:
    python runs/optuna_alphabet/submat_screen_orchestrator.py --stage all
    python runs/optuna_alphabet/submat_screen_orchestrator.py \
        --stage compile --only FID020
"""
import argparse
import glob as globmod
import hashlib
import json
import math
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path('/home/dmoi/projects/foldtree2')
sys.path.insert(0, str(ROOT / 'scripts' / 'optuna_alphabet'))
from grid_starting_points import score_rows, per_family_deltas, aggregate_deltas  # noqa: E402

RUNS = ROOT / 'runs' / 'optuna_alphabet'
SCREEN = RUNS / 'submat_screen'
BUNDLES = SCREEN / 'bundles'
EVAL_DIR = SCREEN / 'eval'

ENCODER_SRC = RUNS / 'prod40_henikoff_bundle' / 'prod40h.pt'
ENCODER_MD5 = '84782e9c7af826266663c1709797192d'
ENCODED_SRC = RUNS / 'henikoff_prod40' / 'prod40c_none_aln_encoded.fasta'
ENCODED_MD5 = 'ca3891b1c5ffac25a3a66cce536116e0'
NONE_SUBMAT = RUNS / 'henikoff_prod40' / 'prod40c_none_submat.txt'

PLAN = RUNS / 'local_cohort' / 'plan.json'
HEN_FAMILIES = RUNS / 'hen_eval' / 'families.txt'
RUNNER = ROOT / 'scripts' / 'optuna_alphabet' / 'remote_runner.py'
AA_BASELINE = RUNS / 'grid_prod40' / 'aa_baseline'
NONE_REF_DIR = RUNS / 'grid_prod40' / 'PROD40_m100__I'
DATADIR = '/mnt/data2/datasets'
DATASET = 'foldtree2/structalnfinal.h5'

KNOBS = {'mafft_maxiterate': 100, 'raxml_rate_het': '+I',
         'raxml_starts': 10, 'raxml_seed': 42}

# tag -> (stem suffix, extra makesubmat flags, human description)
VARIANTS = {
    'FID020':   ('fid020',   ['--fident_thresh', '0.20'], 'fident_thresh 0.30 -> 0.20'),
    'FID045':   ('fid045',   ['--fident_thresh', '0.45'], 'fident_thresh 0.30 -> 0.45'),
    'PAIRBEST': ('pairbest', ['--pair_row', 'best'],      'pair_row first -> best'),
    'BGUNIF':   ('bgunif',   ['--bg_mode', 'uniform'],    'bg_mode accession -> uniform'),
    'SCALE07':  ('scale07',  ['--scaling_factor', '0.7'], 'scaling_factor 1.0 -> 0.7'),
    'SCALE13':  ('scale13',  ['--scaling_factor', '1.3'], 'scaling_factor 1.0 -> 1.3'),
}


def stem(tag):
    return 'prod40s_' + VARIANTS[tag][0]


def log(msg):
    print(f'[{time.strftime("%F %T")}] {msg}', flush=True)


def md5sum(path):
    h = hashlib.md5()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def sha256sum(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def hardlink(src: Path, dst: Path):
    """Hardlink src->dst; fall back to copy if links fail (cross-device)."""
    if dst.exists():
        return
    try:
        os.link(src, dst)
    except OSError:
        import shutil
        shutil.copy2(src, dst)


def parse_submat(path):
    """RAxML submat: whitespace floats, lower triangle incl. diagonal."""
    vals = np.array([float(t) for t in Path(path).read_text().split()])
    # solve n(n+1)/2 == len(vals)
    n = int((math.isqrt(1 + 8 * len(vals)) - 1) // 2)
    if n * (n + 1) // 2 != len(vals):
        raise ValueError(f'{path}: {len(vals)} tokens is not a triangular number')
    return vals, n


# ---------------------------------------------------------------- stages

def preflight():
    SCREEN.mkdir(parents=True, exist_ok=True)
    for src, want in ((ENCODER_SRC, ENCODER_MD5), (ENCODED_SRC, ENCODED_MD5)):
        if not src.exists():
            log(f'PREFLIGHT FAIL: missing {src}')
            sys.exit(1)
        got = md5sum(src)
        if got != want:
            log(f'PREFLIGHT FAIL: {src.name} md5 {got} != {want}')
            sys.exit(1)
        log(f'md5 ok: {src.name}')
    if not NONE_SUBMAT.exists():
        log(f'PREFLIGHT FAIL: missing {NONE_SUBMAT}')
        sys.exit(1)
    n_aln = len(globmod.glob(os.path.join(DATADIR, 'struct_align', '*', 'allvall.csv')))
    log(f'struct_align allvall.csv count: {n_aln}')
    if n_aln == 0:
        log('PREFLIGHT FAIL: no alignment files under ' + DATADIR)
        sys.exit(1)


def compile_one(tag):
    s = stem(tag)
    submat_p = SCREEN / f'{s}_submat.txt'
    mtx_p = SCREEN / f'{s}_mafftmat.mtx'
    metrics_p = SCREEN / f'{s}_metrics.json'
    if submat_p.exists() and mtx_p.exists() and metrics_p.exists():
        log(f'{tag}: compile artifacts already present; skip')
        return True
    hardlink(ENCODER_SRC, SCREEN / f'{s}.pt')
    hardlink(ENCODED_SRC, SCREEN / f'{s}_aln_encoded.fasta')
    cmd = [sys.executable, '-u', '-m', 'foldtree2.makesubmat',
           '--modelname', s, '--modeldir', str(SCREEN),
           '--datadir', DATADIR, '--dataset', DATASET, '--device', 'cpu',
           '--metrics-json', str(metrics_p),
           '--mafftmat', f'{s}_mafftmat.mtx', '--submat', f'{s}_submat.txt',
           ] + VARIANTS[tag][1]
    logf_path = SCREEN / f'compile_{s}.log'
    log(f'{tag}: compiling -> {logf_path.name} ({" ".join(VARIANTS[tag][1])})')
    t0 = time.time()
    with open(logf_path, 'w') as logf:
        rc = subprocess.call(cmd, cwd=ROOT, stdout=logf, stderr=subprocess.STDOUT)
    dt = time.time() - t0
    if rc != 0:
        log(f'{tag}: COMPILE FAILED rc={rc} after {dt:.0f}s (see {logf_path})')
        return False
    m = json.loads(metrics_p.read_text())
    vals, n = parse_submat(submat_p)
    if m.get('matrix_size') != 40 or n != 40:
        log(f'{tag}: COMPILE SANITY FAIL matrix_size={m.get("matrix_size")} n={n}')
        return False
    log(f'{tag}: compiled ok in {dt:.0f}s | pairs={m["total_pair_counts"]:.3g} '
        f'nonzero={m["nonzero_pairs"]} logodds[{m["log_odds_min"]:.2f},{m["log_odds_max"]:.2f}]')
    return True


def compile_stage(tags):
    ok = {}
    for tag in tags:
        ok[tag] = compile_one(tag)
    failed = [t for t, v in ok.items() if not v]
    if failed:
        log(f'compile stage finished with failures: {failed}')
        sys.exit(1)
    log('compile stage done')


def bundle_one(tag):
    s = stem(tag)
    bdir = BUNDLES / tag
    bdir.mkdir(parents=True, exist_ok=True)
    files = {'encoder': SCREEN / f'{s}.pt',
             'submat': SCREEN / f'{s}_submat.txt',
             'mafftmat': SCREEN / f'{s}_mafftmat.mtx'}
    hashes = {}
    for key, src in files.items():
        dst = bdir / src.name
        hardlink(src, dst)
        hashes[src.name] = sha256sum(dst)
    bundle = {
        'trial_id': f'submat_screen_{tag.lower()}',
        'status': 'artifacts_validated',
        'screen': 'submat-knob-oat-2026-12-17',
        'base': 'prod40 encoder (md5 ' + ENCODER_MD5 + ') + prod40c_none encoded fasta (md5 ' + ENCODED_MD5 + ')',
        'variant_flags': dict(zip(VARIANTS[tag][1][::2], VARIANTS[tag][1][1::2])),
        'description': VARIANTS[tag][2],
        'sha256': hashes,
        'note': ('compile-only (no --encode_alns), device cpu, all other knobs at production '
                 'defaults (weight_mode none, pseudocount 1e-20, seed 42). '
                 'scaling_factor affects the RAxML matrix only; the MAFFT log-odds matrix is unscaled.'),
    }
    (bdir / 'bundle.json').write_text(json.dumps(bundle, indent=2))
    return bundle


def bundle_stage(tags):
    for tag in tags:
        bundle_one(tag)
        log(f'{tag}: bundle assembled at {BUNDLES / tag}')
    log('bundle stage done')


def eval_stage(tags):
    plan = json.loads(PLAN.read_text())
    families = sorted(plan['families'])[:25]
    fam_file = SCREEN / 'families.txt'
    fam_file.write_text('\n'.join(families) + '\n')
    if HEN_FAMILIES.exists():
        hen_fams = HEN_FAMILIES.read_text().split()
        if hen_fams != families:
            log('FATAL: family list differs from hen_eval — deltas would not be comparable')
            sys.exit(1)
        log(f'{len(families)} families (identical to hen_eval)')
    else:
        log(f'{len(families)} families')

    env = dict(os.environ)
    env['CUDA_VISIBLE_DEVICES'] = '1'
    procs = []
    for tag in tags:
        out_dir = EVAL_DIR / tag
        out_dir.mkdir(parents=True, exist_ok=True)
        cmd = [sys.executable, '-u', str(RUNNER),
               '--plan', str(PLAN), '--output-dir', str(out_dir),
               '--families', '@' + str(fam_file),
               '--methods', tag,
               '--bundle', str(BUNDLES / tag), '--trial-name', tag,
               '--knobs', json.dumps(KNOBS), '--aggregate',
               '--threads', '1']
        logf = open(out_dir / 'run.log', 'a')
        proc = subprocess.Popen(cmd, cwd=ROOT, stdout=logf,
                                stderr=subprocess.STDOUT, env=env)
        procs.append((tag, proc, logf))
        log(f'launched {tag} pid={proc.pid}')
        time.sleep(60)  # stagger GPU encode bursts, as in hen_eval / grid

    rcs = {}
    for tag, proc, logf in procs:
        rc = proc.wait()
        logf.close()
        rcs[tag] = rc
        log(f'{tag} rc={rc}')
    bad = [t for t, rc in rcs.items() if rc != 0]
    if bad:
        log(f'WARNING: eval arms failed (idempotent — rerun --stage eval after fixing): {bad}')
    (SCREEN / 'eval_returncodes.json').write_text(json.dumps(rcs, indent=2))
    log('eval stage done')


def matrix_diag(tag):
    s = stem(tag)
    v_vals, n = parse_submat(SCREEN / f'{s}_submat.txt')
    n_vals, _ = parse_submat(NONE_SUBMAT)
    diff = v_vals - n_vals
    r = float(np.corrcoef(v_vals, n_vals)[0, 1]) if np.std(v_vals) > 0 else float('nan')
    m = json.loads((SCREEN / f'{s}_metrics.json').read_text())
    return {
        'distance_to_none': {'mean_abs_diff': float(np.mean(np.abs(diff))),
                             'max_abs_diff': float(np.max(np.abs(diff))),
                             'pearson_r': r},
        'total_pair_counts': m['total_pair_counts'],
        'nonzero_pairs': m['nonzero_pairs'],
        'log_odds_min': m['log_odds_min'],
        'log_odds_max': m['log_odds_max'],
        'mean_diagonal_score': m['mean_diagonal_score'],
        'mean_off_diagonal_score': m['mean_off_diagonal_score'],
        'files_processed': m['processing']['files_processed'],
    }


def aggregate_stage(tags):
    baseline_rows = score_rows(AA_BASELINE)
    none_rows = score_rows(NONE_REF_DIR)
    none_vs_aa = aggregate_deltas(per_family_deltas(baseline_rows, none_rows, 'PROD40'))
    log(f'none reference vs AA: {none_vs_aa}')

    comparison = {'screen': 'submat-knob-oat-2026-12-17', 'knobs': KNOBS,
                  'reference_prod40_none_m100_I': none_vs_aa, 'variants': {}}
    for tag in tags:
        entry = {'description': VARIANTS[tag][2],
                 'variant_flags': dict(zip(VARIANTS[tag][1][::2], VARIANTS[tag][1][1::2]))}
        try:
            entry['matrix_diag'] = matrix_diag(tag)
        except Exception as exc:
            entry['matrix_diag'] = {'error': str(exc)}
        try:
            rows = score_rows(EVAL_DIR / tag)
            entry['aggregate_vs_aa'] = aggregate_deltas(per_family_deltas(baseline_rows, rows, tag))
            entry['aggregate_vs_none'] = aggregate_deltas(per_family_deltas(none_rows, rows, tag))
            entry['per_family_vs_none'] = per_family_deltas(none_rows, rows, tag)
        except Exception as exc:
            entry['eval_error'] = str(exc)
        comparison['variants'][tag] = entry
        log(f'{tag}: vs_aa={entry.get("aggregate_vs_aa")} vs_none={entry.get("aggregate_vs_none")}')

    (SCREEN / 'comparison.json').write_text(json.dumps(comparison, indent=2))
    write_report(comparison)
    log('comparison.json + report.md written')


def write_report(c):
    lines = ['# Submat knob OAT screen — prod40 fixed bundle (2026-12-17)', '']
    lines.append('Protocol: 25 sorted cohort families, m100/+I/starts10/seed42, threads 1. '
                 'Compile-only variants on the prod40 encoder + knob-invariant encoded pool.')
    lines.append('')
    ref = c['reference_prod40_none_m100_I']
    lines.append(f"Reference (prod40-none, production defaults): mean ΔTCS vs AA = "
                 f"{ref.get('mean_delta_score')}, root {ref.get('delta_root')}, "
                 f"root_nr {ref.get('delta_root_nr')}")
    lines.append('')
    lines.append('| variant | change | ΔTCS vs AA (mean/root/root_nr) | Δ vs none (mean/root/root_nr) '
                 '| pairs | logodds range | mat dist to none (mean|Δ|, r) |')
    lines.append('|---|---|---|---|---|---|---|')
    for tag, e in c['variants'].items():
        a = e.get('aggregate_vs_aa', {})
        v = e.get('aggregate_vs_none', {})
        d = e.get('matrix_diag', {})
        dist = d.get('distance_to_none', {})
        lines.append(
            f"| {tag} | {e['description']} "
            f"| {a.get('mean_delta_score')}/{a.get('delta_root')}/{a.get('delta_root_nr')} "
            f"| {v.get('mean_delta_score')}/{v.get('delta_root')}/{v.get('delta_root_nr')} "
            f"| {d.get('total_pair_counts', 0):.3g} "
            f"| [{d.get('log_odds_min', 0):.2f}, {d.get('log_odds_max', 0):.2f}] "
            f"| {dist.get('mean_abs_diff', 0):.3f}, {dist.get('pearson_r', 0):.3f} |")
    lines.append('')
    lines.append('Context: henikoff weight_mode arms scored -5.56..-5.8 mean ΔTCS vs AA '
                 '(vs none -6.2), i.e. weight_mode was worth ~+0.4..0.6. A variant "does '
                 'something" if its Δ vs none is clearly outside the run-to-run/noise band '
                 'and the matrix-distance diagnostic agrees.')
    (SCREEN / 'report.md').write_text('\n'.join(lines) + '\n')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--stage', default='all',
                    choices=['all', 'preflight', 'compile', 'bundle', 'eval', 'aggregate'])
    ap.add_argument('--only', default=None, help='comma-separated variant tags')
    args = ap.parse_args()
    tags = [t.strip() for t in args.only.split(',')] if args.only else list(VARIANTS)
    unknown = [t for t in tags if t not in VARIANTS]
    if unknown:
        log(f'unknown tags: {unknown}; known: {list(VARIANTS)}')
        sys.exit(1)

    if args.stage in ('all', 'preflight'):
        preflight()
    if args.stage in ('all', 'compile'):
        compile_stage(tags)
    if args.stage in ('all', 'bundle'):
        bundle_stage(tags)
    if args.stage in ('all', 'eval'):
        eval_stage(tags)
    if args.stage in ('all', 'aggregate'):
        aggregate_stage(tags)
    log('SCREEN_DONE')


if __name__ == '__main__':
    main()
