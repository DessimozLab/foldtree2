#!/usr/bin/env python3
"""Compare root_score vs plain TCS (score) across all local eval runs.

Run families on disk (same 25 marker-gene families, same AA baseline):
- grid_prod40/<COMBO>/   12 eval-knob combos (mafft_maxiterate x rate-het),
                         method tag PROD40 (knob-invariant encoder/submat)
- hen_eval/<TAG>/        henikoff weight_mode arms (HEN03/04/06)
- submat_screen/eval/<TAG>/  submat OAT arms (FID020/045, PAIRBEST, BGUNIF,
                         SCALE07/13)
AA reference: grid_prod40/aa_baseline (method AA).

For every run: raw means + paired deltas vs AA for all three metrics
(score/TCS, root_score, root_score_nr), family-level SD, paired SE of the
mean delta. Cross-run analyses: eval-knob sensitivity (grid), arm-level
metric agreement, pooled per-family delta correlation (Pearson + Spearman),
and per-metric noise comparison.

Outputs: JSON + markdown report; re-runnable against the stratified
cohort output dirs once those exist (pass --extra-root <dir> for more
runs nested as <dir>/<TAG>/families/<fid>/<TAG>/tcs/score.json).
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
OPT = ROOT / 'runs' / 'optuna_alphabet'
METRICS = ('score', 'root_score', 'root_score_nr')


def rows_under(dirpath: Path, method: str) -> dict:
    out = {}
    for p in sorted(dirpath.rglob('score.json')):
        if 'families' not in p.parts:
            continue
        d = json.loads(p.read_text())
        if d.get('method') == method and d.get('score_status') == 'defined':
            out[d['family']] = d
    return out


def paired(aa: dict, rows: dict):
    fams = sorted(set(aa) & set(rows))
    return {m: np.array([rows[f][m] - aa[f][m] for f in fams]) for m in METRICS}


def stats(d: np.ndarray) -> dict:
    n = len(d)
    sd = float(d.std(ddof=1)) if n > 1 else float('nan')
    se = sd / math.sqrt(n) if n else float('nan')
    return {'mean': round(float(d.mean()), 3), 'sd_families': round(sd, 3),
            'se_mean': round(se, 3), 'ci95': [round(float(d.mean() - 1.96 * se), 3),
                                              round(float(d.mean() + 1.96 * se), 3)],
            'n': n}


def spearman(x: np.ndarray, y: np.ndarray) -> float:
    def rank(v):
        order = np.argsort(v)
        r = np.empty(len(v))
        r[order] = np.arange(len(v))
        return r
    return float(np.corrcoef(rank(x), rank(y))[0, 1])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--json-out', default=str(OPT / 'root_vs_tcs_comparison.json'))
    ap.add_argument('--md-out', default=str(OPT / 'root_vs_tcs_report.md'))
    ap.add_argument('--extra-root', action='append', default=[])
    args = ap.parse_args()

    aa = rows_under(OPT / 'grid_prod40' / 'aa_baseline', 'AA')
    if len(aa) < 25:
        sys.exit(f'AA baseline incomplete: {len(aa)} rows')

    runs = {}  # name -> (rows, kind)
    for combo in sorted((OPT / 'grid_prod40').glob('PROD40_*')):
        if combo.is_dir():
            runs[combo.name] = (rows_under(combo, 'PROD40'), 'grid')
    for tag_dir in sorted((OPT / 'hen_eval').glob('HEN*')):
        if tag_dir.is_dir():
            runs[tag_dir.name] = (rows_under(tag_dir, tag_dir.name), 'hen')
    for tag_dir in sorted((OPT / 'submat_screen' / 'eval').iterdir()):
        if tag_dir.is_dir():
            runs[tag_dir.name] = (rows_under(tag_dir, tag_dir.name), 'screen')
    for extra in args.extra_root:
        for tag_dir in sorted(Path(extra).iterdir()):
            if tag_dir.is_dir():
                runs[f'{Path(extra).name}/{tag_dir.name}'] = (
                    rows_under(tag_dir, tag_dir.name), 'extra')

    per_run, pooled = {}, []
    for name, (rows, kind) in runs.items():
        if not rows:
            continue
        d = paired(aa, rows)
        per_run[name] = {
            'kind': kind, 'n': len(rows),
            'raw_means': {m: round(float(np.mean([rows[f][m] for f in sorted(rows)])), 2)
                          for m in METRICS},
            **{f'delta_{m}': stats(d[m]) for m in METRICS},
        }
        fams = sorted(set(aa) & set(rows))
        pooled.append((name, {f: (rows[f]['score'] - aa[f]['score'],
                                  rows[f]['root_score'] - aa[f]['root_score'])
                              for f in fams}))

    # eval-knob sensitivity across grid combos (same encoder/submat)
    grid_runs = {k: v for k, v in per_run.items() if v['kind'] == 'grid'}
    knob = {}
    for m, dk in ((m, f'delta_{m}') for m in METRICS):
        means = [v[dk]['mean'] for v in grid_runs.values()]
        knob[m] = {'min': round(min(means), 3), 'max': round(max(means), 3),
                   'range': round(max(means) - min(means), 3)}
    # arm-level metric agreement (hen + screen + extra): |delta| ranks
    arms = {k: v for k, v in per_run.items() if v['kind'] != 'grid'}
    pooled_x = np.array([dx for _, f in pooled for dx, _ in f.values()])
    pooled_y = np.array([dy for _, f in pooled for _, dy in f.values()])
    corr = {'pearson_deltas': round(float(np.corrcoef(pooled_x, pooled_y)[0, 1]), 3),
            'spearman_deltas': round(spearman(pooled_x, pooled_y), 3),
            'n_pairs': int(len(pooled_x))}
    # noise comparison: mean paired SE per metric across runs
    noise = {m: round(float(np.mean([v[f'delta_{m}']['se_mean'] for v in per_run.values()])), 3)
             for m in METRICS}

    out = {'aa_baseline': {'n': len(aa),
                           'raw_means': {m: round(float(np.mean([aa[f][m] for f in aa])), 2)
                                         for m in METRICS}},
           'per_run': per_run, 'grid_knob_sensitivity': knob,
           'pooled_delta_correlation': corr, 'mean_paired_se': noise}
    Path(args.json_out).write_text(json.dumps(out, indent=2))

    # markdown report
    L = ['# root_score vs TCS (score) across local runs', '',
         f'AA baseline: n={len(aa)}, raw means ' +
         ', '.join(f'{m}={out["aa_baseline"]["raw_means"][m]}' for m in METRICS), '',
         '## Per-run (paired deltas vs AA, n=25)', '',
         '| run | kind | raw TCS | raw root | ΔTCS [se] | Δroot [se] | Δroot_nr [se] |',
         '|---|---|---|---|---|---|---|']
    for name in sorted(per_run, key=lambda k: (per_run[k]['kind'], k)):
        v = per_run[name]
        cells = []
        for m in METRICS:
            s = v[f'delta_{m}']
            cells.append(f"{s['mean']:+.2f} [{s['se_mean']:.2f}]")
        L.append(f"| {name} | {v['kind']} | {v['raw_means']['score']} | "
                 f"{v['raw_means']['root_score']} | {cells[0]} | {cells[1]} | {cells[2]} |")
    L += ['', '## Grid eval-knob sensitivity (12 combos, identical encoder/submat)', '']
    for m in METRICS:
        k = knob[m]
        L.append(f"- {m}: run-mean range {k['range']} (min {k['min']}, max {k['max']})")
    L += ['', '## Cross-metric agreement', '',
          f"- pooled per-family deltas (all runs): pearson r={corr['pearson_deltas']}, "
          f"spearman rho={corr['spearman_deltas']} (n={corr['n_pairs']})",
          f"- mean paired SE by metric: " +
          ', '.join(f'{m}={noise[m]}' for m in METRICS), '']
    Path(args.md_out).write_text('\n'.join(L))
    print(json.dumps({'aa_raw': out['aa_baseline']['raw_means'],
                      'grid_knob': knob, 'corr': corr, 'noise_se': noise}, indent=1))
    print(f'written: {args.json_out}\nwritten: {args.md_out}')


if __name__ == '__main__':
    main()
