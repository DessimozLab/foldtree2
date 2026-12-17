#!/usr/bin/env python
"""Aggregate the pre-run check queue results (B6 seeds, B7 OAT, C11 codebook).

Inputs (under runs/optuna_alphabet/pre_run_checks unless noted):
  seed_eval/    raw score rows for seed0/1/2 (+AA) -> paired deltas vs the
                frozen grid AA baseline -> per-seed mean delta, pairwise seed
                deltas, seed-SD estimate (B6).
  oat/*/training_metrics.json -> val AA accuracy + best val loss vs baseline
                (B7 phase-1 proxy).
  analysis/d1_*/  D1 code-usage outputs -> effective alphabet at sizes
                10/40/50 (C11).
  ../submat_screen/comparison.json (if present) -> tonight's submat OAT
                verdicts, for scale-comparison in the report.

Writes queue_report.md next to the specs and prints the summary.
"""
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'scripts' / 'optuna_alphabet'))
from grid_starting_points import score_rows, per_family_deltas  # noqa: E402


def read_json(path):
    try:
        return json.loads(Path(path).read_text())
    except (OSError, ValueError):
        return None


def seed_section(ck):
    """B6: per-seed mean delta TCS + pairwise seed deltas + seed SD."""
    baseline = score_rows(ROOT / 'runs/optuna_alphabet/grid_prod40/aa_baseline')
    seed_dir = ck / 'seed_eval'
    if not seed_dir.is_dir():
        return {'status': 'missing seed_eval dir'}
    rows = score_rows(seed_dir)
    per_seed = {}
    for tag in ('seed0', 'seed1', 'seed2'):
        pf = per_family_deltas(baseline, rows, tag)
        vals = {r['family']: r['delta_score'] for r in pf if r.get('paired')}
        if vals:
            per_seed[tag] = vals
    if len(per_seed) < 2:
        return {'status': f'insufficient seed arms: {sorted(per_seed)}',
                'per_seed': {k: len(v) for k, v in per_seed.items()}}
    tags = sorted(per_seed)
    common = sorted(set.intersection(*[set(per_seed[t]) for t in tags]))
    out = {'status': 'ok', 'n_families': len(common), 'per_seed': {}}
    for t in tags:
        x = np.array([per_seed[t][f] for f in common], float)
        out['per_seed'][t] = {'mean': round(float(x.mean()), 3),
                              'sd_families': round(float(x.std(ddof=1)), 3)}
    # pairwise seed deltas on common families
    pair_means, pair_sds = [], []
    for i in range(len(tags)):
        for j in range(i + 1, len(tags)):
            a = np.array([per_seed[tags[i]][f] for f in common], float)
            b = np.array([per_seed[tags[j]][f] for f in common], float)
            d = a - b
            pair_means.append(round(float(d.mean()), 3))
            pair_sds.append(round(float(d.std(ddof=1)), 3))
    out['pairwise_seed_delta_mean'] = pair_means
    out['pairwise_seed_delta_sd'] = pair_sds
    means = [out['per_seed'][t]['mean'] for t in tags]
    out['seed_sd_of_means'] = round(float(np.std(means, ddof=1)), 3) if len(means) > 1 else None
    return out


def oat_section(ck):
    """B7 phase 1: val AA accuracy per loss-weight extreme vs baseline."""
    out = {'status': 'ok', 'variants': {}}
    for d in sorted((ck / 'oat').glob('*/training_metrics.json')) if (ck / 'oat').is_dir() else []:
        tid = d.parent.name
        tm = read_json(d) or {}
        val = (tm.get('validation') or {})
        out['variants'][tid] = {
            'val_aa_accuracy': val.get('aa_accuracy'),
            'best_val_loss': tm.get('best_val_loss'),
        }
    if not out['variants']:
        out['status'] = 'missing oat results'
    base = out['variants'].get('oat_base10', {}).get('val_aa_accuracy')
    if base is not None:
        out['delta_vs_base'] = {
            k: (round(v['val_aa_accuracy'] - base, 4)
                if v.get('val_aa_accuracy') is not None else None)
            for k, v in out['variants'].items()}
    return out


def _find_eff_alphabet(obj, acc):
    """Recursively collect (key-path, value) pairs for effective-alphabet stats."""
    if isinstance(obj, dict):
        for k, v in obj.items():
            if isinstance(v, (int, float)) and not isinstance(v, bool):
                lk = str(k).lower()
                if 'perplexity' in lk or 'effective' in lk or 'dead_codes' in lk \
                        or 'entropy_bits' in lk or 'top5' in lk:
                    acc.append((k, v))
            else:
                _find_eff_alphabet(v, acc)
    elif isinstance(obj, list):
        for v in obj:
            _find_eff_alphabet(v, acc)


def codebook_section(ck):
    """C11: effective-alphabet stats per bundle size from D1 outputs."""
    out = {'status': 'ok', 'bundles': {}}
    analysis = ck / 'analysis'
    if not analysis.is_dir():
        return {'status': 'missing analysis dir'}
    for d in sorted(analysis.glob('d1_*')):
        found = []
        _find_eff_alphabet(_read_all_json(d), found)
        # pooled entry usually carries the headline number; keep aggregate too
        vals = [v for k, v in found if 'perplexity' in k.lower()]
        out['bundles'][d.name] = {
            'n_records': len(found),
            'eff_alphabet_values_sample': vals[:5],
            'eff_alphabet_min_max': [min(vals), max(vals)] if vals else None,
        }
    if not out['bundles']:
        out['status'] = 'missing D1 outputs'
    return out


def _read_all_json(d):
    objs = []
    for p in sorted(Path(d).rglob('*.json')):
        o = read_json(p)
        if o is not None:
            objs.append(o)
    return objs


def knob_scale_section():
    """Context: tonight's submat screen verdicts + bootstrap noise floor."""
    ctx = {}
    comp = read_json(ROOT / 'runs/optuna_alphabet/submat_screen/comparison.json')
    if comp:
        ctx['submat_screen_arms'] = sorted((comp.get('arms') or {}).keys())
    nb = read_json(ROOT / 'runs/optuna_alphabet/pre_run_checks/noise_bootstrap.json')
    if nb:
        ctx['bootstrap_se_mean_delta_n25'] = nb['arms']['none']['se']
        ctx['weight_mode_t_stats'] = {k: v.get('t_stat')
                                      for k, v in nb.items() if k.startswith('paired_')}
    return ctx


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument('--ck', default=str(ROOT / 'runs/optuna_alphabet/pre_run_checks'))
    args = ap.parse_args()
    ck = Path(args.ck)

    seeds = seed_section(ck)
    oat = oat_section(ck)
    codebook = codebook_section(ck)
    ctx = knob_scale_section()

    lines = ['# Pre-run check queue report', '']
    lines.append('## B6 seed sensitivity (mean paired delta TCS vs AA, 25 families)')
    lines.append('```json')
    lines.append(json.dumps(seeds, indent=2))
    lines.append('```')
    if seeds.get('seed_sd_of_means') is not None:
        lines.append(f"- seed SD of per-seed means: **{seeds['seed_sd_of_means']}** TCS")
        lines.append('- Compare against knob-effect scale (weight_mode ~+0.4-0.6 at n=25, '
                     'bootstrap SE +/-1.86; alphabet-size spread ~7 pts on bench v11).')
    lines.append('')
    lines.append('## B7 loss-weight OAT phase 1 (10ep, val AA accuracy proxy)')
    lines.append('```json')
    lines.append(json.dumps(oat, indent=2))
    lines.append('```')
    lines.append('')
    lines.append('## C11 alphabet-size codebook stats (D1, 25-family cohort)')
    lines.append('```json')
    lines.append(json.dumps(codebook, indent=2))
    lines.append('```')
    lines.append('')
    lines.append('## Context')
    lines.append('```json')
    lines.append(json.dumps(ctx, indent=2))
    lines.append('```')
    report = '\n'.join(lines) + '\n'
    (ck / 'queue_report.md').write_text(report)
    print(report)


if __name__ == '__main__':
    main()