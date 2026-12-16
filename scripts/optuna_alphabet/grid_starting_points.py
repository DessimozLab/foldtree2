#!/usr/bin/env python
"""Grid of plausible MAFFT/RAxML knob combos on a fixed bundle -> Optuna starting points.

The AA mark to beat is knob-invariant (v11 default: --localpair --maxiterate
1000, evo model LG+G+I), so it is recorded ONCE as a shared baseline in
<out>/aa_baseline and each combo (one remote_runner.py invocation, knob set
pinned per output dir via its stage signature) runs the trial method only.
Per-combo deltas are paired against that single baseline, then aggregated
into a ranked grid_results.json + grid_seeding.json.

Combos run in parallel; every inference stays single-threaded and seed-42
(v11 protocol). Launches are staggered so GPU encode phases (shared with any
concurrent training) do not collide.

Usage:
  python scripts/optuna_alphabet/grid_starting_points.py \
      --plan runs/optuna_alphabet/local_cohort/plan.json \
      --bundle runs/optuna_alphabet/encmeasure/bundle \
      --trial-name PROD10 --n-families 10 --gpu 1
  # dry run (print commands only):
  python scripts/optuna_alphabet/grid_starting_points.py --plan P --bundle B --dry-run
"""
from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RUNNER = ROOT / 'scripts' / 'optuna_alphabet' / 'remote_runner.py'
RATE_HET_OPTIONS = ('+I', '+I+G4', '+G4')


def digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + '\n')


def combo_id(maxiterate, rate_het):
    return f'm{maxiterate}_' + rate_het.replace('+', '_')


def check_bundle(bundle_dir):
    bundle_dir = Path(bundle_dir)
    encoders = sorted(bundle_dir.glob('*.pt'))
    submats = sorted(bundle_dir.glob('*_submat.txt'))
    mtxs = sorted(bundle_dir.glob('*_mafftmat.mtx'))
    if not (encoders and submats and mtxs):
        raise SystemExit(f'bundle incomplete in {bundle_dir}')
    return {'encoder': str(encoders[0]), 'submat': str(submats[0]),
            'mafftmat': str(mtxs[0]),
            'sha256': {k: digest(v) for k, v in
                       (('encoder', encoders[0]), ('submat', submats[0]),
                        ('mafftmat', mtxs[0]))}}


def score_rows(root):
    """(family, method) -> score.json row for every completed stage under root."""
    rows = {}
    for score_path in sorted(Path(root).glob('families/*/*/tcs/score.json')):
        data = json.loads(score_path.read_text())
        rows[(data['family'], data['method'])] = data
    return rows


def per_family_deltas(baseline_rows, combo_rows, trial_name):
    """Paired trial-vs-shared-AA deltas; the AA side comes from the one baseline run."""
    families = sorted({fam for fam, _ in combo_rows}
                      | {fam for fam, method in baseline_rows if method == 'AA'})
    out = []
    for family in families:
        aa = baseline_rows.get((family, 'AA'))
        trial = combo_rows.get((family, trial_name))
        entry = {'family': family,
                 'aa_status': aa['score_status'] if aa else 'missing',
                 'trial_status': trial['score_status'] if trial else 'missing'}
        if aa and trial and aa['score_status'] == 'defined' \
                and trial['score_status'] == 'defined':
            for key in ('score', 'root_score', 'root_score_nr'):
                entry['delta_' + key] = trial[key] - aa[key]
            entry['paired'] = True
        else:
            entry['paired'] = False
        out.append(entry)
    return out


def aggregate_deltas(entries):
    """Mirror of the runner's aggregate semantics over grid-paired entries."""
    deltas = {'score': [], 'root_score': [], 'root_score_nr': []}
    paired = undefined = missing = 0
    for entry in entries:
        if entry['aa_status'] == 'missing' or entry['trial_status'] == 'missing':
            missing += 1
            continue
        if entry['aa_status'] != 'defined' or entry['trial_status'] != 'defined':
            undefined += 1
            continue
        paired += 1
        for key in deltas:
            deltas[key].append(entry['delta_' + key])
    agg = {'paired_families': paired, 'undefined_families': undefined,
           'missing_families': missing}
    for key, values in deltas.items():
        agg['mean_delta_' + key] = (sum(values) / len(values)) if values else None
    return agg


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--plan', required=True)
    parser.add_argument('--bundle', required=True)
    parser.add_argument('--trial-name', default='PROD')
    parser.add_argument('--n-families', type=int, default=10,
                        help='first N sorted family ids (0 = all)')
    parser.add_argument('--maxiterate', type=int, nargs='+', default=[100, 1000])
    parser.add_argument('--rate-het', nargs='+', default=list(RATE_HET_OPTIONS),
                        choices=RATE_HET_OPTIONS)
    parser.add_argument('--raxml-starts', type=int, default=10)
    parser.add_argument('--raxml-seed', type=int, default=42)
    parser.add_argument('--threads', type=int, default=1)
    parser.add_argument('--stagger', type=float, default=60.0,
                        help='seconds between combo launches (GPU-encode spacing)')
    parser.add_argument('--out', default=str(ROOT / 'runs' / 'optuna_alphabet' / 'grid'))
    parser.add_argument('--gpu', type=int, default=None,
                        help='set CUDA_VISIBLE_DEVICES for all combos')
    parser.add_argument('--dry-run', action='store_true')
    parser.add_argument('--top-k', type=int, default=3)
    args = parser.parse_args()

    plan_path = Path(args.plan)
    if not plan_path.is_file():
        raise SystemExit(f'plan not found: {plan_path}')
    plan = json.loads(plan_path.read_text())
    if not plan.get('families'):
        raise SystemExit('plan contains no families')
    families = sorted(plan['families'])
    if args.n_families:
        families = families[:args.n_families]

    args.bundle = str(Path(args.bundle).resolve())
    bundle = check_bundle(args.bundle)
    out = Path(args.out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    fam_file = out / 'families.txt'
    fam_file.write_text('\n'.join(families) + '\n')

    env = dict(os.environ)
    if args.gpu is not None:
        env['CUDA_VISIBLE_DEVICES'] = str(args.gpu)

    def launch(entry):
        Path(entry['dir']).mkdir(parents=True, exist_ok=True)
        logf = open(Path(entry['dir']) / 'run.log', 'a')
        logf.write(f'\nGRID LAUNCH {time.strftime("%F %T")} '
                   f'plan_sha256={digest(plan_path)}\n')
        logf.flush()
        proc = subprocess.Popen(entry['cmd'], cwd=ROOT, stdout=logf,
                                stderr=subprocess.STDOUT, env=env)
        logf.close()  # child holds its own dup'ed fd
        return proc

    # The AA mark to beat is knob-invariant: record it ONCE, shared by all combos.
    baseline_dir = out / 'aa_baseline'
    baseline = {'id': 'aa_baseline', 'knobs': {}, 'dir': str(baseline_dir),
                'cmd': [sys.executable, '-u', str(RUNNER),
                        '--plan', str(plan_path), '--output-dir', str(baseline_dir),
                        '--families', '@' + str(fam_file),
                        '--methods', 'AA', '--aggregate',
                        '--threads', str(args.threads)]}
    combos = [baseline]
    procs = []
    if args.dry_run:
        print(' '.join(map(str, baseline['cmd'])))
    else:
        procs.append((baseline, launch(baseline)))

    for maxiterate, rate_het in itertools.product(args.maxiterate, args.rate_het):
        cid = combo_id(maxiterate, rate_het)
        combo_dir = out / f'{args.trial_name}_{cid}'
        knobs = {'mafft_maxiterate': maxiterate, 'raxml_rate_het': rate_het,
                 'raxml_starts': args.raxml_starts, 'raxml_seed': args.raxml_seed}
        cmd = [sys.executable, '-u', str(RUNNER),
               '--plan', str(plan_path), '--output-dir', str(combo_dir),
               '--families', '@' + str(fam_file),
               '--methods', args.trial_name,
               '--bundle', str(args.bundle), '--trial-name', args.trial_name,
               '--knobs', json.dumps(knobs), '--aggregate',
               '--threads', str(args.threads)]
        entry = {'id': cid, 'knobs': knobs, 'dir': str(combo_dir),
                 'cmd': cmd, 'log': str(combo_dir / 'run.log')}
        combos.append(entry)
        if args.dry_run:
            print(' '.join(map(str, cmd)))
            continue
        procs.append((entry, launch(entry)))
        if len(procs) > 1:
            time.sleep(args.stagger)

    if args.dry_run:
        print(f'\ndry run: {len(combos) - 1} combos + shared AA baseline, '
              f'{len(families)} families')
        return 0

    rc_by_id = {}
    for combo, proc in procs:
        rc = proc.wait()
        rc_by_id[combo['id']] = rc
        print(f'run {combo["id"]} rc={rc}', flush=True)

    baseline_rows = score_rows(baseline_dir)
    baseline_ref = [
        {'family': fam,
         **{key: row.get(key) for key in
            ('score_status', 'score', 'root_score', 'root_score_nr')}}
        for (fam, method), row in sorted(baseline_rows.items())
        if method == 'AA']

    results = []
    for combo in combos:
        if combo['id'] == 'aa_baseline':
            continue
        combo_dir = Path(combo['dir'])
        failures_path = combo_dir / 'failures.json'
        per_family = per_family_deltas(baseline_rows, score_rows(combo_dir),
                                       args.trial_name)
        results.append({
            'id': combo['id'], 'knobs': combo['knobs'], 'dir': str(combo_dir),
            'returncode': rc_by_id[combo['id']],
            'failures': json.loads(failures_path.read_text())
            if failures_path.is_file() else [],
            'delta': aggregate_deltas(per_family),
            'per_family': per_family,
        })

    ranked = sorted(
        (r for r in results if r['delta'] and r['delta'].get('mean_delta_score') is not None),
        key=lambda r: r['delta']['mean_delta_score'], reverse=True)
    payload = {
        'generated': time.strftime('%F %T %z'),
        'plan': str(plan_path), 'plan_sha256': digest(plan_path),
        'bundle': bundle, 'trial_name': args.trial_name,
        'n_families': len(families), 'families': families,
        'threads': args.threads, 'raxml_starts': args.raxml_starts,
        'raxml_seed': args.raxml_seed,
        'aa_baseline': {'dir': str(baseline_dir),
                        'returncode': rc_by_id['aa_baseline'],
                        'note': 'knob-invariant v11 AA reference '
                                '(--localpair --maxiterate 1000, LG+G+I); '
                                'all combo deltas are paired against this run',
                        'per_family': baseline_ref},
        'combos': results,
        'ranking': [{'id': r['id'], 'knobs': r['knobs'],
                     'mean_delta_score': r['delta']['mean_delta_score'],
                     'mean_delta_root_score': r['delta']['mean_delta_root_score'],
                     'paired_families': r['delta']['paired_families'],
                     'undefined_families': r['delta']['undefined_families']}
                    for r in ranked],
    }
    write_json(out / 'grid_results.json', payload)
    write_json(out / 'grid_seeding.json',
               {'source': str(out / 'grid_results.json'),
                'top': payload['ranking'][:args.top_k]})

    print(f'\n=== grid ranking (mean delta score, {args.trial_name} - AA) ===')
    for row in payload['ranking']:
        print(f"{row['id']:>14}  delta_score={row['mean_delta_score']:+.4f}  "
              f"delta_root={row['mean_delta_root_score']:+.4f}  "
              f"paired={row['paired_families']} undefined={row['undefined_families']}")
    for r in results:
        if r not in ranked:
            print(f"{r['id']:>14}  UNRANKED rc={r['returncode']} "
                  f"failures={len(r['failures'])} delta={r['delta']}")
    print(f'\nresults: {out / "grid_results.json"}')
    print(f'seeding: {out / "grid_seeding.json"}')
    return 0 if all(rc == 0 for rc in rc_by_id.values()) else 1


if __name__ == '__main__':
    sys.exit(main())