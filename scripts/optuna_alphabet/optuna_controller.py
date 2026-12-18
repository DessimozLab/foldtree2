#!/usr/bin/env python3
"""Optuna controller for the FoldTree2 learned-alphabet search.

Each trial: sample knobs -> render a trial spec -> run
scripts/optuna_alphabet/trial_pipeline.py (train on the half set, encode the
reference pool, compile substitution matrices) -> evaluate -> report.

Objective: mean paired delta TCS (trial method minus AA) computed by the slim
local runner (remote_runner.py) ON THIS PC against the stratified CATH+OMA
cohort (runs/optuna_alphabet/stratified_cohort/plan.json: 200 v11 families,
25 per dataset x divergence-quartile cell; user directive 2026-12-17).
Evaluation is family-sharded across concurrent runner processes;
per-quartile/per-dataset breakdowns are recorded as trial user attrs. The
legacy sorted-25 slice (local_cohort) is frozen as a one-time reference.
Search priority: alphabet size, RAxML evolutionary-model
knobs (raxml_rate_het), and the compiled substitution matrix first, then
loss weights / VQ knobs. Alphabet size is searched over the bench-v11
anchors {10, 20, 30, 40, 50} (user directive 2026-12-17, superseding the
fixed-40 iteration).

Training baseline = the parameters in foldtree2/notebooks/experiments/
test_monodecoders.ipynb (mirrored by configs/production_alphabet.yaml plus
the notebook's decoder choices, fixed in spec_training below).

--objective local-proxy uses validation AA recovery from training_metrics.json
as a screening proxy; it correlates with nothing proven, so treat local-proxy
runs as pipeline tests, not science.

Usage:
  python scripts/optuna_alphabet/optuna_controller.py --dry-run --n-samples 5
  python scripts/optuna_alphabet/optuna_controller.py --n-trials 20 --gpu 1
  # resume/inspect:
  python scripts/optuna_alphabet/optuna_controller.py --report

Storage: sqlite at runs/optuna_alphabet/optuna.db (default).
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import optuna

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_ROOT = ROOT / 'runs' / 'optuna_alphabet'
PIPELINE = ROOT / 'scripts' / 'optuna_alphabet' / 'trial_pipeline.py'

# Screening defaults: half set, fixed epochs/seed so trials stay comparable.
SCREENING_EPOCHS = 40
SCREENING_SEED = 0
# Alphabet size: searched over the bench-v11 FT2 anchors (mean-TCS spread
# ~7 pts across FT2_10..FT2_50 — the largest observed effect of any knob
# family). User directive 2026-12-17 supersedes the fixed-40 iteration.
ALPHABET_SIZE = 40  # v11 baseline; kept as one categorical anchor
ALPHABET_SIZES = [10, 20, 30, 40, 50]
# Stratified cohort evaluation (user directive 2026-12-17): the FULL
# 200-family CATH+OMA cohort per trial, family-sharded across concurrent
# runner processes into one shared output dir. Env overrides:
# FT2_EVAL_SHARDS / FT2_EVAL_THREADS. The legacy sorted-25 slice is no
# longer used for the objective (frozen as one-time reference).
EVAL_SHARDS = int(os.environ.get('FT2_EVAL_SHARDS', '8'))
EVAL_THREADS = int(os.environ.get('FT2_EVAL_THREADS', '2'))


def define_search_space(trial):
    """Sample one trial's knobs. Training + submat knobs run locally;
    eval knobs are recorded in the spec for the remote runner."""
    import optuna
    spec_training = {
        'epochs': SCREENING_EPOCHS,
        'seed': SCREENING_SEED,
        'val_seed': 7,
        # Alphabet size: categorical over the v11 anchors (directive
        # 2026-12-17; previously fixed at 40).
        'num_embeddings': trial.suggest_categorical('num_embeddings', ALPHABET_SIZES),
        # Notebook baseline decoder architecture (test_monodecoders.ipynb),
        # fixed for every trial so all searches sit on the same baseline.
        'sequence_use_xsatransformer': True,
        'sequence_use_cnn_decoder': True,
        'learning_rate': trial.suggest_float('learning_rate', 3e-5, 3e-4, log=True),
        'commitment_cost': trial.suggest_float('commitment_cost', 0.3, 1.5),
        'vqweight': trial.suggest_float('vqweight', 0.05, 0.30),
        # Active retention levers (user directive 2026-12-15): training focuses
        # on amino-acid retention (xweight -> aa_reconstruction_loss) and
        # contact-point retention (edgeweight/logitweight on
        # ('res','contactPoints','res') edges).
        'edgeweight': trial.suggest_float('edgeweight', 0.02, 0.20),
        'logitweight': trial.suggest_float('logitweight', 0.02, 0.20),
        'xweight': trial.suggest_float('xweight', 0.02, 0.20),
        # Angles / SS / quat / FFT2 decoding are EXCLUDED from the loss
        # (user directive). The notebook decoder config never instantiates
        # these heads (CNN_geo_Decoder output_rt/output_angles/output_ss/
        # output_fft default False; geometry_transformer commented out in
        # build_notebook_mono_configs), so those losses are structurally 0.
        # Weights pinned to 0.0 for explicitness; never suggested by TPE.
        'fft2weight': 0.0,
        'angles_weight': 0.0,
        'ss_weight': 0.0,
        'quat_geo_weight': 0.0,
        'quat_angle_weight': 0.0,
        'aa_decoder_dropout': trial.suggest_float('aa_decoder_dropout', 0.0, 0.05),
        'sequence_dropout': trial.suggest_float('sequence_dropout', 0.0, 0.05),
    }
    weight_mode = trial.suggest_categorical('weight_mode', ['none', 'henikoff'])
    spec_submat = {
        # KEPT dims (2): fident_thresh has matrix-side leverage (pair counts
        # vary ±30%; OAT screen 2026-12-17 vs none: 0.20 -> +0.20 dTCS,
        # 0.45 -> -0.72 — weak but directional; the 200-family cohort
        # re-resolves it). weight_mode: henikoff OAT deltas +0.36..+0.64
        # (t=1.4-1.6 at n=25); at n=200 the paired SE shrinks ~2.8x, so a
        # real effect becomes resolvable.
        'fident_thresh': trial.suggest_float('fident_thresh', 0.20, 0.45),
        'weight_mode': weight_mode,
        # tau FIXED at 0.6 (user directive 2026-12-17, pre-run dimension
        # reduction B5a): hen_eval showed tau 0.3/0.4/0.6 deltas within noise
        # (bootstrap n=25: none->henikoff paired effects ~+0.4-0.6 TCS,
        # t<2). TPE must not spend a dimension on an inert knob.
        'henikoff_tau': 0.6,
        # PRUNED dims (B5b, OAT submat screen 2026-12-17, paired bootstrap
        # n=25 vs the none reference grid_prod40/PROD40_m100__I; evidence:
        # runs/optuna_alphabet/submat_screen/bootstrap_screen_verdicts.json):
        # - pair_row 'best': compiles the IDENTICAL matrix (mean|delta|=
        #   0.000, r=1.000); dTCS +0.08 — structurally inert.
        # - bg_mode 'uniform': changes the matrix heavily (r=0.480, log-odds
        #   range [-4.82, 2.84]) but dTCS -0.04 [-1.32, +1.08] — no
        #   objective effect (its +6.76 dRoot shift is off-objective).
        # - scaling_factor 0.7/1.3: -0.36/+0.36 dTCS, CIs straddle 0;
        #   matrix nearly identical (r~0.99) — scaling is RAxML-side only.
        'pair_row': 'first',
        'bg_mode': 'accession',
        'scaling_factor': 1.0,
    }
    spec_eval = {
        # Eval protocol FIXED (user directive 2026-12-17, pre-run item B4):
        # m100/m400/m1000 gave identical TCS on prod40 (grid evidence), and
        # searching raxml_rate_het lets a trial "win" by picking a friendlier
        # tree model instead of a better encoder/submat. Pinning to the
        # reference protocol (m100/+I, starts 10, seed 42 supplied by the
        # runner) makes the objective a pure model comparison, directly
        # comparable to every existing reference arm (none/hen/grid/screen).
        'raxml_rate_het': '+I',
        'mafft_maxiterate': 100,
    }
    return spec_training, spec_submat, spec_eval


def build_spec(trial_id, spec_training, spec_submat, spec_eval):
    if int(spec_training['num_embeddings']) not in ALPHABET_SIZES:
        raise ValueError(f'num_embeddings must be one of {ALPHABET_SIZES}')
    return {
        'trial_id': trial_id,
        'base_config': 'configs/production_alphabet.yaml',
        # mk2 migration (user decision 2026-12-18, verdict in
        # vault/insights/mk2-converter-ab.md / commit 8ed9500): screening
        # trials train on the mk2-schema half-set (same 10,044 accessions and
        # key order as the legacy half-set, so the val_seed=7 split is
        # identical). Enqueued WAITING trials resolve this at start time.
        'dataset': '/home/dmoi/projects/foldtree2/runs/mk2_ab/ft2_train_half_mk2.h5',
        'num_embeddings': spec_training['num_embeddings'],
        'training': spec_training,
        'submat': spec_submat,
        'eval': spec_eval,
    }


def run_pipeline(spec_path, gpu, log_path):
    cmd = [sys.executable, '-u', str(PIPELINE), '--spec', str(spec_path),
           '--gpu', str(gpu)]
    with open(log_path, 'a') as fh:
        fh.write(f'\n===== pipeline @ {time.strftime("%F %T")} =====\n')
        fh.flush()
        rc = subprocess.run(cmd, cwd=ROOT, stdout=fh, stderr=subprocess.STDOUT).returncode
    return rc


def objective_local_proxy(trial, spec, root, gpu, controller_log):
    """Screening proxy: validation AA recovery. NOT a science objective."""
    trial_dir = root / spec['trial_id']
    rc = run_pipeline(root / 'specs' / f'{spec["trial_id"]}.json', gpu, controller_log)
    result_path = trial_dir / 'result.json'
    if rc != 0 or not result_path.exists():
        raise RuntimeError(f'pipeline failed rc={rc} (see {controller_log})')
    result = json.loads(result_path.read_text())
    tm = result.get('training_metrics') or {}
    # training_metrics.json layout: {best_val_loss, config, train, validation}
    val = tm.get('validation') or {}
    val_aa = val.get('aa_accuracy')
    if val_aa is None:
        # fallback: scan for any val*aa* accuracy-like number (never *_loss)
        def scan(obj):
            if isinstance(obj, dict):
                for k, v in obj.items():
                    if 'aa' in str(k).lower() and 'loss' not in str(k).lower() \
                            and isinstance(v, (int, float)):
                        yield v
                    scan(v)
            elif isinstance(obj, list):
                for item in obj:
                    scan(item)
        vals = [v for v in scan(tm) if v == v]  # drop NaN
        val_aa = max(vals) if vals else 0.0
    trial.set_user_attr('val_aa_recovery', float(val_aa))
    trial.set_user_attr('best_val_loss', tm.get('best_val_loss'))
    trial.set_user_attr('timings', result.get('timings', {}))
    return float(val_aa)


def objective_local(trial, spec, root, gpu, controller_log):
    """Full local objective: train+encode+compile, then TCS vs AA on this PC."""
    trial_dir = root / spec['trial_id']
    rc = run_pipeline(root / 'specs' / f'{spec["trial_id"]}.json', gpu, controller_log)
    if rc != 0:
        raise RuntimeError(f'pipeline failed rc={rc} (see {controller_log})')
    result = json.loads((trial_dir / 'result.json').read_text())
    trial.set_user_attr('status', result.get('status'))
    tm = result.get('training_metrics') or {}
    val = tm.get('validation') or {}
    if val.get('aa_accuracy') is not None:
        trial.set_user_attr('val_aa_recovery', float(val['aa_accuracy']))
    return evaluate_local(trial, spec, root, gpu, controller_log)


def evaluate_local(trial, spec, root, gpu, controller_log):
    """Mean paired delta TCS on the stratified 200-family cohort, sharded.

    Family-sharded across EVAL_SHARDS concurrent runner processes into one
    shared output dir (disjoint family sets -> no write races; AA rows are
    provenance-gated per family, so the baseline is computed once per cohort
    and reused by later trials). Failed shards retry once (provenance makes
    retries cheap: completed family stages are skipped). Deltas are computed
    from raw score rows (avoids --aggregate races between shards), with
    per-quartile and per-dataset breakdowns recorded as trial user attrs.
    """
    trial_id = spec['trial_id']
    plan = root / 'stratified_cohort' / 'plan.json'
    if not plan.is_file():
        raise FileNotFoundError(
            f'stratified cohort plan missing: {plan}; build it with '
            'scripts/optuna_alphabet/build_stratified_cohort.py first')
    cohort = json.loads(plan.read_text())
    family_ids = sorted(cohort['families'])
    if not family_ids:
        raise ValueError('stratified cohort plan contains no families')
    trial_dir = root / trial_id
    out_dir = trial_dir / 'tcs'
    shard_dir = trial_dir / 'shards'
    shard_dir.mkdir(parents=True, exist_ok=True)
    trial_dir.mkdir(parents=True, exist_ok=True)
    (trial_dir / 'families.txt').write_text('\n'.join(family_ids) + '\n')
    env = dict(os.environ)
    env['CUDA_VISIBLE_DEVICES'] = str(gpu)
    n_shards = max(1, min(EVAL_SHARDS, len(family_ids)))
    # Round-robin so each shard mixes quartiles/datasets (balanced load).
    shards = [family_ids[i::n_shards] for i in range(n_shards)]
    attempts = {i: 0 for i in range(n_shards)}
    pending = list(range(n_shards))
    while pending:
        running = {}
        for idx in pending:
            fam_file = shard_dir / f'shard_{idx}.txt'
            fam_file.write_text('\n'.join(shards[idx]) + '\n')
            cmd = [sys.executable, '-u',
                   str(ROOT / 'scripts' / 'optuna_alphabet' / 'remote_runner.py'),
                   '--plan', str(plan), '--output-dir', str(out_dir),
                   '--families', '@' + str(fam_file), '--methods', f'AA,{trial_id}',
                   '--bundle', str(trial_dir / 'bundle'), '--trial-name', trial_id,
                   '--knobs', json.dumps(spec.get('eval', {})),
                   '--threads', str(EVAL_THREADS)]
            shard_log = f'{controller_log}.shard{idx}'
            fh = open(shard_log, 'a')  # kept open for the subprocess stdout
            fh.write(f'\n===== runner shard {idx} @ {time.strftime("%F %T")} =====\n')
            fh.write(' '.join(map(str, cmd)) + '\n')
            fh.flush()
            proc = subprocess.Popen(cmd, cwd=ROOT, stdout=fh,
                                    stderr=subprocess.STDOUT, env=env)
            running[idx] = (proc, fh)
        still_pending = []
        for idx, (proc, fh) in running.items():
            rc = proc.wait()
            fh.close()
            if rc != 0:
                attempts[idx] += 1
                if attempts[idx] >= 2:
                    raise RuntimeError(
                        f'eval shard {idx} failed rc={rc} after retries; see '
                        f'{shard_log} (partial rows kept in {out_dir})')
                with open(controller_log, 'a') as fh:
                    fh.write(f'[controller] shard {idx} rc={rc}; retrying once\n')
                still_pending.append(idx)
        pending = still_pending
    if str(ROOT / 'scripts' / 'optuna_alphabet') not in sys.path:
        sys.path.insert(0, str(ROOT / 'scripts' / 'optuna_alphabet'))
    from grid_starting_points import per_family_deltas, score_rows
    rows = score_rows(out_dir)
    pf = per_family_deltas(rows, rows, trial_id)
    paired = [r for r in pf if r.get('paired')]
    if not paired:
        raise RuntimeError('stratified eval produced no paired TCS families')
    deltas = {r['family']: r['delta_score'] for r in paired}
    mean_delta = sum(deltas.values()) / len(deltas)
    strat = cohort.get('stratification', {})
    by_quartile, by_dataset = {}, {}
    for fam, d in deltas.items():
        info = strat.get(fam, {})
        for bucket, key in ((by_quartile, info.get('quartile')),
                            (by_dataset, info.get('dataset'))):
            if key:
                bucket.setdefault(key, []).append(d)
    breakdown = {
        'by_quartile': {k: round(sum(v) / len(v), 4) for k, v in sorted(by_quartile.items())},
        'by_dataset': {k: round(sum(v) / len(v), 4) for k, v in sorted(by_dataset.items())},
    }
    root_deltas = [r['delta_root_score'] for r in paired
                   if r.get('delta_root_score') is not None]
    trial.set_user_attr('paired_families', len(paired))
    trial.set_user_attr('undefined_families', len(pf) - len(paired))
    trial.set_user_attr('mean_delta_root_score',
                        sum(root_deltas) / len(root_deltas) if root_deltas else None)
    trial.set_user_attr('delta_breakdown', breakdown)
    trial.set_user_attr('n_families_evaluated', len(deltas))
    with open(controller_log, 'a') as fh:
        fh.write(f'[controller] {trial_id}: mean_delta={mean_delta:.4f} '
                 f'n={len(deltas)} breakdown={breakdown}\n')
    return mean_delta


def report(study, root):
    print(f'study: {study.study_name}  trials: {study.get_trials()}')
    best = study.best_trial
    print(f'best trial #{best.number}: value={best.value}')
    for k, v in best.params.items():
        print(f'  {k}: {v}')
    for k, v in (best.user_attrs or {}).items():
        print(f'  attr {k}: {v}')
    df = study.trials_dataframe(attrs=('number', 'value', 'state', 'duration'))
    print(df.to_string(index=False))


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--root', default=str(DEFAULT_ROOT))
    ap.add_argument('--storage', default=None, help='optuna storage url (default sqlite under --root)')
    ap.add_argument('--study', default='ft2-alphabet-screen')
    ap.add_argument('--n-trials', type=int, default=None)
    ap.add_argument('--gpu', type=int, default=1)
    ap.add_argument('--objective', choices=['local', 'local-proxy', 'remote'],
                    default='local',
                    help='local: full TCS objective on this PC (default); '
                         'local-proxy: val AA recovery only; remote: Curnagl (dropped)')
    ap.add_argument('--dry-run', action='store_true')
    ap.add_argument('--n-samples', type=int, default=3, help='dry-run sample count')
    ap.add_argument('--report', action='store_true')
    args = ap.parse_args()
    os.chdir(ROOT)

    import optuna
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    root = Path(args.root)
    (root / 'specs').mkdir(parents=True, exist_ok=True)
    storage = args.storage or f'sqlite:///{root / "optuna.db"}'
    controller_log = root / 'controller.log'

    if args.report:
        study = optuna.load_study(study_name=args.study, storage=storage)
        report(study, root)
        return

    if args.dry_run:
        for i in range(args.n_samples):
            sampler = optuna.samplers.TPESampler(seed=1234 + i)
            study_tmp = optuna.create_study(study_name=f'dryrun-{i}', storage='sqlite:///:memory:',
                                            sampler=sampler, direction='maximize')
            t = study_tmp.ask()
            tr, sm, ev = define_search_space(t)
            study_tmp.tell(t, 0.0)
            spec = build_spec(f'dryrun{i}', tr, sm, ev)
            print(json.dumps(spec, indent=1))
        return

    study = optuna.create_study(study_name=args.study, storage=storage,
                                sampler=optuna.samplers.TPESampler(seed=1234),
                                direction='maximize')
    study.optimize(lambda t: _objective_wrapper(t, study, root, args),
                   n_trials=args.n_trials, gc_after_trial=True)
    report(study, root)


def _objective_wrapper(trial, study, root, args):
    tr, sm, ev = define_search_space(trial)
    trial_id = f't{trial.number:04d}'
    spec = build_spec(trial_id, tr, sm, ev)
    spec_path = root / 'specs' / f'{trial_id}.json'
    spec_path.write_text(json.dumps(spec, indent=2) + '\n')
    t0 = time.time()
    try:
        if args.objective == 'local-proxy':
            value = objective_local_proxy(trial, spec, root, args.gpu,
                                          root / 'controller.log')
        elif args.objective == 'local':
            value = objective_local(trial, spec, root, args.gpu,
                                    root / 'controller.log')
        else:
            raise NotImplementedError(
                'Curnagl remote evaluation is dropped for this iteration; '
                'use --objective local')
    except Exception as exc:  # noqa: BLE001 - record and let Optuna continue
        with open(root / 'controller.log', 'a') as fh:
            fh.write(f'[controller] trial {trial_id} FAILED: {exc}\n')
        raise optuna.TrialPruned(str(exc))
    trial.set_user_attr('wall_seconds', round(time.time() - t0, 1))
    return value


if __name__ == '__main__':
    main()