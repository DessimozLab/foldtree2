#!/usr/bin/env python3
"""Optuna controller for the FoldTree2 learned-alphabet search.

Each trial: sample knobs -> render a trial spec -> run
scripts/optuna_alphabet/trial_pipeline.py (train on the half set, encode the
reference pool, compile substitution matrices) -> evaluate -> report.

Objective: mean paired delta TCS (trial method minus AA) computed by the slim
local runner (remote_runner.py) ON THIS PC against the frozen local family
cohort (runs/optuna_alphabet/local_cohort/plan.json). Curnagl is dropped for
this iteration. Search priority: alphabet size, RAxML evolutionary-model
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
# Deterministic first-N families (sorted ids) for local screening evaluation;
# winning configurations get the full frozen cohort before deployment.
LOCAL_EVAL_FAMILIES = 25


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
        'fident_thresh': trial.suggest_float('fident_thresh', 0.20, 0.45),
        'pair_row': trial.suggest_categorical('pair_row', ['first', 'best']),
        'weight_mode': weight_mode,
        # tau is consumed only when weight_mode=henikoff. Evidence
        # (hen_eval, 25 families, m100/+I): none->henikoff worth ~+0.4-0.6
        # TCS, but tau 0.3/0.4/0.6 deltas are within noise. Suggest
        # conditionally so TPE never spends a dimension on an inert value;
        # range widened to cover the tested 0.3 anchor.
        'henikoff_tau': (trial.suggest_float('henikoff_tau', 0.3, 0.8)
                         if weight_mode == 'henikoff' else 0.6),
        'bg_mode': trial.suggest_categorical('bg_mode', ['accession', 'uniform']),
        'scaling_factor': trial.suggest_float('scaling_factor', 0.7, 1.3),
    }
    spec_eval = {
        # Consumed by the slim runner. The RAxML evolutionary model is the
        # primary search axis. RAxML-NG 1.2.2 has no --search-rate flag, so the
        # old raxml_plus_g/raxml_search_rate knobs are replaced by the rate
        # heterogeneity category: '+I' (v11 baseline) | '+I+G4' | '+G4'.
        'raxml_rate_het': trial.suggest_categorical('raxml_rate_het',
                                                    ['+I', '+I+G4', '+G4']),
        # MAFFT iterative-refinement passes: 0 = none, 1000 = v11 protocol.
        # Plausible middle values informed by grid_starting_points.py results.
        'mafft_maxiterate': trial.suggest_categorical('mafft_maxiterate',
                                                      [0, 100, 400, 1000]),
    }
    return spec_training, spec_submat, spec_eval


def build_spec(trial_id, spec_training, spec_submat, spec_eval):
    if int(spec_training['num_embeddings']) not in ALPHABET_SIZES:
        raise ValueError(f'num_embeddings must be one of {ALPHABET_SIZES}')
    return {
        'trial_id': trial_id,
        'base_config': 'configs/production_alphabet.yaml',
        'dataset': '/mnt/data2/datasets/ft2_train_half.h5',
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
    """Mean paired delta TCS via the slim runner ON THIS PC (frozen cohort)."""
    trial_id = spec['trial_id']
    plan = root / 'local_cohort' / 'plan.json'
    if not plan.is_file():
        raise FileNotFoundError(
            f'local cohort plan missing: {plan}; build it with '
            'scripts/optuna_alphabet/build_local_cohort.py first')
    cohort = json.loads(plan.read_text())
    family_ids = sorted(cohort['families'])[:LOCAL_EVAL_FAMILIES]
    if not family_ids:
        raise ValueError('local cohort plan contains no families')
    fam_file = root / trial_id / 'families.txt'
    fam_file.parent.mkdir(parents=True, exist_ok=True)
    fam_file.write_text('\n'.join(family_ids) + '\n')
    cmd = [sys.executable, '-u',
           str(ROOT / 'scripts' / 'optuna_alphabet' / 'remote_runner.py'),
           '--plan', str(plan), '--output-dir', str(root / trial_id / 'tcs'),
           '--families', '@' + str(fam_file), '--methods', f'AA,{trial_id}',
           '--bundle', str(root / trial_id / 'bundle'), '--trial-name', trial_id,
           '--knobs', json.dumps(spec.get('eval', {})), '--aggregate']
    env = dict(os.environ)
    env['CUDA_VISIBLE_DEVICES'] = str(gpu)
    with open(controller_log, 'a') as fh:
        fh.write(f'\n===== local runner @ {time.strftime("%F %T")} =====\n')
        fh.write(' '.join(map(str, cmd)) + '\n')
        fh.flush()
        rc = subprocess.run(cmd, cwd=ROOT, stdout=fh, stderr=subprocess.STDOUT,
                            env=env).returncode
    if rc != 0:
        raise RuntimeError(f'local runner failed rc={rc}; see {controller_log}')
    summary = json.loads((root / trial_id / 'tcs' / 'summary.json').read_text())
    entry = summary['deltas'][trial_id]
    if not entry['paired_families']:
        raise RuntimeError('local runner produced no paired TCS families')
    trial.set_user_attr('paired_families', entry['paired_families'])
    trial.set_user_attr('undefined_families', entry['undefined_families'])
    trial.set_user_attr('mean_delta_root_score', entry.get('mean_delta_root_score'))
    return entry['mean_delta_score']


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