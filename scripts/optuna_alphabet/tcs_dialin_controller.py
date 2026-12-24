#!/usr/bin/env python3
"""Optuna controller for the TCS dial-in study (ft2-tcs-dialin).

Objective: maximize the mean paired delta TCS (trial method minus AA) on the
480-family OMA benchmark cohort: runs/optuna_tcs_dialin/oma_cohort/plan.json
= every eligible family of the 500-group OMA manifest
(configs/oma_benchmark_cohort.json; 480 of 499 resolvable, 19 identity-
ambiguous per local_cohort build_report 2026-12-15). Built with
scripts/optuna_alphabet/build_local_cohort.py --stage plan --out
runs/optuna_tcs_dialin/oma_cohort --n-requested 500.

Trial protocol (user-approved 2026-12-24): 40-epoch training on the mk2
half-set + the FULL 480-family sharded eval per trial (~11-13 h/trial;
eval SE ~±0.4 resolves the top K x MI cells that the 25-family grid could
not, whose SE was ±1.86).

Search space (evidence: runs/mk2_mi_kgrid_comparison_fixed.json K x MI grid,
runs/aa_dialin/* dial-in, vault/insights/mk2-converter-ab.md):
  - num_embeddings {10,20,30,40,50}: TCS favored small K with MI (K10/miw
    0.25 best cell -0.28 vs AA; K20 -1.52; K40 -1.72) while AA accuracy
    favored K40 (83.8%) — near-orthogonal objectives; the 480-fam eval
    adjudicates the user hypothesis "smaller alphabet + higher AA-MI wins
    on TCS as long as structural information is retained".
  - token_aa_miweight [0.1, 0.4]: inverted-U peak ~0.25 at every K; 0.5
    collapses AA (46.4%); small-K x high-MI is the unexplored frontier.
  - lr / commitment / vqweight / edge,logit,x weights / dropouts: ranges
    carried over from the alphabet-screen study; the proven recipe values
    are exactly the seed points (see starting_points.json).
  - submat: fident_thresh [0.20, 0.45] + weight_mode {none, henikoff} (the
    two OAT-kept dims); tau 0.6 and pair_row/bg_mode/scaling pinned inert.
  - Architecture PINNED hybrid (transformer backbone + CNN AA head + XSA,
    inherited from the base recipe yaml): pure-CNN lost ~19 pp at full
    budget (63.86% vs 83.22% val AA, runs/aa_dialin/pure_cnn_mi025_40ep).
  - Eval knobs pinned m100/+I (B4); epochs 40 / seed 0 / val_seed 7 fixed
    so trials stay comparable.

Base recipe: runs/aa_recovery_mi025_40ep/training.yaml — the exact yaml the
mk2 one-shot arms were sed-derived from (diff-verified: only num_embeddings
+ namespace keys differ between arms), so seeded trials reproduce the
measured cells bit-for-bit in config space.

Starting points: <root>/starting_points.json — 4 proven cells enqueued as
fixed trials when the study is empty (all 12 suggest dims pinned per seed;
remaining knobs are sampled by TPE around them).

Ops: per-trial GPU-1 memory gate (>= 14 GiB free, 180 s polls, 24 h
deadline) with startup-OOM retry (pipeline fails < 20 min in -> re-gate,
<= 3 attempts). GPU 0 is off-limits (co-tenant); never kill co-tenant
processes. Per-trial structural-fidelity attrs (val_edge_loss,
val_logit_loss, val_vq_loss, val_ss_loss, val_angles_loss, val_aa_loss,
best_val_loss, val_aa_accuracy) are recorded so TCS wins can be audited
for structural retention.

Usage:
  python scripts/optuna_alphabet/tcs_dialin_controller.py --dry-run --n-samples 3
  python scripts/optuna_alphabet/tcs_dialin_controller.py --n-trials 16 --gpu 1
  python scripts/optuna_alphabet/tcs_dialin_controller.py --report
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
DEFAULT_ROOT = ROOT / 'runs' / 'optuna_tcs_dialin'
PIPELINE = ROOT / 'scripts' / 'optuna_alphabet' / 'trial_pipeline.py'

STUDY = 'ft2-tcs-dialin'
# Proven mk2 recipe (the yaml every one-shot arm was derived from).
BASE_CONFIG = 'runs/aa_recovery_mi025_40ep/training.yaml'
DATASET = str(ROOT / 'runs' / 'mk2_ab' / 'ft2_train_half_mk2.h5')
PLAN_REL = Path('oma_cohort') / 'plan.json'
SEEDS_REL = 'starting_points.json'

SCREENING_EPOCHS = 40
SCREENING_SEED = 0
ALPHABET_SIZES = [10, 20, 30, 40, 50]

# Eval sharding (32-core box): 8 shards x 2 threads by default.
EVAL_SHARDS = int(os.environ.get('FT2_EVAL_SHARDS', '8'))
EVAL_THREADS = int(os.environ.get('FT2_EVAL_THREADS', '2'))

# GPU gate defaults (shared-GPU-1 co-tenant pattern from runs/aa_dialin).
GATE_MIN_FREE_MB = 14000
GATE_POLL_S = 180
GATE_MAX_WAIT_HOURS = 24.0
STARTUP_FAIL_WINDOW_S = 1200
MAX_STARTUP_ATTEMPTS = 3


def _log(log_path, msg):
    with open(log_path, 'a') as fh:
        fh.write(f'[{time.strftime("%Y-%m-%dT%H:%M:%S%z")}] {msg}\n')


def define_search_space(trial):
    """Sample one trial's knobs. Training knobs flow into the recipe yaml via
    spec['training'] (cfg.update); submat/eval knobs go to the pipeline/runner.
    """
    spec_training = {
        'epochs': SCREENING_EPOCHS,
        'seed': SCREENING_SEED,
        'val_seed': 7,
        # Alphabet size: categorical over the v11 anchors + the small-K
        # frontier favored by the TCS grid (K10/K20 x MI 0.25).
        'num_embeddings': trial.suggest_categorical('num_embeddings', ALPHABET_SIZES),
        # Token-AA MI weight: the lever that improved BOTH AA and TCS at every
        # K (inverted U, peak ~0.25; 0.5 collapses). Range stops below the
        # known-collapse region.
        'token_aa_miweight': trial.suggest_float('token_aa_miweight', 0.1, 0.4),
        # Hybrid architecture PINNED (base yaml): transformer backbone +
        # sequence_use_cnn_decoder + sequence_use_xsatransformer. No aa_task
        # dimension (pure CNN lost ~19 pp at full budget).
        'sequence_use_xsatransformer': True,
        'sequence_use_cnn_decoder': True,
        'learning_rate': trial.suggest_float('learning_rate', 3e-5, 3e-4, log=True),
        'commitment_cost': trial.suggest_float('commitment_cost', 0.3, 1.5),
        'vqweight': trial.suggest_float('vqweight', 0.05, 0.30),
        'edgeweight': trial.suggest_float('edgeweight', 0.02, 0.20),
        'logitweight': trial.suggest_float('logitweight', 0.02, 0.20),
        'xweight': trial.suggest_float('xweight', 0.02, 0.20),
        # Geometry heads stay structurally zero (inherited from the base
        # recipe: fft2/angles/ss/quat/fape/lddt/delta weights 0.0). Pinned
        # here for explicitness; never suggested by TPE.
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
        # OAT-kept dims (submat screen 2026-12-17): fident_thresh directional
        # (0.20 -> +0.20 dTCS, 0.45 -> -0.72 at n=25); henikoff +0.36..+0.64.
        'fident_thresh': trial.suggest_float('fident_thresh', 0.20, 0.45),
        'weight_mode': weight_mode,
        # tau pinned 0.6 (B5a: 0.3/0.4/0.6 within noise); pair_row/bg_mode/
        # scaling pinned inert (B5b OAT verdicts).
        'henikoff_tau': 0.6,
        'pair_row': 'first',
        'bg_mode': 'accession',
        'scaling_factor': 1.0,
    }
    spec_eval = {
        # Eval protocol pinned (B4): m100/+I, starts 10, seed 42 (runner).
        'raxml_rate_het': '+I',
        'mafft_maxiterate': 100,
    }
    return spec_training, spec_submat, spec_eval


def build_spec(trial_id, spec_training, spec_submat, spec_eval):
    if int(spec_training['num_embeddings']) not in ALPHABET_SIZES:
        raise ValueError(f'num_embeddings must be one of {ALPHABET_SIZES}')
    return {
        'trial_id': trial_id,
        'base_config': BASE_CONFIG,
        'dataset': DATASET,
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
        rc = subprocess.run(cmd, cwd=ROOT, stdout=fh,
                            stderr=subprocess.STDOUT).returncode
    return rc


def wait_for_gpu(gpu, min_free_mb, log_path, max_wait_hours=GATE_MAX_WAIT_HOURS):
    """Poll nvidia-smi free memory on the target GPU until >= min_free_mb."""
    deadline = time.time() + max_wait_hours * 3600
    last = None
    while time.time() < deadline:
        free_mb = -1
        try:
            out = subprocess.run(
                ['nvidia-smi', '--query-gpu=memory.free',
                 '--format=csv,noheader,nounits', '-i', str(gpu)],
                capture_output=True, text=True, timeout=60).stdout.strip()
            free_mb = int(out.splitlines()[0])
        except (subprocess.SubprocessError, OSError, ValueError, IndexError):
            free_mb = -1
        if free_mb >= min_free_mb:
            _log(log_path, f'[gate] GPU{gpu} free={free_mb}MiB >= {min_free_mb}MiB')
            return
        if free_mb != last:
            _log(log_path, f'[gate] GPU{gpu} free={free_mb}MiB (need {min_free_mb}MiB); waiting')
            last = free_mb
        time.sleep(GATE_POLL_S)
    raise RuntimeError(f'GPU gate timeout on GPU{gpu} after {max_wait_hours}h')


def load_seeds(seeds_path):
    seeds_path = Path(seeds_path)
    if not seeds_path.is_file():
        return []
    data = json.loads(seeds_path.read_text())
    return data.get('seeds', [])


def enqueue_seeds(study, seeds, log_path):
    """Enqueue proven starting points, only into an empty study."""
    if not seeds:
        _log(log_path, '[seeds] no starting points found; TPE cold-starts')
        return 0
    existing = study.get_trials(deepcopy=False)
    if existing:
        _log(log_path, f'[seeds] study already has {len(existing)} trials; '
                       'not enqueueing (no duplicates)')
        return 0
    for s in seeds:
        study.enqueue_trial(s['params'])
        _log(log_path, f"[seeds] enqueued {s.get('id', '?')}: "
                       f"K={s['params'].get('num_embeddings')} "
                       f"miw={s['params'].get('token_aa_miweight')} — "
                       f"{s.get('evidence', '')}")
    return len(seeds)


def seed_id_for(params, seeds):
    for s in seeds:
        p = s.get('params', {})
        if p.get('num_embeddings') == params.get('num_embeddings') \
                and abs(float(p.get('token_aa_miweight', -1.0))
                        - float(params.get('token_aa_miweight', -2.0))) < 1e-9:
            return s.get('id')
    return None


def record_structural_attrs(trial, result):
    """Audit trail for the 'stores a decent amount of structural information'
    caveat: per-trial val loss components + best-val-loss as user attrs."""
    tm = (result or {}).get('training_metrics') or {}
    val = tm.get('validation') or {}
    pairs = (
        ('aa_accuracy', 'val_aa_accuracy'),
        ('edge_loss', 'val_edge_loss'),
        ('logit_loss', 'val_logit_loss'),
        ('vq_loss', 'val_vq_loss'),
        ('aa_loss', 'val_aa_loss'),
        ('ss_loss', 'val_ss_loss'),
        ('angles_loss', 'val_angles_loss'),
    )
    for key, attr in pairs:
        v = val.get(key)
        if v is not None:
            trial.set_user_attr(attr, float(v))
    if tm.get('best_val_loss') is not None:
        trial.set_user_attr('best_val_loss', float(tm['best_val_loss']))
    if val.get('aa_accuracy') is not None:
        # compatibility alias with the alphabet-screen study
        trial.set_user_attr('val_aa_recovery', float(val['aa_accuracy']))


def objective_local(trial, spec, root, gpu, controller_log, args, seeds):
    """Full local objective: GPU-gated train+encode+compile, then paired
    delta TCS vs AA on the 480-family OMA cohort."""
    trial_dir = root / spec['trial_id']
    attempts = 0
    while True:
        attempts += 1
        if not args.no_gate:
            wait_for_gpu(gpu, args.gate_min_free, controller_log)
        t0 = time.time()
        rc = run_pipeline(root / 'specs' / f'{spec["trial_id"]}.json', gpu,
                          controller_log)
        elapsed = time.time() - t0
        if rc == 0:
            break
        if elapsed < STARTUP_FAIL_WINDOW_S and attempts <= MAX_STARTUP_ATTEMPTS:
            _log(controller_log,
                 f'[controller] pipeline failed rc={rc} after {elapsed:.0f}s '
                 f'(attempt {attempts}/{MAX_STARTUP_ATTEMPTS}) — startup-OOM '
                 'suspect; re-gating and retrying')
            continue
        raise RuntimeError(f'pipeline failed rc={rc} after {elapsed:.0f}s '
                           f'(see {controller_log})')
    result_path = trial_dir / 'result.json'
    result = json.loads(result_path.read_text()) if result_path.exists() else {}
    if not result:
        raise RuntimeError(f'pipeline rc=0 but {result_path} missing')
    trial.set_user_attr('status', result.get('status'))
    record_structural_attrs(trial, result)
    return evaluate_local(trial, spec, root, gpu, controller_log)


def objective_local_proxy(trial, spec, root, gpu, controller_log, args):
    """Screening proxy: validation AA recovery. NOT a science objective."""
    if not args.no_gate:
        wait_for_gpu(gpu, args.gate_min_free, controller_log)
    rc = run_pipeline(root / 'specs' / f'{spec["trial_id"]}.json', gpu,
                      controller_log)
    if rc != 0:
        raise RuntimeError(f'pipeline failed rc={rc} (see {controller_log})')
    result_path = root / spec['trial_id'] / 'result.json'
    result = json.loads(result_path.read_text()) if result_path.exists() else {}
    record_structural_attrs(trial, result)
    tm = result.get('training_metrics') or {}
    val_aa = (tm.get('validation') or {}).get('aa_accuracy')
    if val_aa is None:
        raise RuntimeError('no val aa_accuracy in result.json')
    return float(val_aa)


def evaluate_local(trial, spec, root, gpu, controller_log):
    """Mean paired delta TCS on the 480-family OMA cohort, family-sharded.

    Same machinery as the alphabet-screen study: EVAL_SHARDS concurrent
    runner processes into one shared output dir (disjoint family sets -> no
    write races; AA rows are provenance-gated per family, so the baseline is
    computed once per cohort and reused by later trials). Failed shards retry
    once. Deltas computed from raw score rows (avoids --aggregate races).
    """
    trial_id = spec['trial_id']
    plan = root / PLAN_REL
    if not plan.is_file():
        raise FileNotFoundError(
            f'OMA cohort plan missing: {plan}; build it with '
            'scripts/optuna_alphabet/build_local_cohort.py --stage plan '
            f'--out {root / PLAN_REL.parent} --n-requested 500')
    cohort = json.loads(plan.read_text())
    family_ids = sorted(cohort['families'])
    if not family_ids:
        raise ValueError('OMA cohort plan contains no families')
    trial_dir = root / trial_id
    out_dir = trial_dir / 'tcs'
    shard_dir = trial_dir / 'shards'
    shard_dir.mkdir(parents=True, exist_ok=True)
    trial_dir.mkdir(parents=True, exist_ok=True)
    (trial_dir / 'families.txt').write_text('\n'.join(family_ids) + '\n')
    env = dict(os.environ)
    env['CUDA_VISIBLE_DEVICES'] = str(gpu)
    n_shards = max(1, min(EVAL_SHARDS, len(family_ids)))
    # Round-robin so shard load stays balanced across the family list.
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
            fh = open(shard_log, 'a')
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
                _log(controller_log, f'[controller] shard {idx} rc={rc}; retrying once')
                still_pending.append(idx)
        pending = still_pending
    if str(ROOT / 'scripts' / 'optuna_alphabet') not in sys.path:
        sys.path.insert(0, str(ROOT / 'scripts' / 'optuna_alphabet'))
    from grid_starting_points import per_family_deltas, score_rows
    rows = score_rows(out_dir)
    pf = per_family_deltas(rows, rows, trial_id)
    paired = [r for r in pf if r.get('paired')]
    if not paired:
        raise RuntimeError('OMA eval produced no paired TCS families')
    deltas = {r['family']: r['delta_score'] for r in paired}
    mean_delta = sum(deltas.values()) / len(deltas)
    root_deltas = [r['delta_root_score'] for r in paired
                   if r.get('delta_root_score') is not None]
    trial.set_user_attr('paired_families', len(paired))
    trial.set_user_attr('undefined_families', len(pf) - len(paired))
    trial.set_user_attr('mean_delta_root_score',
                        sum(root_deltas) / len(root_deltas) if root_deltas else None)
    trial.set_user_attr('n_families_evaluated', len(deltas))
    _log(controller_log, f'[controller] {trial_id}: mean_delta={mean_delta:.4f} '
                         f'n={len(deltas)}')
    return mean_delta


def report(study, root):
    print(f'study: {study.study_name}  trials: {study.get_trials()}')
    completed = [t for t in study.get_trials() if t.state.name == 'COMPLETE']
    if completed:
        best = max(completed, key=lambda t: (t.value is not None, t.value))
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
    ap.add_argument('--storage', default=None,
                    help='optuna storage url (default sqlite under --root)')
    ap.add_argument('--study', default=STUDY)
    ap.add_argument('--n-trials', type=int, default=16,
                    help='trials to run in this invocation (enqueued seeds '
                         'count toward it)')
    ap.add_argument('--gpu', type=int, default=1)
    ap.add_argument('--objective', choices=['local', 'local-proxy'],
                    default='local',
                    help='local: full 480-fam TCS objective (default); '
                         'local-proxy: val AA recovery only (pipeline tests)')
    ap.add_argument('--seeds-file', default=None,
                    help=f'default <root>/{SEEDS_REL}')
    ap.add_argument('--no-seed', action='store_true',
                    help='skip enqueuing starting points')
    ap.add_argument('--gate-min-free', type=int, default=GATE_MIN_FREE_MB,
                    help='GPU free-memory gate in MiB before each trial')
    ap.add_argument('--no-gate', action='store_true',
                    help='disable the GPU memory gate (NOT recommended: '
                         'shared GPU 1)')
    ap.add_argument('--dry-run', action='store_true')
    ap.add_argument('--n-samples', type=int, default=3,
                    help='dry-run sample count')
    ap.add_argument('--report', action='store_true')
    args = ap.parse_args()
    os.chdir(ROOT)

    import optuna as _optuna
    _optuna.logging.set_verbosity(_optuna.logging.WARNING)
    root = Path(args.root)
    (root / 'specs').mkdir(parents=True, exist_ok=True)
    storage = args.storage or f'sqlite:///{root / "optuna.db"}'
    controller_log = root / 'controller.log'
    seeds = load_seeds(Path(args.seeds_file) if args.seeds_file else root / SEEDS_REL)

    if args.report:
        study = _optuna.load_study(study_name=args.study, storage=storage)
        report(study, root)
        return

    if args.dry_run:
        for i in range(args.n_samples):
            sampler = _optuna.samplers.TPESampler(seed=1234 + i)
            study_tmp = _optuna.create_study(
                study_name=f'dryrun-{i}', storage='sqlite:///:memory:',
                sampler=sampler, direction='maximize')
            t = study_tmp.ask()
            tr, sm, ev = define_search_space(t)
            study_tmp.tell(t, 0.0)
            spec = build_spec(f'dryrun{i}', tr, sm, ev)
            print(json.dumps(spec, indent=1))
        if seeds:
            print(f'\nseeds file: {len(seeds)} starting points — '
                  + ', '.join(s.get('id', '?') for s in seeds))
        return

    study = _optuna.create_study(study_name=args.study, storage=storage,
                                 sampler=_optuna.samplers.TPESampler(seed=1234),
                                 direction='maximize')
    if not args.no_seed:
        enqueue_seeds(study, seeds, controller_log)
    study.optimize(lambda t: _objective_wrapper(t, root, args, seeds),
                   n_trials=args.n_trials, gc_after_trial=True)
    report(study, root)


def _objective_wrapper(trial, root, args, seeds):
    tr, sm, ev = define_search_space(trial)
    trial_id = f't{trial.number:04d}'
    spec = build_spec(trial_id, tr, sm, ev)
    spec_path = root / 'specs' / f'{trial_id}.json'
    spec_path.write_text(json.dumps(spec, indent=2) + '\n')
    seed_id = seed_id_for(tr, seeds)
    if seed_id:
        trial.set_user_attr('seed_id', seed_id)
    t0 = time.time()
    try:
        if args.objective == 'local-proxy':
            value = objective_local_proxy(trial, spec, root, args.gpu,
                                          root / 'controller.log', args)
        else:
            value = objective_local(trial, spec, root, args.gpu,
                                    root / 'controller.log', args, seeds)
    except Exception as exc:  # noqa: BLE001 - record and let Optuna continue
        _log(root / 'controller.log', f'[controller] trial {trial_id} FAILED: {exc}')
        raise optuna.TrialPruned(str(exc))
    trial.set_user_attr('wall_seconds', round(time.time() - t0, 1))
    return value


if __name__ == '__main__':
    main()