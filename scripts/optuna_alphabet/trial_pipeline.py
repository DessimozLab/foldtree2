#!/usr/bin/env python3
"""One-trial local pipeline for the Optuna alphabet search.

Stages (in order, each idempotent; --force redoes a stage):
  train    learn_monodecoder --config <trial>/training.yaml on the half set
  encode   ensure the reference-pool encoding exists (cached across trials
           whose rendered training config hashes equal; miss => makesubmat
           --encode_alns over foldtree2/structalnfinal.h5, which also compiles
           the matrices in the same call with the trial's submat params)
  compile  makesubmat without --encode_alns (only when encode was a cache hit)
  bundle   validate artifacts (shapes/finiteness/symbol coverage, adapted from
           prepare_production_alphabets.validate_bundle) + write bundle.json

Slimmer than scripts/alphabets/prepare_production_alphabets.py on purpose:
screening trials skip convergence gating, plots and promotion. Winning configs
get the full production treatment (100 epochs, full set, convergence monitor)
before anything is deployed.

Layout (under --root, default runs/optuna_alphabet):
  <trial_id>/training.yaml, train.log, checkpoints/, bundle/, result.json
  _encode_cache/<sha256(training.yaml)>/pool.fasta

Usage:
  python scripts/optuna_alphabet/trial_pipeline.py --spec spec.json \
      [--stages train encode compile bundle] [--gpu 1] [--force] [--dry-run]
  python scripts/optuna_alphabet/trial_pipeline.py --spec spec.json --encoder-pt /path/best_encoder.pt ...

Spec JSON keys:
  trial_id        required, [A-Za-z0-9_-]+
  base_config     default configs/production_alphabet.yaml
  dataset         default /mnt/data2/datasets/ft2_train_half.h5
  num_embeddings  default 10
  training        {argparse dest: value} overrides applied on the base config
  submat          {makesubmat param: value}; defaults below
  encoder_pt      optional: skip train, copy this checkpoint into the bundle
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path


def _raise_nofile_limit():
    """systemd user units default to a 1024 soft RLIMIT_NOFILE; 8+ DataLoader
    workers + CUDA + h5 handles blow past it and workers die mid-transfer
    ('received 0 items of ancdata'). Raise the soft limit to the hard one."""
    try:
        import resource
        soft, hard = resource.getrlimit(resource.RLIMIT_NOFILE)
        target = min(max(int(soft), 65536), int(hard))
        if target > soft:
            resource.setrlimit(resource.RLIMIT_NOFILE, (target, hard))
    except (ValueError, OSError, ImportError):
        pass


_raise_nofile_limit()

ROOT = Path(__file__).resolve().parents[2]

DEFAULT_SUBMAT = {
    'fident_thresh': 0.3,
    'fident_min': None,
    'pair_row': 'first',
    'weight_mode': 'none',
    'henikoff_tau': 0.6,
    'bg_mode': 'accession',
    'pseudocount': 1e-20,
    'scaling_factor': 1.0,
    'alignment_seed': 42,
    'rawcounts': False,
    'allow_partial_alphabet': False,
}
SUBMAT_FLAG = {
    'fident_thresh': '--fident_thresh', 'fident_min': '--fident_min',
    'pair_row': '--pair_row', 'weight_mode': '--weight_mode',
    'henikoff_tau': '--henikoff_tau', 'bg_mode': '--bg_mode',
    'pseudocount': '--pseudocount', 'scaling_factor': '--scaling_factor',
    'alignment_seed': '--alignment-seed', 'rawcounts': '--rawcounts',
    'allow_partial_alphabet': '--allow-partial-alphabet',
}
POOL_DATASET = 'foldtree2/structalnfinal.h5'
POOL_DATADIR = '/mnt/data2/datasets'


def log(msg):
    print(f'[trial_pipeline] {msg}', flush=True)


def run_cmd(cmd, logfile, env=None):
    log('RUN ' + ' '.join(map(str, cmd)))
    t0 = time.time()
    with open(logfile, 'a') as fh:
        fh.write(f'\n===== {" ".join(map(str, cmd))} @ {time.strftime("%F %T")} =====\n')
        fh.flush()
        rc = subprocess.run(list(map(str, cmd)), cwd=ROOT, stdout=fh,
                            stderr=subprocess.STDOUT, env=env).returncode
    dt = time.time() - t0
    if rc != 0:
        raise RuntimeError(f'command failed rc={rc} (see {logfile}); {dt:.0f}s')
    return dt


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, 'rb') as fh:
        for block in iter(lambda: fh.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def render_training_config(spec, trial_dir):
    import yaml
    base = yaml.safe_load((ROOT / spec.get('base_config', 'configs/production_alphabet.yaml')).read_text())
    cfg = dict(base)
    cfg.update(spec.get('training', {}))
    model_name = f'trial_{spec["trial_id"]}'
    cfg.update(
        dataset=spec.get('dataset', '/mnt/data2/datasets/ft2_train_half.h5'),
        num_embeddings=int(spec.get('num_embeddings', 10)),
        model_name=model_name,
        output_dir=str(trial_dir / 'checkpoints'),
        device='cuda:0',  # launcher pins the physical GPU via CUDA_VISIBLE_DEVICES
        metrics_output=str(trial_dir / 'training_metrics.json'),
    )
    path = trial_dir / 'training.yaml'
    path.write_text(yaml.safe_dump(cfg, sort_keys=False))
    return cfg, path, model_name


def parse_training_throughput(train_log, epochs, iters_per_epoch):
    """Mean it/s over the run plus the last epoch reached, from the tqdm log."""
    text = Path(train_log).read_text(errors='replace')
    epoch_hits = re.findall(r'Epoch (\d+)/\d+', text)
    last_epoch = int(epoch_hits[-1]) if epoch_hits else 0
    total_iters = last_epoch * iters_per_epoch if iters_per_epoch else 0
    return {'last_epoch': last_epoch, 'epochs_requested': epochs,
            'iters_per_epoch': iters_per_epoch, 'total_iters': total_iters}


def stage_train(spec, trial_dir, cfg_path, model_name, env, timings, force):
    best_enc = trial_dir / 'checkpoints' / f'{model_name}_best_encoder.pt'
    best_dec = trial_dir / 'checkpoints' / f'{model_name}_best_decoder.pt'
    if best_enc.exists() and best_dec.exists() and not force:
        log(f'train: best checkpoints already present ({best_enc.name}); skipping')
        timings['train'] = 'skipped_existing'
        return
    cfg = __import__('yaml').safe_load(cfg_path.read_text())
    epochs = int(cfg.get('epochs', 100))
    dt = run_cmd([sys.executable, '-u', '-m', 'foldtree2.learn_monodecoder',
                  '--config', str(cfg_path)], trial_dir / 'train.log', env=env)
    if not (best_enc.exists() and best_dec.exists()):
        raise RuntimeError(f'training finished but best checkpoints missing in {trial_dir / "checkpoints"}')
    timings['train_seconds'] = round(dt, 1)
    # iters/epoch from the log header (e.g. "Epoch 6/100: ... | 12/2261")
    text = (trial_dir / 'train.log').read_text(errors='replace')
    m = re.findall(r'\|\s*\d+/(\d+)\s*\[', text)
    iters = int(m[-1]) if m else None
    info = parse_training_throughput(trial_dir / 'train.log', epochs, iters)
    info['mean_it_per_s'] = round(iters * info['last_epoch'] / dt, 3) if iters and dt > 0 else None
    timings['training'] = info
    log(f'train done in {dt / 3600:.2f} h; {info}')


def stage_encode(spec, trial_dir, bundle, model_name, env, timings, force):
    fasta = bundle / f'{model_name}_aln_encoded.fasta'
    cache_key = sha256_file(trial_dir / 'training.yaml')
    cached = trial_dir.parent / '_encode_cache' / cache_key / 'pool.fasta'
    if fasta.exists() and not force:
        log(f'encode: {fasta.name} already present; skipping')
        timings['encode'] = 'skipped_existing'
        return 'compile_needed'
    if cached.exists() and not force:
        shutil.copy2(cached, fasta)
        log(f'encode: cache hit {cached} -> {fasta}')
        timings['encode'] = 'cache_hit'
        return 'compile_needed'
    # Miss: encode via makesubmat --encode_alns (compiles matrices in the same
    # call with the trial's submat params; the compile stage then no-ops).
    timings['encode_start'] = time.time()
    dt = run_cmd(makesubmat_cmd(bundle, model_name, spec, encode=True),
                 trial_dir / 'matrix.log', env=env)
    (trial_dir / 'matrix.log').write_text((trial_dir / 'matrix.log').read_text(errors='replace'))
    cached.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(fasta, cached)
    timings['encode_and_compile_seconds'] = round(dt, 1)
    n_structs = sum(1 for line in open(fasta) if line.startswith('>'))
    timings['encode_structs_per_s'] = round(n_structs / dt, 2) if dt > 0 else None
    timings['encoded_structures'] = n_structs
    log(f'encode+compile done in {dt / 3600:.2f} h; {n_structs} structures, '
        f'{timings["encode_structs_per_s"]} structs/s')
    return 'compile_done'


def makesubmat_cmd(bundle, model_name, spec, encode):
    sub = {**DEFAULT_SUBMAT, **spec.get('submat', {})}
    cmd = [sys.executable, '-u', '-m', 'foldtree2.makesubmat',
           '--modelname', model_name, '--modeldir', str(bundle),
           '--datadir', POOL_DATADIR, '--dataset', POOL_DATASET,
           '--device', 'cuda:0',
           '--metrics-json', str(bundle / f'{model_name}_metrics.json')]
    for key, flag in SUBMAT_FLAG.items():
        val = sub[key]
        if val is None:
            continue
        if val is True:
            cmd.append(flag)
        elif val is False:
            continue
        else:
            cmd.extend([flag, str(val)])
    if encode:
        cmd.append('--encode_alns')
    return cmd


def stage_compile(spec, trial_dir, bundle, model_name, env, timings, force, encode_state):
    if encode_state == 'compile_done' and not force:
        log('compile: matrices already compiled during the encode call; skipping')
        timings['compile'] = 'skipped_with_encode'
        return
    dt = run_cmd(makesubmat_cmd(bundle, model_name, spec, encode=False),
                 trial_dir / 'matrix.log', env=env)
    timings['compile_seconds'] = round(dt, 1)
    log(f'compile done in {dt / 60:.1f} min')


def stage_bundle(spec, trial_dir, bundle, model_name, timings):
    import numpy as np
    size = int(spec.get('num_embeddings', 10))
    enc_path = bundle / f'{model_name}.pt'
    raxml_path = bundle / f'{model_name}_submat.txt'
    mafft_path = bundle / f'{model_name}_mafftmat.mtx'
    for p in (enc_path, raxml_path, mafft_path):
        if not p.is_file():
            raise FileNotFoundError(p)
    import torch
    encoder = torch.load(enc_path, map_location='cpu', weights_only=False)
    if encoder.num_embeddings != size:
        raise ValueError(f'encoder has {encoder.num_embeddings} states, spec wants {size}')
    if not all(torch.isfinite(v).all() for v in encoder.state_dict().values()):
        raise ValueError('nonfinite encoder weights')
    values = np.fromstring(raxml_path.read_text(), sep=' ')
    if len(values) != size * (size - 1) // 2 + size or not np.isfinite(values).all():
        raise ValueError(f'invalid RAxML matrix for {size} states')
    if (values < 0).any() or (values[-size:] <= 0).any() or not np.isclose(values[-size:].sum(), 1, atol=1e-5):
        raise ValueError('invalid RAxML rates/background frequencies')
    rows = [line.split() for line in mafft_path.read_text().splitlines() if line.strip()]
    if len(rows) != size * (size + 1) // 2 or not all(len(row) == 3 and np.isfinite(float(row[2])) for row in rows):
        raise ValueError(f'invalid MAFFT matrix for {size} states')
    replacements = {'"': chr(248), '#': chr(247), '>': chr(249), '=': chr(250), '<': chr(251),
                    '-': chr(252), ' ': chr(253), '\r': chr(254), '\n': chr(255)}
    alphabet = {ord(replacements.get(chr(i + 1), chr(i + 1))) for i in range(size)}
    observed = {int(row[j], 16) for row in rows for j in (0, 1)}
    if observed != alphabet:
        raise ValueError(f'MAFFT symbols do not cover the full {size}-state codebook')
    metrics_path = bundle / f'{model_name}_metrics.json'
    matrix_metrics = json.loads(metrics_path.read_text()) if metrics_path.exists() else None
    train_metrics = None
    tm_path = trial_dir / 'training_metrics.json'
    if tm_path.exists():
        try:
            train_metrics = json.loads(tm_path.read_text())
        except Exception:
            train_metrics = {'parse_error': True}
    payload = {
        'trial_id': spec['trial_id'],
        'status': 'artifacts_validated',
        'num_embeddings': size,
        'spec': spec,
        'training_config_sha256': sha256_file(trial_dir / 'training.yaml'),
        'sha256': {p.name: sha256_file(p) for p in
                   (enc_path, raxml_path, mafft_path, metrics_path) if p.exists()},
        'timings': timings,
        'training_metrics': train_metrics,
        'matrix_metrics': {k: matrix_metrics.get(k) for k in
                           ('total_pair_counts', 'nonzero_pairs', 'sparsity',
                            'log_odds_min', 'log_odds_max', 'compilation_params',
                            'counting_method')} if matrix_metrics else None,
    }
    (bundle / 'bundle.json').write_text(json.dumps(payload, indent=2) + '\n')
    (trial_dir / 'result.json').write_text(json.dumps(payload, indent=2) + '\n')
    log(f'bundle validated: {bundle}')
    return payload


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--spec', type=Path, required=True)
    ap.add_argument('--stages', nargs='+',
                    choices=['train', 'encode', 'compile', 'bundle'],
                    default=['train', 'encode', 'compile', 'bundle'])
    ap.add_argument('--root', default='runs/optuna_alphabet')
    ap.add_argument('--gpu', type=int, default=None,
                    help='pin CUDA_VISIBLE_DEVICES (device stays cuda:0 inside)')
    ap.add_argument('--encoder-pt', default=None,
                    help='use an existing encoder checkpoint; skip the train stage')
    ap.add_argument('--force', action='store_true')
    ap.add_argument('--dry-run', action='store_true')
    args = ap.parse_args()
    os.chdir(ROOT)

    spec = json.loads(args.spec.read_text())
    trial_id = spec['trial_id']
    if not re.fullmatch(r'[A-Za-z0-9_-]+', trial_id):
        raise ValueError(f'bad trial_id {trial_id!r}')
    trial_dir = Path(args.root) / trial_id
    bundle = trial_dir / 'bundle'
    trial_dir.mkdir(parents=True, exist_ok=True)
    bundle.mkdir(parents=True, exist_ok=True)

    cfg, cfg_path, model_name = render_training_config(spec, trial_dir)
    log(f'trial {trial_id}: config -> {cfg_path}, model_name={model_name}')
    if args.dry_run:
        print(cfg_path.read_text())
        print('encode/compile command:', ' '.join(makesubmat_cmd(bundle, model_name, spec, encode=True)))
        return

    env = dict(os.environ)
    if args.gpu is not None:
        env['CUDA_VISIBLE_DEVICES'] = str(args.gpu)
    timings = {}

    if args.encoder_pt:
        src = Path(args.encoder_pt)
        if not src.is_file():
            raise FileNotFoundError(src)
        shutil.copy2(src, bundle / f'{model_name}.pt')
        dec_src = src.with_name(src.name.replace('_encoder', '_decoder').replace('best_encoder', 'best_decoder'))
        if dec_src.is_file():
            shutil.copy2(dec_src, bundle / f'{model_name}_best_decoder.pt')
        log(f'train skipped: using {src} -> {bundle / (model_name + ".pt")}')
        timings['train'] = 'encoder_pt'

    if 'train' in args.stages:
        if args.encoder_pt:
            pass  # encoder already copied above
        else:
            stage_train(spec, trial_dir, cfg_path, model_name, env, timings, args.force)
            shutil.copy2(trial_dir / 'checkpoints' / f'{model_name}_best_encoder.pt',
                         bundle / f'{model_name}.pt')
            shutil.copy2(trial_dir / 'checkpoints' / f'{model_name}_best_decoder.pt',
                         bundle / f'{model_name}_best_decoder.pt')

    encode_state = 'compile_needed'
    if 'encode' in args.stages or 'compile' in args.stages:
        if not (bundle / f'{model_name}.pt').exists():
            raise RuntimeError(f'no encoder at {bundle / (model_name + ".pt")}; run train first '
                               'or pass --encoder-pt')
        if 'encode' in args.stages:
            encode_state = stage_encode(spec, trial_dir, bundle, model_name, env, timings, args.force)
    if 'compile' in args.stages:
        stage_compile(spec, trial_dir, bundle, model_name, env, timings, args.force, encode_state)
    if 'bundle' in args.stages:
        payload = stage_bundle(spec, trial_dir, bundle, model_name, timings)
        print(json.dumps({'trial_id': trial_id, 'status': payload['status'],
                          'timings': {k: v for k, v in timings.items() if k != 'encode_start'},
                          'bundle': str(bundle)}, indent=2))


if __name__ == '__main__':
    main()