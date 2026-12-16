#!/usr/bin/env python3
"""Seed the Optuna study with top knob combos from the MAFFT/RAxML grid.

Reads runs/optuna_alphabet/grid/grid_seeding.json (written by
grid_starting_points.py) and enqueues the top-k eval-knob combos into the
controller's study. Enqueued trials pin raxml_rate_het / mafft_maxiterate to
the grid winner; all training/submat knobs are still sampled by TPE, which is
the point of seeding: the Bayesian loop starts from proven eval-knob territory
instead of cold-starting it.

Usage:
  python scripts/optuna_alphabet/seed_optuna.py --top-k 3
  python scripts/optuna_alphabet/seed_optuna.py --dry-run   # show, don't enqueue
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_GRID = ROOT / 'runs' / 'optuna_alphabet' / 'grid' / 'grid_seeding.json'
STUDY = 'ft2-alphabet-screen'


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--seeding', default=str(DEFAULT_GRID))
    ap.add_argument('--root', default=str(ROOT / 'runs' / 'optuna_alphabet'))
    ap.add_argument('--storage', default=None)
    ap.add_argument('--study', default=STUDY)
    ap.add_argument('--top-k', type=int, default=3)
    ap.add_argument('--dry-run', action='store_true')
    args = ap.parse_args()
    os.chdir(ROOT)

    seeding_path = Path(args.seeding)
    if not seeding_path.is_file():
        raise SystemExit(f'no grid seeding file at {seeding_path}; '
                         'run grid_starting_points.py first')
    seeding = json.loads(seeding_path.read_text())
    top = seeding['top'][:args.top_k]
    if not top:
        raise SystemExit('grid_seeding.json has no ranked combos')

    params_list = []
    for row in top:
        params = {'raxml_rate_het': row['knobs']['raxml_rate_het'],
                  'mafft_maxiterate': row['knobs']['mafft_maxiterate']}
        params_list.append((row['id'], row.get('mean_delta_score'), params))
        print(f"{row['id']:>14}  delta_score={row.get('mean_delta_score')}  "
              f"params={params}")

    if args.dry_run:
        print('\ndry run: nothing enqueued')
        return 0

    import optuna
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    root = Path(args.root)
    root.mkdir(parents=True, exist_ok=True)  # sqlite cannot create its parent dir
    storage = args.storage or f'sqlite:///{root / "optuna.db"}'
    study = optuna.create_study(study_name=args.study, storage=storage,
                                sampler=optuna.samplers.TPESampler(seed=1234),
                                direction='maximize')
    for cid, delta, params in params_list:
        study.enqueue_trial(params)
        print(f'enqueued trial for {cid} (params={params})')
    # optuna v4 removed the top-level optuna.TrialState alias and may expose
    # trial.state as a plain int; compare on values to support both shapes.
    from optuna.trial import TrialState

    def _state_val(s):
        return int(getattr(s, 'value', s))

    waiting = _state_val(TrialState.WAITING)
    pending = [t for t in study.get_trials(deepcopy=False)
               if _state_val(t.state) == waiting]
    print(f'study {args.study}: {len(pending)} waiting trial(s) queued')
    return 0


if __name__ == '__main__':
    sys.exit(main())