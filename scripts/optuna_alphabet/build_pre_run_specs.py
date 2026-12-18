#!/usr/bin/env python
"""Build specs for the 2026-12-17 pre-run check queue (user directive B6/B7/C11).

B6 seed sensitivity : seed0/1/2 replicate the FULL screening recipe (40ep,
    half set, production defaults, num_embeddings 40) at three training
    seeds so seed-induced TCS variance can be sized against knob effects.
B7 loss-weight OAT  : oat_base10 + the high extreme (0.20) of edgeweight /
    logitweight / xweight, 10 epochs, train-only; compared on val AA
    accuracy (proxy). Low extremes are phase 2, conditional on phase-1
    movement (two-stage OAT to bound GPU cost).
C11 alphabet smoke  : smoke50 (12ep, full stages) -- size 50 is new to the
    search space. Size 10 reuses base_40ep's bundle and size 40 the
    prod40_bundle for D1 code-usage analysis (zero extra GPU).

Fixed recipe mirrors optuna_controller.define_search_space at default knob
values: lr 1e-4, commitment 0.9, vqweight 0.15, weights 0.1, dropouts 0.01,
geometry heads excluded (weights 0.0), submat defaults (fident 0.3, pair_row
first, weight_mode none, tau 0.6, bg_mode accession, scaling 1.0), eval
pinned m100/+I (pre-run item B4, commit 982613d).
"""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
CK = ROOT / 'runs' / 'optuna_alphabet' / 'pre_run_checks'

FIXED_TRAINING = {
    'epochs': 40,
    'seed': 0,
    'val_seed': 7,
    'num_embeddings': 40,
    'sequence_use_xsatransformer': True,
    'sequence_use_cnn_decoder': True,
    'learning_rate': 0.0001,
    'commitment_cost': 0.9,
    'vqweight': 0.15,
    'edgeweight': 0.1,
    'logitweight': 0.1,
    'xweight': 0.1,
    'aa_decoder_dropout': 0.01,
    'sequence_dropout': 0.01,
    # Geometry heads excluded from the loss (standing directive); pinned 0.
    'fft2weight': 0.0,
    'angles_weight': 0.0,
    'ss_weight': 0.0,
    'quat_geo_weight': 0.0,
    'quat_angle_weight': 0.0,
}
FIXED_SUBMAT = {
    'fident_thresh': 0.3,
    'pair_row': 'first',
    'weight_mode': 'none',
    'henikoff_tau': 0.6,
    'bg_mode': 'accession',
    'scaling_factor': 1.0,
}
FIXED_EVAL = {'raxml_rate_het': '+I', 'mafft_maxiterate': 100}
OAT_EXTREMES = {
    'edgeweight': 'oat_edge020',
    'logitweight': 'oat_logit020',
    'xweight': 'oat_x020',
}


def spec(trial_id, **training_overrides):
    training = dict(FIXED_TRAINING)
    training.update(training_overrides)
    return {
        'trial_id': trial_id,
        'base_config': 'configs/production_alphabet.yaml',
        # mk2 migration (user decision 2026-12-18): pre-run specs built from
        # now on use the mk2 half-set; specs already generated under
        # runs/optuna_alphabet/pre_run_checks/specs/ keep their legacy path.
        'dataset': '/home/dmoi/projects/foldtree2/runs/mk2_ab/ft2_train_half_mk2.h5',
        'num_embeddings': training['num_embeddings'],
        'training': training,
        'submat': dict(FIXED_SUBMAT),
        'eval': dict(FIXED_EVAL),
    }


def main():
    (CK / 'specs').mkdir(parents=True, exist_ok=True)
    specs = {}
    for s in (0, 1, 2):
        specs[f'seed{s}'] = spec(f'seed{s}', seed=s)
    specs['oat_base10'] = spec('oat_base10', epochs=10)
    for knob, tid in OAT_EXTREMES.items():
        specs[tid] = spec(tid, epochs=10, **{knob: 0.20})
    specs['smoke50'] = spec('smoke50', epochs=12, num_embeddings=50)
    for tid, s in sorted(specs.items()):
        (CK / 'specs' / f'{tid}.json').write_text(json.dumps(s, indent=2) + '\n')
    # Frozen 25-family selection identical to the controller's evaluate_local.
    plan = json.loads((ROOT / 'runs/optuna_alphabet/local_cohort/plan.json').read_text())
    fams = sorted(plan['families'])[:25]
    (CK / 'families25.txt').write_text('\n'.join(fams) + '\n')
    print(f'wrote {len(specs)} specs + families25.txt ({len(fams)} families) to {CK}')


if __name__ == '__main__':
    main()