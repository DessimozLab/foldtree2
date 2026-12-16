#!/usr/bin/env python3
"""Audit the rate-het confound in the original F-1 grid (grid_prod40).

Grid design (RESULTS.md, 2026-12-15): 25 families, 12 code combos
(MULTI40_GTR{prod40_submat} + {+I, +I+G4, +G4} x maxiterate{0,100,400,1000})
paired against a CONSTANT AA baseline: LG+G+I on the v11 AA alignment
(--localpair --maxiterate 1000). The 1058813 case study showed rate-het
treatment alone swings the TCS score up to 18 pts (family-specific: +18 at
1058813, ~0 at 1049256/1066375), so the grid's headline claim "nothing
beats the AA baseline" (mean delta -6.2 .. -8.6) is measured under a
MISMATCHED rate-het treatment: code arms +I/+G4 vs AA +G+I.

Arm-vs-arm rankings are reference-invariant (the reference cancels), so
"+I least harmful" and "maxiterate dead" stand; this audit targets the
reference-dependent claim.

New arms re-score the SAME AA alignments with rate-het-MATCHED models:
  audit_lg_i  : LG+I   (matches production code arm m0__I / best m100__I)
  audit_lg_g4 : LG+G4  (matches the +G4 code arms)
Matrix caveat: the AA side stays LG (the learned MULTI40 submat is
alphabet-incompatible); case-study matrix effects were small (<=4 pts)
relative to rate-het effects (up to 18 pts).

Outputs (idempotent; cached score.json per arm/family):
  runs/matrix_sharpening_test/results/audit/<arm>/<fid>/...
  runs/matrix_sharpening_test/audit_confound.json
"""
import json
import shutil
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / 'scripts'))
sys.path.insert(0, str(REPO / 'scripts' / 'optuna_alphabet'))
import matrix_sharpening_test as m  # noqa: E402

GRID = REPO / 'runs/optuna_alphabet/grid_prod40'
OUT = REPO / 'runs/matrix_sharpening_test'
AUDIT_JSON = OUT / 'audit_confound.json'

# combo ids from the grid used for the matched-delta recomputation
COMBO_MATCH_I = ['m100__I', 'm0__I']   # production/best code arms (+I)
COMBO_MATCH_G4 = ['m100__G4']          # +G4 code arms


def _work(task):
    fid, arm, model = task
    plan = m.load_plan()
    entry = plan['families'][fid]
    src_aa = GRID / 'aa_baseline' / 'families' / fid / 'AA' / 'alignment.fasta'
    dest = OUT / 'results' / 'audit' / arm / fid
    dest.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src_aa, dest / 'aa_alignment.fasta')
    shutil.copy2(src_aa, dest / 'alignment.fasta')  # LG accepts AA chars
    res = m.score_combo(dest, entry, model, plan, m.KNOBS,
                        {'combo': arm, 'family': fid, 'mode': 'audit'})
    return fid, arm, res


def main():
    grid = json.loads((GRID / 'grid_results.json').read_text())
    aa_scores = {e['family']: e['score']
                 for e in grid['aa_baseline']['per_family']}
    combos = {c['id']: c for c in grid['combos']}
    families = sorted(aa_scores)

    tasks = []
    for fid in families:
        tasks.append((fid, 'audit_lg_i', 'LG+I'))
        tasks.append((fid, 'audit_lg_g4', 'LG+G4'))

    results = {}
    errors = []
    with ProcessPoolExecutor(max_workers=3) as pool:
        futs = {pool.submit(_work, t): t for t in tasks}
        for fut in as_completed(futs):
            task = futs[fut]
            try:
                fid, arm, res = fut.result()
            except Exception as exc:
                errors.append({'family': task[0], 'arm': task[1],
                               'error': f'{type(exc).__name__}: {exc}'})
                print(f'{task[0]}/{task[1]}: ERROR {errors[-1]["error"]}',
                      flush=True)
                continue
            results.setdefault(fid, {})[arm] = res['score']
            done = sum(1 for f in results.values() for a in f if a is not None)
            print(f'{fid}/{arm}: score={res["score"]} '
                  f'(progress {done}/{len(tasks)})', flush=True)

    # ---- recompute deltas -------------------------------------------------
    rows = []
    for fid in families:
        aa_gi = aa_scores[fid]
        row = {'family': fid, 'aa_lg_gi': aa_gi,
               'aa_lg_i': results.get(fid, {}).get('audit_lg_i'),
               'aa_lg_g4': results.get(fid, {}).get('audit_lg_g4')}
        for combo_id in COMBO_MATCH_I:
            code = aa_gi + combos[combo_id]['per_family'][
                [e['family'] for e in combos[combo_id]['per_family']].index(fid)
            ]['delta_score']
            row[f'code_{combo_id}'] = code
            row[f'delta_bulk_{combo_id}'] = code - aa_gi
            if row['aa_lg_i'] is not None:
                row[f'delta_match_i_{combo_id}'] = code - row['aa_lg_i']
        for combo_id in COMBO_MATCH_G4:
            idx = [e['family'] for e in combos[combo_id]['per_family']].index(fid)
            code = aa_gi + combos[combo_id]['per_family'][idx]['delta_score']
            row[f'code_{combo_id}'] = code
            row[f'delta_bulk_{combo_id}'] = code - aa_gi
            if row['aa_lg_g4'] is not None:
                row[f'delta_match_g4_{combo_id}'] = code - row['aa_lg_g4']
        rows.append(row)

    def mean(xs):
        xs = [x for x in xs if x is not None]
        return round(sum(xs) / len(xs), 2) if xs else None

    summary = {
        'n_families': len(rows),
        'm100__I': {'mean_delta_bulk': mean([r['delta_bulk_m100__I'] for r in rows]),
                    'mean_delta_matched_i': mean([r.get('delta_match_i_m100__I') for r in rows]),
                    'grid_mean': combos['m100__I']['delta']['mean_delta_score']},
        'm0__I': {'mean_delta_bulk': mean([r['delta_bulk_m0__I'] for r in rows]),
                  'mean_delta_matched_i': mean([r.get('delta_match_i_m0__I') for r in rows]),
                  'grid_mean': combos['m0__I']['delta']['mean_delta_score']},
        'm100__G4': {'mean_delta_bulk': mean([r['delta_bulk_m100__G4'] for r in rows]),
                     'mean_delta_matched_g4': mean([r.get('delta_match_g4_m100__G4') for r in rows]),
                     'grid_mean': combos['m100__G4']['delta']['mean_delta_score']},
        'aa_reference_shift': {'mean_aa_lg_i_minus_lg_gi': mean(
            [r['aa_lg_i'] - r['aa_lg_gi'] for r in rows
             if r['aa_lg_i'] is not None]),
            'mean_aa_lg_g4_minus_lg_gi': mean(
            [r['aa_lg_g4'] - r['aa_lg_gi'] for r in rows
             if r['aa_lg_g4'] is not None])},
    }
    AUDIT_JSON.write_text(json.dumps(
        {'summary': summary, 'rows': rows, 'errors': errors}, indent=1))
    print('\n=== summary ===')
    print(json.dumps(summary, indent=1))
    print(f'\n-> {AUDIT_JSON}')


if __name__ == '__main__':
    main()
