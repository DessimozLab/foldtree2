---
type: knowledge
verified: 2026-12-17
confidence: high
---

# tcs-noise-and-deltas

How TCS deltas are measured, the canonical none baseline, and the row-layout
gotchas that silently corrupt comparisons. Helper module:
`scripts/optuna_alphabet/grid_starting_points.py`.

## Row layout and helpers

Score rows live at `<output>/families/<fid>/<method>/tcs/score.json` with
`score` (TCS, higher better), `root_score` (taxonomy-overlap sum: path
accumulation of `len(lineage)` per leaf, `foldtree2/src/trees/treescore.py`),
`root_score_nr` (**non-redundant** root score — removes the contribution of
lineage info shared by all leaves; user clarification 2026-12-17),
`score_status` (`defined` required for pairing), `method`, `family`.
`score_rows(root)` globs exactly one level (`families/*/*/tcs/...`).
`per_family_deltas(baseline_rows, combo_rows, trial_name)` pairs on family
and **hardcodes the baseline method tag `'AA'`** — to compare an arm against
a non-AA baseline, re-key those rows under `'AA'` first (yields arm-minus-
baseline directly).

## Canonical none baseline

The production-default submat reference arm is
`runs/optuna_alphabet/grid_prod40/PROD40_m100__I` → mean **−6.20** vs AA
(n=25 marker-gene cohort).

> [!warning] Combo-dir dedupe trap
> `grid_prod40/` nests rows under 12 combo subdirs (`PROD40_m100__I`,
> `PROD40_m0__G4`, ...). A naive rglob dedupe by `(family, method)` silently
> keeps the wrong combo (e.g. `PROD40_m0__G4` gives −7.16 vs the −6.20
> anchor). Always pin the combo directory explicitly.

## Noise floor

25-family cohort: family-level TCS SD ≈ 9.45 → paired bootstrap SE ±1.86,
95% CI ≈ ±3.7; effects below ~1 TCS mean are unresolvable. The 200-family
stratified cohort shrinks paired SE to ~±0.66 (√8) — the stated reason for
the cohort expansion ([[optuna-alphabet-search]]).

## OAT screen verdicts (2026-12-17, n=25 paired bootstrap vs none)

pair_row `best`: identical matrix (r=1.000) → inert. bg_mode `uniform`:
matrix reshaped (r=0.48) but ΔTCS −0.04 [−1.32,+1.08] → no objective
effect (its +6.76 root-score shift is off-objective). scaling 0.7/1.3:
−0.36/+0.36, CIs straddle 0, matrix r≈0.99 (RAxML-side) → inert.
fident 0.20/0.45: +0.20/−0.72 (weak, directional) → kept as search dim.
henikoff weight_mode: +0.36..+0.64 (t=1.4–1.6) → kept. Evidence:
`runs/optuna_alphabet/submat_screen/bootstrap_screen_verdicts.json`.