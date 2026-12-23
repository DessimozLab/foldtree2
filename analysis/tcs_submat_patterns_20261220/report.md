# TCS × submat pattern survey — 2026-12-20

Exploratory join of existing TCS runs with their compiled submats. Read-only over
`runs/optuna_alphabet/` and `models/`; script: `survey.py`; outputs:
`arm_summary.csv`, `per_family_deltas_marker25.csv`, `submat_properties.csv`.

## Data inventory

| cohort | arms | submats | notes |
|---|---|---|---|
| marker25 (25 OMA marker-gene families) | 12 grid_prod40 protocol combos | prod40_bundle (K=40) | AA baseline: grid_prod40/aa_baseline |
| marker25 | 6 submat_screen knob variants | prod40s_* (K=40) | FID020/045, BGUNIF, PAIRBEST, SCALE07/13 |
| marker25 | 3 henikoff tau arms | prod40h_hen03/04/06 (K=40) | tau 0.3/0.4/0.6 |
| marker25 | 3 training-seed arms | trial_seed0/1/2 (K=40, retrained encoders) | r vs prod40 ≈ 0 |
| marker25 | mk2spot, mk2mask | mk2spot_submat / **not found** | mk2 converter arms |
| marker25_K10 (same 25 families) | 12 grid/PROD10 combos | encmeasure (K=10 trial encoder) | own AA rows per combo |
| bench200 (100 CATH + 100 OMA) | FT2_10..50, 3Di | models/production/{10..50}char | bench/benchmark_scores_v11.csv |

Δ = per-family paired TCS `score` minus AA (defined rows only), family bootstrap CI.
Noise floor (vault): 25-family cohort ±~3.7; effects below ~1 TCS unresolvable.

## Arm summary (mean Δscore vs AA)

- **marker25, K=40 prod40, protocol combos:** −6.2 (+I) / −7.16 (+I+G4) / −8.0..−8.64 (+G4); range 2.44. maxiterate m100=m400=m1000 (m0 outlier).
- **marker25, knob variants:** −5.84..−6.92 (range 1.36); vs none −6.2: FID020 +0.20, FID045 −0.72, BGUNIF −0.04, PAIRBEST +0.08, SCALE07 −0.36, SCALE13 +0.36 — reproduces `bootstrap_screen_verdicts.json` exactly.
- **marker25, henikoff:** HEN03 −5.56, HEN04 −5.84, HEN06 −5.80 (+0.36..+0.64 vs none; tau 0.3 best).
- **marker25, seeds:** seed0 −2.00, seed1 −3.96, seed2 −5.60 (range 3.60).
- **marker25, mk2:** MK2SPOT −10.20, MK2MASK −11.50 (confounded with converter/encoder change).
- **marker25_K10:** −0.72..−1.84 (best arm overall: PROD10_m0__G4 −0.72).
- **bench200:** FT2_10 −0.91, FT2_20 −5.79, FT2_30 −6.33, FT2_40 −8.46, FT2_50 −5.07, 3Di −16.53.
  Per dataset: losses concentrate in OMA (FT2_20..50: −9.5..−13.5, 3Di −28.2) vs CATH (−1.0..−3.5).

## Patterns noticed

1. **Alphabet size dominates.** K=10 is near-neutral vs AA in both cohorts
   (marker25 −0.7..−1.8; bench200 −0.91); K=20–40 loses 5.8–8.5. Spectral gap
   shrinks with K (0.771 @10 → 0.585 @40 → 0.535 @50; slowest-mode half-life
   0.90 → 1.19 → 1.30 substitutions), but K=50 breaks monotonicity (−5.07, better
   than K=30/40). Caveat: K arms mix encoder versions (encmeasure trial vs
   production; 20/40char are mk2_contactsfix), so this is partly an encoder
   comparison, not a pure submat effect.
2. **Training-seed variance exceeds every compile-knob effect.** Seed range 3.60 >
   protocol range 2.44 > knob range 1.36. Seed arms have r≈0 vs prod40 (different
   token vocabularies) yet seed0 is the best K=40-family arm: *matrix distance from
   prod40 does not predict ΔTCS*.
3. **Matrix-side r is uninformative about ΔTCS.** BGUNIF reshapes the matrix hard
   (r=0.48, uniform pi_eff 40.0, spectral gap halved 0.585→0.287) yet ΔTCS ≈ 0
   (root_score +6.76 = off-objective). HEN arms are r≈1.000 (near-identical
   matrices) yet consistently +0.36..+0.64. Neither "same" nor "different" matrix
   predicts effect direction/magnitude.
4. **Inference protocol moves TCS as much as submat knobs.** Same submat, +I >
   +I+G4 > +G4 consistently (−6.2 / −7.16 / −8.0..−8.64); maxiterate ≥100 inert.
   K=10 grid shows the same protocol sensitivity (range 1.12) with a different
   ordering (m0__G4 best). Any submat-knob effect <~1.4 TCS is inside the
   protocol-only spread.
5. **Two noise structures in per-family deltas.** Family deltas correlate r≈0.83–0.94
   within protocol and knob groups (stable family "receptivity"; corr(Δ, AA score)
   ≈ −0.29..−0.39 — low-AA-TCS families lose more), but only r≈0.33–0.39 against
   seed arms: encoder retraining reshuffles *which* families benefit, not just the
   mean. Compile-knob/protocol effects ride on stable family difficulty; seed
   variance is a family×encoder interaction.
6. **Descriptive property orderings (small n, not causal).** Within seeds, more
   skewed pi ↔ worse TCS (seed0 even=0.780/pi_max=0.063 → −2.0; seed2
   0.757/0.092 → −5.6). mk2spot has the most skewed pi (pi_max 0.098) and the
   worst ΔTCS (−10.2) — confounded with converter. pi evenness across bench K arms
   shows no clean order (FT2_20 even=0.958 → −5.79 vs FT2_50 even=0.807 → −5.07).
7. **FT2_10's loss is lineage-shared, not idiosyncratic.** bench200 FT2_10:
   root_score −10.43 but root_score_nr −1.24 (near-neutral non-redundant score);
   for K≥20 both are negative. The K=10 penalty is concentrated in contributions
   shared by all leaves.

## Gaps / caveats

- mk2mask submat not located (arm included without matrix properties).
- bench v11 arms use production submats of differing encoder vintages; marker25
  K40/K10 arms use prod40_bundle/encmeasure — cross-cohort joins are indicative.
- 25-family cohort noise floor (±3.7) exceeds most knob/protocol effects; only
  K10-vs-K40 (~5–7) and seed range (3.6) are resolvable there.
- Q reconstructed from written lower-triangular exchangeabilities + bg-freq line;
  makesubmat symmetrizes rates without pi-reweighting, so the written matrix's
  stationary distribution is uniform while the freq line is auxiliary — spectral
  quantities here are for the symmetric-rate generator. **Superseded by the
  2026-12-20 spectral deep-dive** (`spectral_report.md`): RAxML-NG actually reads
  these files as GTR with *fixed* frequencies (π-weighted generator q_ij = s_ij·π_j,
  toy-run verified), so the A-frame numbers above understate the true-model spread
  (B-frame gap 0.766→0.654 for K=10→50 vs A-frame 0.771→0.535); direction unchanged.

## Follow-up (2026-12-20): spectral deep-dive

Dedicated spectral analysis after this survey — `spectral.py`, `spectral_report.md`,
`spectral_summary.csv` (21 distinct matrices, sha-dedup from 27 paths; true-model
B-frame spectra, retention curves, Fisher-resolution proxy, joined to TCS deltas).
Headline results: (1) spectra track K cleanly (gap 0.766→0.654, retention depth
t50 0.30→0.42, clock-resolution peak tJ_peak 1.00→1.52 for K=10→50) but the
cross-submat gap↔TCS correlation (+0.48 spearman) is a K proxy; (2) within K=40 the
spectrum is frozen across all knobs/seeds while TCS moves independently — bgunif
halves the gap for ΔTCS −0.04 vs anchor, seeds move TCS 3.6 with identical spectra
→ spectral properties are not a sufficient statistic for TCS (E5.3 mediation
unsupported at knob/seed level); (3) the K=50 rebound is invisible spectrally
(K50 ≈ K40 to 3 decimals) → encoder-level; (4) spectral gap + zero-frequency count
is a cheap training-QC diagnostic (k50_40ep: gap 0.455, 7 dead codes);
(5) RAxML-NG absorbs global matrix scale (toy-verified) — only shape matters;
rho ≈ 1/K is a makesubmat normalization byproduct.