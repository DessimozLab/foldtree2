---
type: insight
verified: 2026-12-20
confidence: medium-high
---

# tcs-submat-pattern-survey

Exploratory join of all existing TCS runs with their compiled submats
(2026-12-20). Artifacts: `analysis/tcs_submat_patterns_20261220/`
(`survey.py`, `report.md`, `arm_summary.csv`,
`per_family_deltas_marker25.csv`, `submat_properties.csv`; spectral follow-up:
`spectral.py`, `spectral_report.md`, `spectral_summary.csv`). Coverage:
25-family marker-gene cohort (12 protocol combos, 6 OAT knob variants,
3 henikoff arms, 3 retrain-seed arms, mk2spot/mk2mask, 12 K=10 combos)
plus bench-v11 200-family cohort (FT2_10..50, 3Di) — see
[[optuna-alphabet-search]] and [[tcs-noise-and-deltas]].

## Durable patterns

1. **Alphabet size dominates ΔTCS**: K=10 near-neutral vs AA in both
   cohorts (marker25 −0.7..−1.8; bench200 −0.91); K=20–40 loses 5.8–8.5;
   K=50 breaks monotonicity (−5.07). Spectral gap shrinks with K
   (A-frame 0.771→0.585→0.535; corrected B-frame 0.766→0.654 — see spectral
   deep-dive below) but does not order effects.
   Confound: K arms mix encoder vintages (encmeasure trial vs
   production; 20/40char mk2_contactsfix).
2. **Training-seed variance (range 3.60) exceeds protocol range (2.44)
   and compile-knob range (1.36)**; seed arms have r≈0 vs prod40 yet
   include the best K=40-family arm → matrix distance from prod40 does
   not predict ΔTCS.
3. **Matrix-side r is uninformative**: BGUNIF (r=0.48, gap halved) ≈ 0
   ΔTCS with +6.76 off-objective root shift; HEN arms (r≈1.000)
   +0.36..+0.64. Replicates the OAT verdicts in
   [[pre-run-queue-results]] / [[tcs-noise-and-deltas]].
4. **Protocol spread ≥ knob spread**: same submat, +I > +I+G4 > +G4
   (−6.2/−7.16/−8.0..−8.64); maxiterate ≥100 inert. Knob effects
   <~1.4 TCS sit inside protocol-only spread.
5. **Two noise structures**: per-family deltas correlate r≈0.83–0.94
   within protocol/knob groups (stable family receptivity; corr(Δ, AA
   score) ≈ −0.3) but only r≈0.33–0.39 vs seed arms — retraining
   reshuffles which families benefit, not just the mean.
6. **FT2_10 bench loss is lineage-shared**: root_score −10.43 vs
   root_score_nr −1.24.

## Spectral deep-dive (2026-12-20)

Dedicated follow-up: 21 distinct matrices (sha-dedup from 27 submat paths),
true-model spectra + retention/resolution curves joined to TCS deltas.
RAxML-NG semantics verified by toy run: submat file = GTR exchangeabilities
with **fixed** frequencies (+FU); free params = branch lengths only; global
matrix scale absorbed (×10 rescale → identical tree). True generator is
π-weighted (q_ij = s_ij·π_j), rescaled to expected rate 1 for analysis.

- **Model correction**: earlier spectral columns were A-frame (raw symmetric,
  uniform stationary); B-frame (true model) compresses the K spread (gap
  0.771→0.535 becomes 0.766→0.654 for K=10→50). bgunif identical in both
  (uniform π).
- **K-series patterns**: gap shrinks with K (0.766→0.654), slowest-mode
  half-life ≈1 sub/site at all K (0.91→1.06), retention deepens (I(1)/H
  0.130→0.214; t50 0.30→0.42), clock-resolution peak shifts deeper (tJ_peak
  1.00→1.52). Cross-submat gap↔ΔTCS spearman +0.48 — largely a K proxy.
- **Within K=40 the spectrum is frozen**: OAT/henikoff/seeds |ΔgapB| ≤ 0.08
  except bgunif (−0.37, gap halved, half-life ×2.3 → ΔTCS −0.04 vs anchor)
  and mk2spot (−0.16 → −4.00, converter-confounded). Seeds: identical
  spectra (gap 0.699–0.702) with TCS range 3.6; π-evenness orders them.
  scale07/13 inverted. → spectral properties are not a sufficient statistic
  for TCS; the brief's E5.3 mediation (properties→retention→TCS) is
  unsupported at knob/seed level.
- **K=50 rebound invisible spectrally** (K50 ≈ K40 to 3 decimals) →
  encoder-level, not dynamics.
- **QC signal**: k50_40ep undertrained — 7/47 codes zero-frequency, gap 0.455
  vs 0.654 for trained K50. Gap + zero-count = cheap training QC without TCS.
- **Calibration**: rho (expected rate as written) ≈ 1/K — makesubmat
  normalization byproduct; only matrix shape affects inference.
- **Provenance verified**: prod40_bundle ≡ production 40char (byte-identical;
  prod40c_none too); encmeasure ≈ production 10char (max|Δs| 3.3e-5) — K10
  grid arms and bench share the substitution model.

## Gaps

- mk2mask submat not located (arm lacks matrix properties).
- 25-family noise floor (±3.7) exceeds most knob/protocol effects;
  only K10-vs-K40 and seed range are resolvable there.
- ~~Submat Q reconstruction caveat~~ resolved by the spectral deep-dive:
  RAxML-NG uses the π-weighted generator (q_ij = s_ij·π_j) with fixed
  frequencies; earlier A-frame spectral numbers are superseded.