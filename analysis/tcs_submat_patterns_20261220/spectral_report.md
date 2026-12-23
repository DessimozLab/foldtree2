# Spectral properties of the submats — 2026-12-20

Follow-up to the submat-pattern survey (`report.md`), answering: *do the submats have
spectral properties, and are there patterns?*

**TL;DR — yes, but the patterns are an alphabet-size proxy, not an independent TCS
predictor.**

- **Across K:** the true-model spectral gap shrinks monotonically (0.766 → 0.654,
  K=10→50), the slowest-mode half-life grows (0.91 → 1.06 expected substitutions/site),
  information retention deepens (I(1)/H 0.130 → 0.214; t50 0.30 → 0.42), and the
  clock-resolution peak shifts deeper (tJ_peak 1.00 → 1.52). Bigger alphabet = slower
  mixing = deeper retention — and TCS worsens with K (except the K=50 rebound).
- **Within K=40:** the spectrum is essentially frozen across every compile knob and
  seed (|ΔgapB| ≤ 0.08) while TCS moves independently — bgunif halves the gap and
  doubles the half-life yet TCS is flat (−0.04 vs anchor); seeds move TCS by 3.6 with
  identical spectra; scale07/scale13 move in opposite directions. The cross-submat
  gap↔TCS correlation (+0.48 spearman) is a K confound plus a between-group artifact.
- **The K=50 rebound is invisible spectrally** (K50 ≈ K40 to three decimals) → it is
  an encoder-level story, not dynamics.
- **The one actionable pattern is QC:** undertrained/dead-code alphabets stand out in
  the spectrum without TCS (k50_40ep: 7 zero-frequency codes, gap 0.455 vs 0.654 for
  the trained K=50).

## 1. What is computed, and on which model

The makesubmat file format is a lower-triangular symmetric exchangeability matrix
`s_ij` plus a trailing stationary-frequency row `π`. RAxML-NG reads it as **GTR with
fixed frequencies** (verified by toy run this session: the file tokens are echoed as
`GTR{...}` exchangeabilities, the trailing row becomes `+FU` frequencies, and the free
parameters are branch lengths only — the matrix is not re-optimized). The true
generator is therefore **interpretation B: q_ij = s_ij·π_j** with diagonal
−Σ_j q_ij — *not* the raw symmetric matrix (interpretation A) used for the spectral
columns in the earlier report.

Every matrix is rescaled to expected rate = 1 (÷ rho, where rho = −Σᵢ πᵢ qᵢᵢ as
written) before analysis, putting all submats on a common "expected substitutions per
site" time axis — the frame RAxML-NG effectively infers in (toy test: scaling the whole
matrix ×10 leaves branch lengths and tree unchanged; global scale is absorbed).

Sanity checks (K=10 production): λ₁ = −7.7e-17 ≈ 0; P(t=1) row sums 1 ± 2e-15;
πᵀP = π ± 2e-16; I(0.001)/H = 0.997 → I(1)/H = 0.130 ≤ 1 ✓. Zero-frequency states are
pruned before analysis (k50_40ep: 47 → 40).

Metrics (rescaled-B frame unless noted; all columns in `spectral_summary.csv`):

- **gapB / hlB** — |λ₂| of the symmetrized generator M = D^½Q̃D^−½, and the
  slowest-mode half-life ln2/gapB (expected substitutions/site).
- **gapA / hlA** — same quantities under raw-symmetric reading A (comparison only).
- **I(t)/H** — retention: mutual information between the initial state (stationary π)
  and the state after time t, as a fraction of H(π).
- **t50 / t10** — depths where retention crosses 50% / 10% (log-linear interpolation
  on a 45-point grid over t ∈ [0.01, 100]).
- **J(t) = Σᵢⱼ πᵢ (Q̃P)²ᵢⱼ / Pᵢⱼ** — Fisher information for the time (branch-length)
  parameter; **tJ_peak** = argmax t²J (clock-resolution proxy), **tJ_max** = peak value.
- **rho** — expected rate as written (≈ 1/K, see §4).
- **pi_eff / pi_evenness** — effective alphabet size and π evenness.

## 2. K series — the patterns are clean

| K | rho | gapB | hlB | I(1)/H | t50 | tJ_peak | bench ΔTCS |
|---|-------|------|-----|--------|-----|---------|-----------|
| 10 | 0.1019 | 0.766 | 0.905 | 0.130 | 0.30 | 1.00 | −0.91 |
| 20 | 0.0496 | 0.729 | 0.950 | 0.178 | 0.37 | 1.23 | −5.79 |
| 30 | 0.0312 | 0.720 | 0.963 | 0.184 | 0.38 | 1.23 | −6.33 |
| 40 | 0.0250 | 0.657 | 1.055 | 0.210 | 0.41 | 1.52 | −8.46 |
| 50 | 0.0192 | 0.654 | 1.060 | 0.214 | 0.42 | 1.52 | −5.07 |

1. **Gap shrinks with K** (−15% from K=10 to K=50): larger structural alphabets mix
   toward stationarity more slowly under the true model. The slowest structural mode
   decays on the order of ~1 expected substitution/site at every K (hlB 0.91–1.06).
2. **Retention deepens with K:** at one expected substitution/site, K=10 has lost 87%
   of its initial entropy (I/H = 0.130) while K=50 still retains 21.4%; t50 grows
   0.30 → 0.42.
3. **Clock-resolution peak shifts deeper:** tJ_peak 1.00 (K=10) → 1.52 (K≥40).
4. **ΔTCS follows the same ordering** (K=10 ≫ K≥20), so the cross-submat
   spectral↔TCS correlations (gapB spearman +0.48; I(1)/H −0.57; t50 −0.54; n=19
   submats with TCS arms) are real but largely a **K proxy**.
5. **The K=50 rebound is not spectral:** K50 vs K40 — gapB 0.654 vs 0.657, hlB 1.060
   vs 1.055, I/H 0.214 vs 0.210, t50 0.42 vs 0.41 — indistinguishable at three
   decimals, yet bench TCS is −5.07 vs −8.46. The rebound comes from encoder-level
   differences (different encoder version), not dynamics.
6. A second K=10 matrix (base_40ep, the 40-epoch baseline) has a *larger* gap (0.815,
   faster mixing) than the production K=10 (0.766) — no TCS arms.

**Correction to the earlier report:** its spectral columns (and `arm_summary.csv` /
`submat_properties.csv`) were computed under reading A. The direction survives (A also
shrinks with K: 0.771 → 0.535 for K=10→50) but the magnitudes differ — π-weighting (B)
compresses the spread (0.766 → 0.654) because skewed π partially compensates. For
bgunif (uniform π) A and B coincide exactly (gap 0.287 both ways).

## 3. Within K=40 — the spectrum is frozen; TCS moves anyway

n=14 K=40 matrices; ΔTCS vs the m100__I anchor (−6.20) for the prod40 default matrix:

| matrix | ΔgapB | ΔI(1)/H | Δt50 | ΔTCS vs anchor |
|--------|-------|---------|------|----------------|
| seed0 / seed1 / seed2 | +0.045 / +0.042 / +0.044 | −0.012 | −0.02 | +4.20 / +2.24 / +0.60 |
| hen03 / hen04 / hen06 | ~0.000 | ~0.000 | ~0.00 | +0.64 / +0.36 / +0.40 |
| mk2spot | −0.155 | +0.007 | +0.01 | −4.00 |
| **bgunif** | **−0.369** | **+0.064** | **+0.06** | **−0.04** |
| fid020 | +0.015 | −0.003 | −0.00 | +0.20 |
| fid045 | −0.007 | +0.002 | +0.00 | −0.72 |
| pairbest | 0.000 | 0.000 | 0.00 | +0.08 |
| scale07 | +0.076 | −0.007 | −0.01 | −0.36 |
| scale13 | −0.062 | +0.009 | +0.01 | +0.36 |

1. **Compile knobs barely move the spectrum** (OAT/henikoff |ΔgapB| ≤ 0.08), except
   bgunif (−0.37; gap halved 0.657 → 0.287, half-life ×2.3) and mk2spot (−0.16).
2. **bgunif falsifies spectral sufficiency:** the largest spectral change of any knob —
   yet ΔTCS vs anchor = −0.04. Deeper retention (t50 +0.06) does not help TCS.
3. **Seeds: identical spectra, TCS spread 3.6** (gapB 0.699–0.702; ΔTCS +0.60..+4.20).
   Seed effects live in encoder retraining — *which* tokens/families pair — not in
   aggregate dynamical shape. π-evenness orders the seeds (0.780/0.762/0.757 ↔
   +4.20/+2.24/+0.60), consistent with the survey's descriptive finding.
4. **scale07 vs scale13 is inverted:** the gap moves opposite ways (+0.076 / −0.062)
   and TCS moves opposite ways (−0.36 / +0.36) — gap direction does not predict TCS
   direction within the knob range.
5. **henikoff acts below spectral resolution:** Δspectrum ≈ 0.000 with a consistent
   small TCS gain (+0.36..+0.64) — it reweights which pairs contribute, not the
   dynamical shape.
6. **mk2spot is the only aligned case** (gap −0.155, TCS −4.00) but is confounded with
   the converter change.
7. The within-K40 gapB spearman (+0.47) is driven by between-group contrasts (seed
   cluster high-gap/good-TCS vs mk2spot low-gap/bad-TCS); bgunif and the scale pair
   cut against it. Not a law.

## 4. Calibration findings

- **rho ≈ 1/K exactly** (0.1019 @ K10 ≈ 1/9.8; 0.0250 @ K40 = 1/40; 0.0192 @ K50 ≈
  1/52): makesubmat's "expected rate = 1" normalization is done under reading A's
  diagonal; under the true model B the as-written expected rate is ~1/K. rho is a
  byproduct of K and π shape, not a free knob — its cross-submat pearson with TCS
  (+0.67) is pure K scale (spearman −0.11).
- **RAxML-NG absorbs global matrix scale** (toy test: ×10 rescaling → identical branch
  lengths/tree), so only matrix *shape* affects inference; branch lengths come out in
  the renormalized model's units. The rescaled-B frame (expected rate = 1/site) is the
  natural comparison axis. (The exact internal normalization constant was not verified
  against pipeline logs.)
- Within K=40 rho varies only 0.0238–0.0252 (seeds slightly lower = more skewed π);
  the rho↔TCS spearman (−0.60) within K40 tracks π skew, not a scale effect.

## 5. Spectral QC signal — the one actionable pattern

**k50_40ep** (undertrained K=50 trial; 12/50 codes unused per the vault): K_raw=47,
**7 zero-frequency codes pruned**, gapB=0.455 / hlB=1.523 — dramatically slower mixing
than any trained matrix (production K50: 0.654/1.060; prod40: 0.657/1.055). Dead codes
plus skewed π show up in the spectrum without needing TCS. **Spectral gap and the
zero-frequency count are cheap training-QC diagnostics** for compiled alphabets.

## 6. Provenance checks (verified this session)

- `runs/optuna_alphabet/prod40_bundle/prod40_submat.txt` ≡
  `models/production/40char_minimal_decoder/final_40char_..._submat.txt` —
  **byte-identical** (max|Δ| = 0). The marker25 grid_prod40 arms use the production
  40char matrix; `henikoff_prod40/prod40c_none` is also identical (deduped).
- `runs/optuna_alphabet/encmeasure/bundle/trial_encmeasure_submat.txt` ≈ production
  10char (max|Δs| = 3.3e-5, max|Δπ| = 2e-6 — separately compiled, numerically the same
  matrix). The K10 grid arms and bench FT2_10 share a substitution model; their TCS
  numbers (−1.42 over 12 arms vs −0.91 over 1 arm) come from different arm sets and are
  not directly comparable — both far better than K≥20.
- Content-sha dedup: 21 distinct matrices from 27 submat paths. The K=40 default row
  aggregates 13 arms (12 grid protocols + bench), so its dTCS_mean (−7.38) mixes
  protocols — the OAT comparisons above use the m100__I anchor (−6.20).

## 7. Verdict vs the brief's E5.3 mediation

The brief asked whether matrix properties mediate TCS through information retention.
The spectral evidence says: **retention depth tracks K, and K tracks TCS, but
manipulating retention does not move TCS.** bgunif deepens retention (t50 +0.06, gap
halved) → TCS flat; seeds leave retention untouched → TCS spread 3.6; scale07/13
invert. Spectral properties are a faithful *descriptor* of alphabet size and a useful
*QC flag* (dead codes / undertraining), but not a sufficient statistic for, or a lever
on, TCS outcomes. Consistent with the survey headline: seed variance > knob effects >
(zero) matrix-side signal.

## Caveats

- n = 19 submats with TCS arms (14 within K=40) — small; rank correlations are
  indicative, not law-like.
- The K=40 default row's ΔTCS_mean mixes 12 protocols + bench; knob/seed rows are
  single-arm (m100__I).
- mk2spot/mk2mask are confounded with the converter.
- k50_40ep: 47 → 40 states pruned; no TCS arms (smoke run).
- t50/t10 interpolated on a log grid; tJ_peak resolution limited by the grid.
- RAxML-NG's exact internal normalization constant unverified; scale absorption
  verified.

Artifacts: `spectral.py` (analysis), `spectral_summary.csv` (all columns: gapA/gapB,
hlB, hl3, n_slow, eff, I05H/I1H/I2H, S05–S4, t50/t10, tJ_peak/tJ_max, rho, π stats,
joined TCS arms, dedup paths).