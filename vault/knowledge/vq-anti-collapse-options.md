---
type: knowledge
verified: 2026-12-17
confidence: high
---

# VQ anti-collapse knobs + usage diagnostics

Opt-in options on `VectorQuantizerEMA` ([[train-script-families]] entry point
`foldtree2/learn_monodecoder.py`), wired through `mk1_Encoder`
(`foldtree2/src/models/encoder.py`). **All defaults reproduce the historical
behavior exactly** (verified by `foldtree2/tests/test_vq_anticallops.py`, 20
CPU tests + 60 adjacent regression tests).

## Motivation

v11 200-family benchmark (see [[tcs-noise-and-deltas]] and
[[optuna-alphabet-search]]): FT2 with 10 codes matched AlphaFold-2 root-score
parity, while K=20..50 trailed 3.6–8.8% (root and root_nr), worst at K=40.
Concrete mechanism found in the code: the historical codebook init is
`uniform_(-1/K, 1/K)`, so the initial spread **shrinks as 1/K** while the
encoder head ends in Tanh (bounded O(1) embeddings) → at large K the codebook
is a near-origin blob → near-tie assignments → rich-get-richer collapse.
Additionally, dead-code revival was **off in production** (`reset_codes=False`
hardcoded at the encoder construction site), and when enabled it re-inits
with `torch.randn` (std 1 — scale-mismatched vs Tanh data) **every step**.

## Knobs (CLI flag → quantizer param → default)

| CLI | quantizer | default | effect |
|---|---|---|---|
| `--vq-init {uniform_k,uniform_unit,kmeans}` | `vq_init` | `uniform_k` | `uniform_unit`: ±1 init matched to Tanh scale; `kmeans`: lazy k-means++/Lloyd on first training batch, EMA-consistent |
| `--vq-reset-strategy {randn,sample,split}` | `reset_strategy` | `randn` | revival content: N(0,1) / sampled batch rows / perturbed highest-usage code. Needs `--reset-codes` |
| `--reset-codes` | `reset` | False | enable dead-code revival (historical hardcode: off) |
| `--vq-reset-periodic` + `--vq-reset-interval N` | `reset_periodic`, `reset_interval` | False, 500 | revive every N steps instead of every step |
| `--vq-anneal-steps N` + `--vq-anneal-tau-start T` | `anneal_steps`, `anneal_tau_start` | 0, None | soft→hard assignment annealing: regularizer temperature cosine-anneals T→`kl_tau` over N steps; None start = first-batch median distance estimate |
| `--vq-cosine` | `cosine_vq` | False | scale-free cosine assignment; quantized codeword rescaled by ‖x‖; `discretize_z` (inference) mirrors the geometry |
| `--vq-rotation-renorm` | `rotation_renorm` | False | renormalize embeddings to unit sphere after each EMA update (pair with `--vq-cosine`) |

YAML-mappable via the generic config loader (`-`→`_` normalization, unknown
keys ignored). Note `kl_tau` defaults to 1.0 via `getattr` when unset.

## Usage diagnostics (observation-only, every run)

`VectorQuantizerEMA.vq_usage_diagnostics()` ← `mk1_Encoder.vq_diagnostics()`
← per-epoch block in `learn_monodecoder.py` (inside the epoch loop, after
the `Weights/Logit` scalar):

- TensorBoard scalars under `VQ/`: usage_entropy, usage_entropy_norm (H/log K),
  effective_alphabet (perplexity = exp H), top1_share, top5_share,
  rare_code_frac (usage < 0.01× uniform share), zero_code_frac.
- Crash-safe JSON overwritten every epoch:
  `<tensorboard_log_dir>/vq_diagnostics.json` with epoch, diagnostics, and
  the full anti-collapse config (for post-hoc attribution).
- Caveat: `embedding_usage_count` is zeroed for revived codes under
  `sample`/`split` strategies, so counts reflect time-since-last-revival in
  that mode.

Purpose: separate H1 (codebook collapse/imbalance — usage tails shrink as K
grows) from H2 (inference homoplasy ∝ states×taxa) once screening runs land;
prod40 measured effective alphabet 36.44/40.

## Status

Implemented + tested + pushed (dev, commit 2886b08, 2026-12-17). The mk2ab
rerun and the whole pre-run queue pick the diagnostics up automatically with
default behavior unchanged. A/B arms (control vs `uniform_unit` vs
`entropyweight` bump etc.) not yet scheduled — pending user go on the
screening plan.