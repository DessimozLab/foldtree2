---
type: knowledge
verified: 2026-12-18
confidence: high
---

# transformer-geometry-distogram-head

Distogram (pairwise distance-bin) supervision for the geometry trainer is
decoupled from the CNN contact head: it rides on the transformer encoder
output of `Transformer_Geometry_Decoder` (`foldtree2/src/models/mono_decoders.py`).

## Decoder side

- New constructor flags: `output_edge_logits=False`, `distogram_bins=16`,
  `distogram_hidden=None` (defaults to the angles-head hidden sizes).
- When enabled, a `head['edge_logits_mlp']` (LayerNorm → MLP → bins) scores
  residue pairs from the concatenated transformer output.
- `pair_edge_logits(z, pair_index)` returns symmetrized logits `[P, bins]`
  (both (i,j) and (j,i) averaged); raises if the head is disabled.
- `forward(..., contact_pred_index=pairs)` adds `edge_logits` to the output
  dict (None when no pairs are supplied).

## Trainer side (`foldtree2/learn_geometry_lightning.py`)

- `GeometryFocusedModule` kwargs: `use_distogram_loss=False`,
  `distogram_weight=0.1`, `distogram_bins=16`, `distogram_min_bin=2.0`,
  `distogram_max_bin=21.0`, `distogram_pairs_per_graph=2048`,
  `distogram_min_seq_sep=1`, `distogram_label_smoothing=0.0`.
- Loss term `distogram` is added to `raw_terms` (weight folded in, matching
  the convention of other terms) and is listed in `uncertainty_term_names`
  so Kendall UW can learn its log-variance.
- Pairs come from `sample_random_pairs_by_batch` (fape.py); targets from
  `data['coords'].x` via `distogram_loss` (CE over squared-distance bins,
  `reduction="none"` → averaged by the trainer). Optional pLDDT pair
  filtering when `--use-plddt-mask` is on (both endpoints must pass).
- Head bin count must match `--distogram-bins`; mismatches and a missing
  head raise clear RuntimeErrors.

## Output toggles

`build_decoders` now honors `--output-rt`, `--output-ca-steps`, `--output-ss`,
`--output-angles` (BooleanOptionalAction, default True) instead of hardcoding
all heads on. `_compute_total_loss` guards frame-dependent terms so disabling
frame outputs skips (or clearly errors on) losses that need them.

## Notes

- The monodecoder coupled path (`recon_loss_diag` in
  `foldtree2/src/losses/losses.py`) is untouched; decoupling means the
  transformer decoder gets its own head, not that the old path was removed.
- Tests: `foldtree2/tests/testing_coarse_ca.py::TestTransformerDistogram`.
- `learn_production_staged_transformer_geometry.py` overrides
  `_compute_total_loss`, so the distogram term does not fire there.