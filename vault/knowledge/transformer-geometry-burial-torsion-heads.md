---
type: knowledge
verified: 2026-12-18
confidence: high
---

# transformer-geometry-burial-torsion-heads

Burial and CA-torsion supervision heads on the transformer geometry output,
sibling to the decoupled distogram head ([[transformer-geometry-distogram-head]]).
All opt-in; defaults keep existing checkpoints/behavior unchanged.

## Decoder side (`foldtree2/src/models/mono_decoders.py`)

`Transformer_Geometry_Decoder` constructor flags (all default False):
- `output_burial`, `burial_bins=3` → `head['burial_head']` ([N, bins] logits).
- `output_torsion_bins`, `torsion_bins=12` → `head['torsion_bin_head']`
  ([N, bins] logits).
- `output_torsion_angle` → `head['torsion_angle_head']` ([N] regression).

Heads are LayerNorm → MLP (first two `anglesdecoder_hidden` entries, or
`distogram_hidden` when set) → GELU stacks on the per-residue encoder output
`z`. Forward adds `burial_logits` / `torsion_bin_logits` /
`torsion_angle_pred` (None when disabled).

## Targets

- Burial: dataset track `burial_bin` (`pdbgraphmk2._make_burial_bins`:
  0/1/2 by 8 Å neighbor count, cutoff 8 Å) stored as `data['burial_bin'].x`.
- Torsion bins: dataset track `torsion_bin`
  (`pdbgraphmk2._make_torsion_bins`: CA pseudo-dihedral of residues
  (j-1, j, j+1, j+2), wrapped to [0, 2π), digitized into 12 equal bins).
- Torsion angle (regression): computed at loss time from `data['coords'].x`
  by `ca_torsion_targets` in `foldtree2/learn_geometry_lightning.py`, which
  mirrors the numpy dihedral convention exactly (verified against
  `_dihedral_rad` / `_make_torsion_bins` in tests). Chain-end residues
  duplicate the nearest defined value, matching the track convention.

## Trainer side (`foldtree2/learn_geometry_lightning.py`)

Module kwargs (defaults off): `use_burial_loss`, `burial_weight=0.1`,
`burial_bins=3`, `burial_label_smoothing`; `use_torsion_bin_loss`,
`torsion_bin_weight=0.1`, `torsion_bins=12`, `torsion_bin_label_smoothing`;
`use_torsion_angle_loss`, `torsion_angle_weight=0.1`. Terms `burial`,
`torsion_bin`, `torsion_angle` join `raw_terms` (weight folded in) and
`uncertainty_term_names`. Classification terms are CE with optional label
smoothing; the regression term uses `periodic_angle_smooth_l1`. pLDDT
pair/residue masking applies when `--use-plddt-mask` is on.

CLI: `--output-burial/--use-burial-loss`, `--output-torsion-bins/
--use-torsion-bin-loss`, `--output-torsion-angle/--use-torsion-angle-loss`
plus weight/bin/label-smoothing flags. `build_decoders` builds a head when
either its output flag or its loss flag is set. Bin mismatches (decoder vs
loss, or target vs bins) raise clear RuntimeErrors, as do missing tracks or
heads.

## Notes

- φ/ψ/ω supervision already exists via the angles head + `bondangles` track;
  these heads cover burial class and CA backbone pseudo-torsion instead.
- Tests: `foldtree2/tests/testing_coarse_ca.py::TestBurialTorsionHeads`.