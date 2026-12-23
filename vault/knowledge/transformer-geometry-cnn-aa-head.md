---
type: knowledge
verified: 2026-12-18
confidence: high
---

# transformer-geometry-cnn-aa-head

CNN-based amino-acid head on the transformer geometry decoder
(`foldtree2/src/models/mono_decoders.py::Transformer_Geometry_Decoder`),
sibling to the distogram/burial/torsion heads
([[transformer-geometry-distogram-head]],
[[transformer-geometry-burial-torsion-heads]]). Opt-in; defaults unchanged.

## Head

Constructor flags: `output_aa=False`, `aa_num_classes=20`, `aa_hidden=None`
(defaults to `anglesdecoder_hidden`). Modules:

- `head['aa_prenorm']`: LayerNorm(d_model) applied to the [N, D] encoder
  output rows before the Conv1d transpose (a LayerNorm inside the Conv stack
  would normalize the wrong axis).
- `head['aa_cnn']`: Conv1d stack, kernel 3 / padding 1, final 1x1 conv to
  `aa_num_classes` — same convention as `CNN_AA_Decoder.aa_cnn`.

`aa_logits_from_z(z, batch=None)` applies the stack per chain when `batch`
is given (Conv1d never crosses chain boundaries) and returns logits
[N, aa_num_classes]. Forward emits key `'aa'` (None when disabled).

## Trainer (`foldtree2/learn_geometry_lightning.py`)

- Module kwargs (defaults off): `use_aa_loss`, `aa_weight=0.1`,
  `aa_num_classes=20`, `aa_label_smoothing`. Term `aa` in `raw_terms`
  (weight folded in) and `uncertainty_term_names`; CE against
  `data['AA'].x` one-hot argmax; pLDDT mask applied.
- Guards: missing head / missing `AA` track / decoder-vs-module class
  mismatch / target-width mismatch all raise clear RuntimeErrors.
- The `'aa'` key is also consumed by `_get_aa_identity_ids`, so enabling the
  head automatically feeds the SE3 AA-identity conditioning path
  (`aa_identity_ids=`) — no extra wiring needed.
- CLI: `--output-aa`, `--use-aa-loss`, `--aa-num-classes`, `--aa-weight`,
  `--aa-label-smoothing`. `build_decoders` builds the head when either
  flag is set.

## Notes

- Dataset target: `data['AA'].x` is the 20-column one-hot built at
  `foldtree2/src/graphs/pdbgraphmk2.py` line ~1116 (`angles.iloc[:, -20:]`);
  extended alphabets need `--aa-num-classes` matched to the data width.
- Tests: `foldtree2/tests/testing_coarse_ca.py::TestCnnAaHead`.