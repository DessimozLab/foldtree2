# Code-review TODO — monodecoder training path (2026-12-15)

Source: consolidated review of `test_monodecoders.ipynb`, encoder/decoder/quantizer
source, and the data pipeline. Full findings with evidence: skill
`foldtree2-experiments` -> `references/code-review-findings.md` (#1-#19 below map to
those findings), working notes in session scratch `review_notes.md`.

Production trials (`normalize_losses=False`) are NOT affected by P0-1/P0-3; the rest
apply to any future run, notebook or script.

## P0 — training-correctness fixes (do before the next training run)

- [x] **P0-1. Fix `active_losses` index bugs.** Append index 6 (disto slot) in BOTH
      loops (notebook training cell ~1817; `learn_monodecoder.py:1775-1810`); append
      index 2 (vq) in `learn_monodecoder.py` when `normalize_losses=True`. Task order:
      [aa0, edge1, vq2, fft2_3, angles4, ss5, logit6, fape7, lddt8, delta9,
      quat_geo10, quat_angle11] (`learn_monodecoder.py:976-990`).
      Accept: smoke run with `normalize_losses=True` logs disto+vq terms nonzero. (#1)
      DONE 2026-12-15: script loops already patched (prev session); notebook cell 35
      gained append(6)+append(5); UW-mask smoke test passed (no GPU needed).
- [x] **P0-2. Rename/rewire the `logitloss` variable.** It holds DISTO loss, not edge
      logits (`recon_loss_diag` returns `(edge_sum, disto_sum)`, `losses.py:505`;
      `_with_regs` returns `(edge_total, disto_total, components)`, `losses.py:835-838`).
      Rename to `distoloss` in both loops to stop future misreading. (#2)
      DONE 2026-12-15: renamed in learn_monodecoder.py + notebook cells 34/35; metric
      keys/TB tags/UW task_names left stable for log-schema continuity.
- [x] **P0-3. Notebook: build `train_loader` on the split.** The training cell
      (~dump line 1618) rebuilds it on the full `struct_dat`, overwriting the 90/10
      split loader (~line 193). Accept: training iterates the split loader; val
      metrics come from held-out structures. (#11)
      DONE 2026-12-15: cell 33 -> DataLoader(train_dataset, ...); cell 23 probe
      renamed to sample_loader. Verified no cell rebuilds on struct_dat.
- [x] **P0-4. Notebook: guard the empty active list.** Pass
      `active=active_losses if normalize_losses else None` (mirror
      `learn_monodecoder.py`); currently `normalize_losses=False` -> empty list ->
      all-zero mask -> silent zero-loss training. (#4)
      DONE 2026-12-15: cell 35 guard added.
- [x] **P0-5. Restore contact-score normalization.** Delete the dead
      `znorm = z` overwrite after `F.normalize(...)` in both CNN_geo classes
      (`mono_decoders.py` ~356-360 and ~660-665). Accept: edge scores are
      cosine-like; retrain and compare edge-loss curve. (#9)
      VERIFIED-NO-ACTION 2026-12-15: no dead overwrite exists. Both blocks
      (HeteroGAE_geo_Decoder L302-305, CNN_geo_Decoder L674-678) are proper
      if/else; the `else: znorm = z` runs only when normalize=False. Notebook
      geometry_cnn is built with normalize=True -> edge scores already
      cosine-like. Review finding #9/A2 was a misread of the else branch.
- [x] **P0-6. Make `normalize_losses` real or drop it.** `recon_loss_diag` never
      applies `normalize` (`losses.py:365,420-505`); `_with_regs` supports it but is
      never called with it; `aa_reconstruction_loss` hardcodes label_smoothing=0.1
      (`losses.py:1012-1043`). Decide: implement, or remove the flag and document. (#3)
      DONE 2026-12-15 — decision: IMPLEMENT. (a) `recon_loss_diag` body now divides
      edge+disto totals by n_res when normalize=True (mirrors _with_regs semantics);
      smoke test passed (scale check edge_on*n_res==edge_off, empty-mask guard, grads).
      (b) `aa_reconstruction_loss`: normalize documented as NO-OP (CE mean is already
      per-residue); label-smoothing revisit deferred to P2-1. (c) `normalize=` wired
      into ALL `recon_loss_diag_with_regs` call sites: learn_monodecoder.py 1318/1508/
      1757/1928 + notebook cell 35. Note: in _with_regs the reg term is added after
      normalization (pre-existing semantics, left untouched).
- [x] **P0-7. Move NaN/Inf grad check after `scaler.unscale_`** and widen beyond the
      first 5 encoder + 5 decoder params (notebook ~1955-2035); fix the dead
      post-loop break (nan_detected reset inside skip block). (#5)
      DONE 2026-12-15: per-batch pre-unscale check removed; scan moved to
      optimizer-step time after `scaler.unscale_()`, over ALL encoder+decoder
      params, in both the accumulation block and the epoch-end remainder block.
      Bad step: grads discarded, optimizer.step() skipped (GradScaler tracks inf
      but NOT nan), scaler.update() still called to reset the state machine
      (inf backs the scale off). `nan_step_count`/`max_nan_steps=20` replace the
      dead reset: steps are skipped but training stops at the threshold, making
      the post-loop + epoch-level breaks reachable. State-machine smoke test
      passed (clean/NaN/inf/recovery, no double-unscale RuntimeError).
      UPDATE 2026-12-16: ported to `learn_monodecoder.py` too (script previously had
      NO grad-NaN protection): same post-`unscale_` scan over ALL encoder+decoder
      params in both the accumulation block and the epoch-end remainder block,
      `--max-nan-steps` CLI (default 20), `nan_stop` flag breaks the epoch loop.
      Extracted into `foldtree2/src/training/grad_guard.py`
      (`guarded_optimizer_step`) so it is unit-testable: state-machine tests in
      `tests/test_grad_guard.py` (clean step, NaN/Inf skip, CPU-GradScaler scale
      backoff 1024->512, single-unscale, scheduler frozen on skipped steps).
- [x] **P0-8. Delete or fix the dead weight-scheduler partials** in the notebook
      (`scheduler_type=` kwarg vs `schedule_type=` signature; never called). (#6)
      DONE 2026-12-15: all 7 partials deleted (verified each was referenced only
      at its own definition; cell 35 uses constant weights). `partial` import
      removed; `loss_weight_scheduler` function kept (correct, mirrors script
      utility; live usage is learn_monodecoder.py args.loss_schedule_* path).
      Pointer comment left in cell 15. Cell 15 compiles; no lingering refs.

## P1 — data & signal quality

- [x] **P1-1. Exclude sequence-local contact edges.** `_compute_contact_matrix`
      (`pdbgraphmk2.py:783-788`) has no |i-j| exclusion (~11-22% of edges are
      |i-j|<=2, runtime-verified). Either filter |i-j|<=2 at edge construction /
      collate, or wire the dead `nclamp`/`diag_dist` separation weighting
      (`losses.py` ~435-462). Accept: edge loss computed on long-range pairs;
      compare retention/TCS after retrain. (#12, #7)
      DECISION 2026-12-15: loss-side filter implemented (option A — filter the
      supervision, not the graph; keeps edge construction/collate and eval
      semantics untouched). `min_seq_sep` param added to `recon_loss_diag` and
      `recon_loss_diag_with_regs`: positive supervision (decoder input, edge
      BCE, disto CE, plddt mask) covers only pairs with |i-j| > min_seq_sep;
      negative sampling still receives the FULL positive set, so sequence-local
      true contacts are never mislabeled as negatives — they stay neutral.
      Wired as `--min-seq-sep` (default 0 = exact backward compat) through all
      8 learn_monodecoder.py call sites + notebook (`min_seq_sep` knob, cell 8;
      both cell-35 call sites). Fixed 3 alignment bugs in the initial WIP
      (disto indexed the full pos set against pos_sup-aligned logits; plddt
      mask likewise) and one latent NaN (recon_loss_disto's unguarded final
      .mean() on an empty filtered/masked set). Verified scratch/p11_verify.py
      (CPU, foldtree2 env): baseline sees all edges & is deterministic; filter
      sees only |i-j|>2 while the sampler gets the full set; filter+plddt
      runs crash-free with head gradient; all-local edge set gives finite
      losses. p12/p15 verifications re-pass. The dead `nclamp`/`diag_dist`
      weighting (#7) stays dead — the filter supersedes it. PRODUCTION:
      default 0 changes nothing; enabling `--min-seq-sep 2` belongs to the
      F-2 retrain (accept: edge loss on long-range pairs; compare
      retention/TCS after retrain).
- [x] **P1-2. Decide the fate of `edge_logits_mlp`.** Built
      (`output_edge_logits=True`) but never consumed by any loss — head stays at
      init. Wire a BCE term or remove the head. (#2/#6)
      DECISION 2026-12-15: KEEP the head — no code change needed. The review
      claim "never consumed by any loss" was wrong: it IS consumed by
      `recon_loss_disto` (8-bin distance CE over `res['edge_logits']`), the 2nd
      return of `recon_loss_diag`/`_with_regs`, weighted by `logitweight` (0.1
      prod) in both UW stack (learn_monodecoder.py:1893) and non-UW sum (:1906).
      It never learned because of the P0-1 bug: index 6 was never appended to
      `active_losses` -> UW mask zeroed the disto term -> zero gradient.
      Verified (scratch/p12_verify.py, CPU): T1 backward through
      `recon_loss_diag` gives |g|sum=5.7e-2 over 16 head tensors (edge-only
      backward gives 0, as expected — edge term uses edge_probs); T2 UW mask
      mechanics: fixed active=[0,1,6] -> head grad 2.8e-2 nonzero, buggy
      active=[0,1] -> exactly 0. train.log corroboration: Logit Loss pinned at
      ~8.50 ~= 4*ln(8)=8.32 (uniform-prediction level) for all 40 epochs in
      both baseline runs (baseline_40char_nb, base_40ep — both
      normalize_losses=True + UW). No BCE term to add (disto CE is already the
      distance-supervision; BCE would double-supervise). Acceptance for the
      fix: next retrain (F-2) must show Logit Loss dropping below ~8.3.
- [x] **P1-3. Family-grouped validation split.** `held_out_split`
      (`training_protocol.py:7-14`) is a plain seeded permutation; homologs can
      cross train/val. Group by OMA family when constructing the split. (#16)
      DONE 2026-12-16: `held_out_split` gained a `group_ids` parameter (groups
      filled whole in seeded order; None = singleton; global RNG untouched) plus
      shared `load_oma_group_map` TSV loader. NOTE: the pre-existing working-tree
      wiring in `learn_monodecoder.py:872` passed `group_ids=` to a signature that
      did not accept it — EVERY training run crashed with TypeError at the split
      step until this fix. `scripts/alphabets/evaluate_alphabet_checkpoint.py`
      gained `--oma-group-map` so eval reproduces the group split. Regression
      tests in `tests/test_training_protocol.py` (group cohesion, determinism,
      overshoot bound, input validation). Accept: build an OMA group TSV for the
      training accessions and rerun with `--oma-group-map`.
- [x] **P1-4. Document h5 provenance.** `ft2_train_final.h5` predates current mk2
      semantics (1-D scalar edge_attr, no bond-type channels, window != +-2,
      backbone self-loop/edge_attr row mismatch 137 vs 68 — harmless only because
      the encoder consumes contactPoints exclusively). Record which converter built
      each dataset; rebuild if bond-type edge features are wanted. (#13, #14)
      DONE 2026-12-16: `docs/dataset_provenance.md` records converter + source
      for all 7 h5 files with verified fingerprints. ft2_train_final.h5 = legacy
      pdbgraph.py store_pyg over /mnt/data2/datasets/structs (2026-07-27;
      distance=15, add_prody=False, I0EY06 conversion-failed, 476 addH_ dup
      keys); exact build invocation not preserved (notebook lineage flagged as
      inference). ft2_train_half.h5 = seeded 50% subset (build_train_subset.py).
      structs_structalign_mk2.h5 = mk2; structalnfinal.h5 = legacy counterpart
      (same 45,853-key struct_align space). structs_training_mk2.h5 exists as
      TWO non-interchangeable builds (865 vs 857 features). Bond-type channels
      need an mk2 rebuild = retrain (857-feature prod encoders incompatible).
- [x] **P1-5. Fix or bypass legacy converter bugs.** `pdbgraph.py:599`
      (`window_rev = backbone.T`) and `:630-631` (`backbone_rev = csr(backbone)`);
      `learn_monodecoder.py:13,826` still uses it. Switch to mk2 or patch. (#15)
      DONE 2026-12-15: patched both lines in pdbgraph.py (window_rev = window.T;
      backbone_rev = csr(backbone_rev) using the dense reverse matrix). Verified
      with live PDB2PyG methods: window_rev now band+diagonal (was silently
      backbone.T == backbone_rev); backbone_rev distinct from forward. Neither
      rev feature is in any edge_types config -> zero behavior change for current
      consumers. Legacy converter still used by learn_monodecoder.py for
      aaindex/metadata only; mk2 migration out of scope.
- [x] **P1-6. Align eval metric with training edges.** Eval/ROC uses CA-CA <= 15 A
      from `data['coords']`; training uses CB-CB <= 8.0 A. Pick one definition and
      make eval report the trained quantity. (#19)
      DONE 2026-12-16 (verified already implemented): notebook cell 28 ground
      truth = the trained edge set itself (`edge_index_dict[('res','contactPoints',
      'res')]` -> dense n_res x n_res matrix), aligned with `edge_probs_np`;
      title updated to "True Contacts (training edges)". No ROC/contact eval
      exists in learn_monodecoder.py or scripts/alphabets (AA accuracy only), so
      there is no second path to align. Box was simply never ticked.
- [x] **P1-7. Positional encoding base.** `log(10)` -> `log(10000)`
      (`pdbgraphmk2.py:474-480`). Cheap A/B; rebuild positions feature if changed. (#18)
      DONE 2026-12-16 (parameterized, default preserved): mk2 `get_positional_encoding`
      gained `base` (default 10.0 = byte-identical to the historical formula, verified)
      and `PDB2PyG.__init__` gained `pe_base` (validated > 1.0) wired into
      `create_features`. A/B with base=10000 requires REBUILDING the positions
      feature into a new h5 (features are baked in); encoders + inference
      converters must share the base. Legacy pdbgraph.py/pdbgraph_polars.py
      untouched (out of mk2 scope). Actual A/B run still pending a rebuilt dataset.
- [x] **P1-8. plddt semantics.** `plddt = CA B-factor/100` (`mk2:1095`): confirm the
      training set is AF2-derived (then threshold 0.3 is fine); flag/exclude
      experimental structures if mixed in. (#18)
      DONE 2026-12-16: full TITLE scan of `/mnt/data2/datasets/structs`
      (source of ft2_train_final.h5, the half-set, and both structs_training_mk2
      builds): 20,090/20,090 are AlphaFold Monomer v2.0 predictions, zero
      experimental/crystal mixed in -> pLDDT-like CA B-factor/100 and the 0.3
      threshold are fine for the production training set (evidence in
      `docs/dataset_provenance.md`). Scope note: the struct_align reference set
      (45,853) was not scanned; it is not a training source.

## P2 — phylogenetic-signal levers (experiments)

- [ ] **P2-1. Conservation-aware AA loss.** BLOSUM-style soft targets or per-residue
      informativeness weighting; revisit label smoothing (0.1 floor dominates bs=8
      gradients and buries rare diagnostic residues). Measure: retention on the 25
      cohort families + TCS delta.
- [ ] **P2-2. Hard negative sampling for contacts.** Uniform random negatives are
      trivially separable; sample near-homolog negatives to force transferable
      contact rules into the code.
- [ ] **P2-3. Code-distinguishability objective.** Nothing in training rewards
      discrete codes separating homologs (only continuous z is trained; alphabet
      never decoded in-loop). Add a contrastive / family-aware term.
- [ ] **P2-4. Structure-only quantizer run.** AA identity is concatenated before
      quantization (`encoder.py:416`), so retention measures compression fidelity by
      design. Run one structure-only variant to quantify what structure alone
      contributes; temper retention claims meanwhile. (#8)
- [ ] **P2-5. Input features.** SS/burial are head-only (not inputs); no MSA/
      coevolution features. Larger effort — scope before committing.

## Follow-ups (parallel track)

- [ ] **F-1. Grid completion.** `ft2-grid-prod40` ETA ~19:45-20:15; watcher armed.
      Deliverable: ranked table from `grid_prod40/grid_results.json` — family-matched
      deltas vs constant AA baseline, per-combo paired counts, top-5 seeding list.
      Interim read: nothing beats AA yet; `+I` with maxiterate>=100 least harmful
      (dScore -6.20, 25/25 paired); maxiterate dead (m100=m400=m1000 identical).
- [ ] **F-2. Re-run notebook baseline after P0 fixes** to get clean val numbers and
      a corrected contact-supervision comparison.
- [x] **F-3. Skill updated.** `references/training-losses.md` corrected
      (use_xsatransformer/use_cnn_decoder claim) + new
      `references/code-review-findings.md` with all 19 verified findings. Done
      2026-12-15.

## Verified-good (no action)

STE correct; EMA codebook train-only, hard argmin at eval (no train/eval
divergence); self-loops filtered from loss edges; AA decoder has full sequence
attention; mk2 backbone_rev/window correct; **0/388 cohort accessions in the
20,089 training structures** — cohort is held out at accession level, retention
numbers are not training-structure memorization.