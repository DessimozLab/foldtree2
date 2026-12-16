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
      **A/B REJECTED 2026-12-16 (user decision) — finding #18 closed won't-test.**
      Rationale: at d_model=256, base=10000 spreads the channel wavelengths over
      ~6 to ~61,000 residues, so most channels are near-constant across 100–1000
      residue chains (effective PE dimensionality shrinks); base=10 keeps all 128
      pairs inside the ~6–62 residue band, i.e. tuned to protein scale. The
      "standard Transformer ladder" argument is an NLP scale transfer with no
      evidence for structure encoders. Parameterization stays (default 10.0 is
      byte-identical); no dataset rebuild planned for this.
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
      **CODE COMPLETE 2026-12-16 — runs pending (GPU queue).** All three levers
      implemented as opt-in flags (defaults = legacy behavior, byte-identical):
      `--aa-soft-targets blosum` + `--aa-blosum-temperature` (default 3.0; soft
      targets = row-normalized exp(BLOSUM62/T), true AA keeps the plurality),
      `--aa-rarity-alpha` (default 0.0 off; per-residue CE weighted by
      (mean_freq/freq)^alpha — up-weights rare/diagnostic residues),
      `--aa-label-smoothing` (default 0.1 = current; ignored under soft targets).
      Files: `foldtree2/src/losses/blosum.py` (NCBI BLOSUM62 embedded verbatim —
      both conda envs ship incomplete Bio installs; AA_ORDER
      `ARNDCQEGHILKMFPSTWYV` = dataset one-hot column order), `losses.py`
      `aa_reconstruction_loss` (+soft_targets/+rarity_alpha, empty-batch guard),
      all 4 call sites in `learn_monodecoder.py`. Tests:
      `foldtree2/tests/test_aa_soft_targets.py` — 15/15 pass (legacy-equivalence,
      soft-CE/manual-weighted-mean formulas, Gibbs optimum, gradient flow,
      module validation/cache). A/B runs (vs F-2 config) deferred until GPU free.
      **Subset A/B screening DONE 2026-12-16** (500-struct ab500, 10 epochs,
      seed 0, vs ab500_baseline): p21 blosum best val AA 19.5% vs baseline
      25.1% — slower AA convergence (soft targets raise the CE floor; expected),
      no divergence; p22 hardneg 24.5% / p24 structonly 23.7% = parity with
      best final train AA (2.413/2.407 vs 2.440). **USER DECISION 2026-12-16:
      KEEP P2-1** — subset AA cost accepted as the retention bet; arbiter is
      retention/TCS on the 25-family cohort with a full-epoch encoder, not
      subset val AA. p22/p24 screening-parity; full-epoch promotion queue
      (p21+p22+p24) pending GPU free after F-2.
- [ ] **P2-2. Hard negative sampling for contacts.** Uniform random negatives are
      trivially separable; sample near-homolog negatives to force transferable
      contact rules into the code.
      **CODE COMPLETE 2026-12-16 — runs pending (GPU queue).** Implemented as
      sequence-band negatives: `--hard-negative-band N` (|i-j| <= N intra-graph
      non-contact pairs) + `--hard-negative-frac f` (replace round(f·n_pairs) of
      uniform pairs; never positives; both-directions force_undirected
      convention). Files: `losses.py` `sequence_band_negative_edges` +
      `mix_hard_negative_edges` (order-independent pair recovery), threaded
      through all 8 `recon_loss_diag*` call sites. Tests:
      `foldtree2/tests/test_hard_negative_sampling.py` — 15/15 pass. GPU smoke
      caught a real bug now fixed + regression-tested: pair-encoding base must
      be batch NODE count (was graph count+2 → collisions → OOB node indices →
      CUDA device-side assert on real batches; tiny synthetic batches hid it).
      Note: the review item says "near-homolog negatives"; the implemented lever
      is the sequence-local variant (trivially available). A true near-homolog
      variant (same OMA group, sequence-distant) is gated on the family map —
      see P2-3 (SHELVED 2026-12-16: family map landed but is unusable for this
      cohort; near-homolog negatives blocked by the same data reality).
- [ ] **P2-3. Code-distinguishability objective.** Nothing in training rewards
      discrete codes separating homologs (only continuous z is trained; alphabet
      never decoded in-loop). Add a contrastive / family-aware term.
      **SHELVED 2026-12-16 — mechanism built, data substrate can't support it.**
      The loss shipped (`38dde26`: `src/losses/code_family.py`, flag-gated +
      inert by default, 25/25 tests) but every grouping source fails for
      `ft2_train_half`: OMA May2026 map = 10.8% hit rate (8,925/10,044
      InvalidId — TrEMBL `A0A*` genuinely absent from the 2,983-genome server
      DB), leaving ~9 usable groups (18 structs); AFDB clusters cover 97.8% but
      the cohort is 100% cluster self-reps (diversity sampling) → zero
      same-group pairs by construction; `structfams/` overlap 1/220; 25 eval
      families overlap 0/3,034. Feasibility analyzer (`scripts/analyze_oma_groups.py`,
      `efae1d4`) on the real map: 0/136 random bs=8 batches contain a same-group
      pair → "NOT FEASIBLE at bs=8 with random batching; group-aware batching
      required." The pull term would never fire → running it is a vacuous
      experiment. User decision: forget the modification in this form. Code
      stays dormant on dev (zero cost, flag off); revisit only if a grouping
      source with real same-family co-occurrence exists, or with group-aware
      batching (which also changes semantics: identity clusters are similarity-
      based, not orthology-based like HOGs). Evidence:
      `runs/oma_groups/*.summary.json`, `runs/ab_logs/`.
- [ ] **P2-4. Structure-only quantizer run.** AA identity is concatenated before
      quantization (`encoder.py:416`), so retention measures compression fidelity by
      design. Run one structure-only variant to quantify what structure alone
      contributes; temper retention claims meanwhile. (#8)
      **CODE COMPLETE 2026-12-16 — run pending (GPU queue).**
      `--structure-only-quantizer` flag: encoder feeds zeros for the 20 AA
      channels into `head['out_dense']` before quantization (shapes/params/
      checkpoints unchanged — flag is inference-train compatible both ways).
      File: `foldtree2/src/models/encoder.py` (`structure_only_quantizer`
      init kwarg + forward branch). Tests:
      `foldtree2/tests/test_structure_only_quantizer.py` — 5/5 pass (shapes
      unchanged, AA reaches quantizer when OFF via forward-pre hook, quantizer
      input invariant to AA changes when ON, state_dict identical, default OFF).
- [ ] **P2-5. Input features.** SS/burial are head-only (not inputs); no MSA/
      coevolution features. Larger effort — scope before committing.
      **SCOPE NOTE 2026-12-16 — DEFERRED (larger effort, needs dataset rebuild).**
      Both candidate levers require REBUILDING the HDF5 datasets (~10k structs,
      hours of converter time) and re-validating every downstream consumer:
      (a) SS/burial as inputs — the heads already predict them; feeding them as
      inputs risks shortcut learning and changes the encoder input contract
      (in_channels), invalidating existing checkpoints; (b) MSA/coevolution
      features (PSSM via OMA/foldseek alignments) — significant data engineering
      (alignment storage per struct) with no in-repo precedent. Recommendation:
      keep deferred until P2-1..P2-4 experiment results say the input
      representation is the bottleneck; revisit with a dedicated rebuild branch.

## Follow-ups (parallel track)

- [x] **F-1. Grid completion.** DONE 2026-12-16: grid finished 2026-12-15 20:30
      (12/12 combos rc=0, 25/25 families paired, 0 undefined). Deliverable:
      `runs/optuna_alphabet/grid_prod40/RESULTS.md` — ranked table vs the
      knob-invariant AA baseline (v11, --localpair --maxiterate 1000, LG+G+I),
      per-family deltas for the best combo, top-5 seeding list
      (`grid_seeding.json`). Read confirmed: nothing beats AA (all mean dScore
      negative); `+I` least harmful (dScore -6.20 at maxiterate 100/400/1000,
      -6.40 at 0); maxiterate dead (m100=m400=m1000 identical); +G4 on top of
      +I hurts (-7.16).
- [x] **F-2. Re-run notebook baseline after P0 fixes** — DONE 2026-12-16.
      `runs/f2_40char_postfix/` completed 40/40 epochs (exit 0, no NaNs).
      Exact replica of `baseline_40char_nb` protocol (ft2_train_half.h5,
      40-char VQ, CNN seq decoder + XSA, UW, EMA, seed 0/val 7, 40 epochs,
      cuda:1) with ONE deliberate deviation: `normalize_losses: false` — the
      pre-fix loop never passed `normalize=` to `recon_loss_diag_with_regs`
      (P0-6), so baseline Edge/Logit numbers are RAW-scale (Logit pinned
      ~8.50 ~= 4*ln 8); false reproduces effective numerics for 1:1 trajectory
      comparison (rationale in config header). RESULTS: P1-2 ACCEPTANCE
      PASSED — Logit ~4.96-5.33 final vs baseline pinned 8.505 (accept < 8.3);
      edge 1.42 -> 0.9457 (baseline final 1.075); val AA best 67.80% @ep10
      (band 49-68%, final 57.5%); VQ ~0.062; best_val_loss 7.0075
      (f2_40char_postfix_best_encoder.pt + final checkpoint). CAVEAT:
      baseline_40char_nb numbers are CONTAMINATED — the P0-3 pre-fix notebook
      trained on the full struct_dat (signature: val_aa 0.79 < train_aa 0.96;
      val_acc 96.97% best @ep10 vs clean F-2 67.8%). F-2's held-out numbers
      are the reference now.
- [x] **F-3. Skill updated.** `references/training-losses.md` corrected
      (use_xsatransformer/use_cnn_decoder claim) + new
      `references/code-review-findings.md` with all 19 verified findings. Done
      2026-12-15.
- [ ] **F-4. mk1 -> mk2 migration.** IN PROGRESS 2026-12-16 (user-directed).
      Phase A DONE (`27bac12`): deleted dormant mk1-era scripts (learn_folding,
      scaling_experiment x2, ddp_training) + dead pdbgraph_polars.py; doc refs
      fixed. `learn_lightning.py` RETAINED pending doc decision — manuscript
      methods §6.1 + training.md + conda post-link + the optuna_phylo benchmark
      reference it as the "recommended trainer", though all current training
      runs via learn_monodecoder. Phase B prep DONE (`2c60149` + schema
      commit): (1) verified mk2 `StructureDataset` returns byte-identical
      hetero graphs to legacy on legacy-built h5 (15 node / 10 edge types, all
      tensors equal — an earlier "flat schema" read was a HeteroData.keys()
      artifact); (2) ported fork-safe `_ensure_worker_handle` to the mk2
      reader; (3) learn_monodecoder metadata decoupled — DEFAULT_DECODER_METADATA
      constant (model-side metadata is write-only, but CNN_geo_Decoder(**cfg)
      kwargs expansion still requires the key); (4) data schema now EMBEDDED in
      mk2-built h5 root attrs (union of node/edge types + dims, aaindex,
      pe_base, converter id — JSON) with a reader `.schema` property: declared
      for mk2 builds, inferred for legacy files (verified on ft2_train_half:
      res dim 857, 1-D scalar edge_attr per P1-4). P1-7 PE-base A/B CLOSED
      won't-test (`3fcaaef`): base=10000 degenerates most PE channels at
      protein scale. REMAINING: import flip (learn_monodecoder/makesubmat ->
      mk2) GATED until after the promotion gate (D1+D2 on F-2 + running-queue
      encoders) to keep comparability; Phase C dataset rebuild with mk2
      (bond-type channels) = next training generation, invalidating 857-dim
      encoders by design.

## D3 — decoder-side recovery of new mk2 signal (Tier 1 + Tier 2)

**STATUS (user decision 2026-12-16): Tier-1 (sidechain refinement) is
DEFERRED — last step, revisit only once everything else works (①② queue
results, Phase-C rebuild, Tier-2 outcomes). Code stays as-is (flag-gated,
off by default = dormant). Tier-2 (bond channels) is the priority D3 track.
Cost note from the CPU microbenchmark: the refiner is 19.9M params
(6x512 transformer, October-snapshot defaults) and ~4.2 s/batch fwd+bwd on
CPU vs ~14 ms for the bond head - if Tier-1 ever graduates past "last
step", shrinking model_dim/nlayers (~8x fewer params) or a config knob are
the first levers.**

Motivation: the empirical mk1<->mk2 converter diff showed mk2 carries new node
stores absent from mk1 (`chi` (N,8) sin/cos chi1-4, `sc_centroid` (N,4),
`cbcoords` (N,3), `q_true` (N,4)) plus 8 track scalars, and on the edge side
dropped the `('res','hbond','res')` type in favour of a bond-type one-hot block
inside a 12-channel edge_attr layout `[distance_or_weight, relation_onehot x5,
bond_type_onehot x6 = peptide/contact/pi_stacking/ionic/disulfide/hbond]`. No
new edge types. D3 asks whether VQ latents retain or can be trained to expose
this chemistry: Tier 1 = chi/CB recovery (new packing signal), Tier 2 = rare
bond-class recovery (disulfide/pi-stacking).

**Circularity check (pre-implementation, 2026-12-16):**
- Tier-1 CLEARED (true extraction): the encoder reads only `res.x` /
  `positions` / `fourier1dr+di` / `AA` (encoder.py :85, :370-382, :524-525) —
  never `chi`/`sc_centroid`/`cbcoords`/`q_true`. Recovering chi/CB from latents
  is genuine signal extraction; nothing upstream saw it.
- Tier-2 QUALIFIED (retention probe, not extraction): the encoder's XSA flavor
  consumes `edge_attr` with `edge_dim=inferred_edge_dim` (learn_monodecoder
  :1003-1012 — auto-adapts to the mk2 12-channel width, no config change
  needed), so on mk2-built data the bond one-hot channels ARE an encoder
  input. The bond head therefore measures whether VQ compression RETAINS bond
  chemistry, not whether it recovers unseen signal. Accepted as a retention
  probe; a `--structure-only-quantizer` ablation would isolate it further. On
  legacy-built h5 (1-D scalar edge_attr) the term idles with a warn-once.
- Tier 3 (track scalars) unchanged: probes only — tracks are encoder inputs in
  865 mode; `q_true` redundant with quat_geo/quat_angle losses.

**Implementation (flag-gated, 2026-12-16, dev):**
- Tier-1 `--sidechain-recovery` (+ `--sidechain-weight`): revives the dormant
  `SidechainRefiner` (src/models/sidechain_refiner.py, October snapshot was its
  only mention — never wired) on VQ latents. GT: chi from the mk2 `chi` store —
  mk2 fills absent torsions with (0,0), which are NOT observations, so the
  AA-type mask is extended with a zero-norm GT check; cb_dir GT =
  `R_true^T @ normalize(cbcoords - CA)` (CA->CB unit vector in the local
  frame; Gly masked via `cb_mask`, mk2 stores a pseudo-CB there). Removed the
  constructor's global side effects (`seed_everything(42)` + cudnn
  determinism/benchmark) so flag-on runs stay comparable to F-2 apart from the
  aux task; `predict_rotamers=False` (no rotamer GT in the dataset).
- Tier-2 `--bond-channel-recovery` (+ `--bond-channel-weight`): new
  `BondChannelHead` (src/models/bond_recovery.py) — pairwise MLP on
  `[z_src, z_dst, distance]` over contactPoints edges -> disulfide +
  pi_stacking logits; balanced BCE with per-batch auto `pos_weight` (capped
  at 50) for rare-event imbalance. Targets: mk2 edge_attr cols 10 (disulfide)
  / 8 (pi_stacking).
- Wiring (learn_monodecoder.py): logic lives in new importable
  `src/models/d3_recovery.py` (`build_d3_modules` / `compute_d3_recovery_losses`
  / `D3Metrics`) because the trainer script executes argparse at import time
  and is untestable directly. Aux params added to every optimizer branch
  (Muon aux group / AdamW / Lion); merge-point loss addition is grad-accum
  scaled; terms BYPASS uncertainty weighting by design (fixed-weight
  diagnostic aux, no UW slot expansion); per-epoch metrics printed +
  tensorboard (`Train/D3_*`). Validate/quick_validate intentionally NOT wired
  (model selection stays invariant). Flag-off = zero behaviour change: no
  module construction, zero tensors, no store access.
- Tests: `tests/test_d3_recovery.py` 8/8 on CPU (flag-off inertness, finite +
  differentiable losses, chi-mask slot semantics, warn-once on missing
  stores/legacy layout, balanced-loss positives, metrics accumulation). Full
  suite: 22 failed (pre-existing baseline) + 448 passed (+8 new), 2 skipped,
  1 xfailed.
- Scratch data: `scripts/d3_scratch_convert.py` -> `runs/d3_scratch_mk2/`
  (400 PDBs <=400KB, seed 20261215, I0EY06 excluded). DONE 2026-12-16:
  400/400 converted in 94s (h5 652MB; 37-641 residues, median 187.5).
  Rarity stats (`rarity_stats.json`): contact edges 717,034; disulfide
  234 positives (1:3072 edges, 12.75% of structures), pi_stacking 1,528
  (1:470, 61%), ionic 6,192 (1:116, 94%), hbond 133,772 (18.7%); chi
  zero-slot fraction 53.9% (~1.84 valid slots/residue — matches AA-type
  averages + PDB-resolution gaps; the extended mask handles them).
  peptide+contact rates sum to exactly 1.0 (mutually exclusive ✓).
- Data-semantics findings (CPU smoke, 2026-12-16): (1) mk2 builds
  contactPoints edge_attr via `to_undirected(coalesce=sum)`
  (pdbgraphmk2.py :1328) — the directed edge list merges pair-wise, so
  bond columns carry {0, 1, 2} (2.0 = both directions met the criterion;
  peptide/contact/pi/ionic/disulfide are symmetric by construction -> all
  positives 2.0; hbond is directional -> mixed 1.0/2.0) and col 0 is 2x
  the true distance (verified: max 15.999 = 2x8.0 cutoff). Tier-2 now
  binarizes targets with > 0.5 before BCE (unbinarized: pos_weight
  halved, positive-gradient scale wrong, counts double-reported);
  distance stays on the uniform coalesced scale (comment in code).
  (2) Unit fixtures had fabricated a (N,3,3) `coords` layout — real
  `coords` is (N,3) CA (mk2 :1177 `arr['ca']`) and `R_true` (N,3,3) is
  its own store; helper + fixtures corrected against the scratch h5.
  (3) Bonus Phase-C data point: the LEGACY pdbgraph reader reads the
  mk2-built h5 byte-identically (same 27 node types, res.x 857, same
  edge counts/positive totals) — reader compatibility confirmed
  empirically, not just assumed.
- Loss balancing decision: measured 1:3072 disulfide imbalance put the
  auto pos_weight (~3000/batch) against the original cap 50 -> positives
  only ~1.6% of edge gradient mass. Cap raised to 500 (positives ~14%,
  pi ~uncapped 1:470) in `bond_recovery.py` with the stats cited inline;
  focal loss deferred unless PR-AUC stays flat in the real run.

**Pre-GPU checklist:**
- [x] Rarity stats review — DONE (numbers above); cap 50 -> 500.
- [x] CHI_ATOMS vs MAX_CHI_BY_AA consistency — DONE: 20/20 slot counts
      match (3-letter converter table vs 1-letter refiner dict); locked in
      by `test_chi_slot_counts_match_converter` (drift guard).
- [x] CPU smoke — DONE 2026-12-16 (`runs/d3_smoke/`, 1 epoch, both flags
      on, device cpu): PASSED end-to-end, exit 0, no NaNs; D3 metric line
      `[disulfide: 228, stacking: 1366; 650302 edges]` matches an
      independent recount of the trainer's exact train split (val_seed 7)
      edge-for-edge. Two real bugs found+fixed en route (coords layout,
      coalesced targets — see data-semantics findings above). The smoke
      also exercised the LEGACY pdbgraph reader on the mk2-built h5
      (compatible, see findings). GPU smoke deferred until ①② finish
      (watcher armed) — cuda:1 free headroom too small to risk contention.
      Per the Tier-1 deferral above, the GPU smoke should run
      **Tier-2 only** (`--bond-channel-recovery`, sidechain flag off);
      Tier-1 wiring is already proven by the CPU smoke + unit tests.
- [ ] Possible follow-up (note only, user 2026-12-16 - NOT scheduled):
      Tier-2 channel expansion. The bond head is channel-generic
      (BOND_CHANNEL_COLS covers all six mk2 types); adding hbond (18.7% of
      contact edges - dense signal vs disulfide's 0.03%) and ionic (0.86%)
      would be wiring-only (~10 lines: channel-selection knob). peptide /
      contact excluded deliberately (sequence-adjacency-trivial / duplicate
      of the binary head). Decide after the 2-channel run: if disulfide/pi
      signal moves, expansion is free; if flat, dense hbond is the
      diagnostic (sparsity vs latent bottleneck). Requires Phase-C mk2
      data.
- [ ] Phase C note: these terms REQUIRE mk2-built data (legacy h5 lacks the
      stores -> terms idle). Phase C rebuild remains gated on ①② results.

## Verified-good (no action)

STE correct; EMA codebook train-only, hard argmin at eval (no train/eval
divergence); self-loops filtered from loss edges; AA decoder has full sequence
attention; mk2 backbone_rev/window correct; **0/388 cohort accessions in the
20,089 training structures** — cohort is held out at accession level, retention
numbers are not training-structure memorization.