---
type: reference
verified: 2026-12-18
confidence: high
---

# _index

Navigation hub for the FoldTree2 vault (conventions: [[vault-conventions]]).

## projects/

- [[pipeline-overview]] — end-to-end structure-graph → tree pipeline.
- [[training-overview]] — monodecoder training entry points and configs.
- [[optuna-alphabet-search]] — alphabet/HPO search: objective, search
  space, stratified CATH+OMA eval cohort.
- [[tcs-dialin-optuna]] — TCS-maximizing study: seeded TPE on the 480-fam
  OMA cohort, K × MI-weight evidence space, watcher-gated launch.

## knowledge/

- [[dataset-formats]], [[datasets-inventory]] — h5/fasta layouts, dataset
  locations.
- [[model-bundles]] — bundle contents and loading.
- [[cli-foldtree2-treebuilder]], [[cli-mafft-wrappers]], [[cli-makesubmat]]
  — CLI wrappers.
- [[bundled-executables]], [[train-script-families]] — binaries, training
  script map.
- [[tcs-noise-and-deltas]] — TCS delta methodology, noise floor, baseline
  and row-layout gotchas.
- [[vq-anti-collapse-options]] — VQ init/reset/anneal/cosine knobs (all
  opt-in, defaults historical) + per-epoch usage diagnostics.
- [[transformer-geometry-distogram-head]] — distogram supervision decoupled
  from the contact head; flag-gated outputs/losses in the geometry trainer.
- [[transformer-geometry-burial-torsion-heads]] — burial-class and CA
  torsion (bins + angle regression) heads on the transformer geometry output.
- [[transformer-geometry-cnn-aa-head]] — CNN-based amino-acid head on the
  transformer geometry output; also feeds SE3 AA-identity conditioning.

## insights/

- [[recent-work-threads]] — current work threads (updated daily).
- [[training-infra]] — GPU/dataloader infrastructure lessons.
- [[vault-as-working-memory]] — why/how this vault works.
- [[aa-decoder-width-150]] — width 100→150 single-variable verdict
  (mixed: total val loss −0.124 but AA branch worse).
- [[aa-decoder-cnn-vs-transformer]] — local CNN AA decoder beats global
  transformer AA (+7.6 pp single-variable ablation); AA decoder type is the
  dominant lever, not the contact mechanism.
- [[mk2-converter-ab]] — mk2 schema A/B: large win on identical
  structures/splits (best_val −1.24, aa_acc +3.1 pp); migration armed.
- [[pre-run-queue-results]] — queue verdicts + 3 failure root causes +
  recovery (lenient alphabet flag, k50_40ep, eval path fix).
- [[tmscore-not-evolutionary-distance]] — user directive: TM-score demoted
  as evolutionary-distance proxy; pLDDT-weighted/contact metrics preferred.
- [[monodecoder-training-loop-gotchas]] — HeteroData `in` is never node-type
  membership (max-residues silently no-opped); ~45 CPU↔GPU syncs/step fixed
  (+43% it/s); long-protein L² attention OOM and the length-cap fix.
- [[tcs-submat-pattern-survey]] — join of existing TCS runs × compiled
  submats: alphabet size dominates, seed variance > knob effects, matrix r
  uninformative, protocol spread ≥ knob spread; spectral deep-dive: true
  model is π-weighted GTR, spectra track K but don't predict TCS within K.

## ref/

- [[repo-layout]], [[docs-map]], [[scripts-inventory]], [[configs-inventory]],
  [[experiment-artifacts]], [[packaging-and-ci]], [[testing]],
  [[agent-config]], [[vault-conventions]].