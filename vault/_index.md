---
type: reference
verified: 2026-12-17
confidence: high
---

# _index

Navigation hub for the FoldTree2 vault (conventions: [[vault-conventions]]).

## projects/

- [[pipeline-overview]] — end-to-end structure-graph → tree pipeline.
- [[training-overview]] — monodecoder training entry points and configs.
- [[optuna-alphabet-search]] — alphabet/HPO search: objective, search
  space, stratified CATH+OMA eval cohort.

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

## insights/

- [[recent-work-threads]] — current work threads (updated daily).
- [[training-infra]] — GPU/dataloader infrastructure lessons.
- [[vault-as-working-memory]] — why/how this vault works.
- [[aa-decoder-width-150]] — width 100→150 single-variable verdict
  (mixed: total val loss −0.124 but AA branch worse).
- [[mk2-converter-ab]] — mk2 schema A/B: large win on identical
  structures/splits (best_val −1.24, aa_acc +3.1 pp); migration armed.
- [[pre-run-queue-results]] — queue verdicts + 3 failure root causes +
  recovery (lenient alphabet flag, k50_40ep, eval path fix).

## ref/

- [[repo-layout]], [[docs-map]], [[scripts-inventory]], [[configs-inventory]],
  [[experiment-artifacts]], [[packaging-and-ci]], [[testing]],
  [[agent-config]], [[vault-conventions]].