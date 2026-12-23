---
type: insight
verified: 2026-12-20
confidence: high
---

# tmscore-not-evolutionary-distance

User directive (2026-12-20): **TM-score is not a great evolutionary
distance** and should not carry the evolutionary-resolution benchmark.
The benchmark does not necessarily need a structural-similarity score at
all — use pLDDT-weighted identity, contact-map overlap, or whatever
metric is most convenient and best supported for the cohort.

Applied in `foldtree2_evolutionary_resolution_experiments.md` (repo
root): E2 now treats a structural-similarity metric as optional and
explicitly demotes TM-score; token identity is the primary structural
signal. The new E5 section ties compiled submat properties
(coverage, stationary frequencies, exchangeability spectrum, knob r) to
paired TCS and gain, per [[optuna-alphabet-search]] and
[[tcs-noise-and-deltas]].