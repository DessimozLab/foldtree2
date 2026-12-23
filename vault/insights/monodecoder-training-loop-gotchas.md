---
type: insight
verified: 2026-12-20
confidence: high
---

# monodecoder-training-loop-gotchas

Three gotchas found while queueing [[train-script-families]] monodecoder runs (contact/AA via CNN, geometry via `Transformer_Geometry_Decoder`); all fixed in `foldtree2/learn_monodecoder.py` on 2026-12-20.

## 1. `'X' in HeteroData` is always False — the max-residues filter silently no-opped

PyG `HeteroData.__contains__` does **not** check node types: `'res' in sample` returned `False` even when `sample['res'].x.shape == (1034, 865)`. The `--max-residues` filter used that test, fell back to `n_res = 0`, and kept **20090/20090** structures — the cap never applied. Consequence: batches padded to the longest protein (mk2 max 2485 residues; median 204, p99 1117 — see [[datasets-inventory]]), and the L² attention (`B×H×L_max²` per transformer layer, two transformers) OOM'd 24 GB GPUs at identical batch 1306 across three runs.

- Fix: count residues from h5 shapes (`node/{bondangles,coords,AA}/x.shape[0]`, seconds instead of ~9 min of per-graph building), graph-build fallback uses `'res' in sample.node_types`.
- Verified: cap 1024 keeps 19736/20090 (drops 1.76%), train split 17762, 3553 steps/epoch at bs 5.
- Rule: node-type membership on PyG data is `name in data.node_types`, never `name in data`.

## 2. ~45 CPU↔GPU syncs per step serialized the pipeline

Two per-step patterns drained the CUDA stream every batch, so the GPU idled while the CPU did bookkeeping (sawtooth util):

- NaN guard loop: `torch.isnan(x).any()` inside a Python `if` per node type (~15 types × 2) → ~30 implicit `.item()` syncs. Fixed: run the guard on **CPU before `data.to(device)`** (dataset NaNs are data-borne; CPU isnan is ~µs, sync-free).
- Loss accumulation: `total += float(loss.item())` ×12 → the first `.item()` blocked until the whole backward finished. Fixed: accumulate **detached GPU scalars** (all loss vars are always 0-dim device tensors — they init to `torch.tensor(0.0, device=device)`), itemize once at epoch end.

Measured (bs 5 × accum 4, GPU 1): windowed rate **1.31–1.36 → 1.91 it/s (+43%)**; GPU util mean **~20% (single pre-fix sample) → 71%** (60 s @ 4 Hz; p10 42%, max 95%). The gain conflates the sync fix with the cap (less padding waste); both changes are individually justified. `validate()` keeps its per-sample `.item()` (once per epoch, not a hot path). Dataloader was ruled out as the bottleneck: `StructureDataset.__getitem__` ≈ 77 ms → 4 workers supply ~52 items/s vs ~6.5 needed.

## 3. Related fixes same day

- Bare `--device cuda` (auto) crashed `torch.cuda.set_device` (needs an index) — now resolved to `torch.cuda.current_device()`.
- The `geometry_transformer` config block had been commented out in a bulk commit; re-enabled behind `--use-geometry-transformer` (default on) with its `hidden_size` scope bug fixed. Note: hidden must be divisible by `nheads=10` (default 150 ✓).
- GPU 1 on this workstation is shared (a co-tenant holds ~3.5–4 GB); budget ~19 GB usable. See [[training-infra]].