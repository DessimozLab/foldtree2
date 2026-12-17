---
type: reference
verified: 2026-12-17
confidence: high
---

# agent-config

Agent/tooling configuration in the FoldTree2 repo. See [[repo-layout]].

## AGENTS.md (repo root)

The operative agent instructions. Two sections:

1. **Knowledge vault** — `vault/` is durable working memory; search it first via `scripts/vault-search` before grep sweeps; new notes follow `vault/ref/vault-conventions.md`; reindex via `scripts/vault-search index`. See [[vault-as-working-memory]], [[vault-conventions]].
2. **CUDA execution** — the `foldtree2` conda env is CUDA-capable, but Codex's restricted sandbox may hide NVIDIA device nodes. Never conclude CUDA is unavailable without running checks *outside* the sandbox: source `/home/dmoi/miniforge3/etc/profile.d/conda.sh`, `conda activate foldtree2`, then `python -c "import torch; print(torch.cuda.is_available(), torch.cuda.device_count())"`. Multi-GPU Lightning: `--accelerator cuda --devices N --strategy ddp_find_unused_parameters_true`.

## Other config

- `.agents/`, `.codex/` — exist but are **empty** placeholder dirs (no skills/plugins/config committed).
- `.vscode/settings.json` — pins interpreter to `/home/dmoi/miniforge3/envs/foldtree2/bin/python`; conda as env/package manager.
- `.playwright-cli/` — browser-automation session logs (gitignored).
- Canonical env is the miniforge `foldtree2` conda env (`foldtree2.yml`); dev env `environment-dev.yml`; local `.venv/`, `.venv-mlflow/` are gitignored. See [[packaging-and-ci]].