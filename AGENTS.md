# Project Agent Instructions

## Knowledge vault — consult it before searching the codebase

This repo has a durable, semantically searchable knowledge vault at `vault/`
(an Obsidian-flavored Markdown vault). It is FoldTree2's working memory:
pipeline architecture, training approaches, dataset formats, repo layout,
packaging/CI notes, docs maps, and current work threads.

**Priority order for getting oriented:**

1. **Search the vault first** — never start with repeated `grep`/`find`/`rg`
   sweeps or by listing/reading whole directories "to understand the project":

   ```bash
   scripts/vault-search "how are structural tokens encoded"
   scripts/vault-search "where is the conda recipe" --type reference
   ```

   Other subcommands: `index` (incremental reindex), `rebuild`, `stats`.
2. **Use vault notes as a map, not a substitute.** Notes cite repo-relative
   paths; read only the specific files you need. Never paste large file
   contents or directory dumps into context when a vault note already
   summarizes them.
3. **Delegate broad exploration to subagents.** Give each subagent the
   relevant vault notes as starting context instead of having it rediscover
   the layout.
4. **Fall back to CLI tools only when** the vault has no relevant note, the
   note's `verified` date is stale, or you need exact-string/symbol lookup
   that semantic search is bad at. For symbol-level navigation, the Serena
   MCP server is registered in this DSH profile (`mcp__serena__*` tools;
   installed at `.vault-tools/serena-venv`, activated on this repo).

**Trust but verify:** if a vault note contradicts what you see in the code,
the code wins — fix the note (bump its `verified` date) as part of your task.

### Keeping the vault current (end-of-session update loop)

When a session produces durable knowledge (a decision with rationale, a
module's responsibility, a data format, a gotcha, a new work thread):

1. Search the vault first to avoid duplicates; prefer updating an existing
   note over creating a new one.
2. Write/refresh notes following `vault/ref/vault-conventions.md` (atomic,
   frontmatter `type`/`verified`/`confidence`, wikilinks, paths not code
   dumps). Folders: `projects/`, `knowledge/`, `insights/`, `ref/`.
3. Update `vault/_index.md` if navigation changed.
4. Reindex: `scripts/vault-search index`.

Do **not** archive raw transcripts, tool output, or code into the vault —
it is editorial memory, not a log. See `vault/insights/vault-as-working-memory.md`.

### Vault tooling (gitignored, re-clonable)

- `vault/` itself **is** committed — treat it as part of the repo.
- Tooling lives in `.vault-tools/` (not committed):

  ```bash
  mkdir -p .vault-tools && cd .vault-tools
  git clone --depth 1 https://github.com/obsidianmd/obsidian-skills.git
  git clone --depth 1 https://github.com/noesskeetit/second-brain-mcp.git
  UV_CACHE_DIR=$PWD/.uv-cache uv venv sb-venv
  UV_CACHE_DIR=$PWD/.uv-cache uv pip install -p sb-venv/bin/python ./second-brain-mcp
  ```

- `scripts/vault-search` wraps the CLI with `OBSIDIAN_VAULT`/`OBSIDIAN_INDEX_DIR`
  preset. The semantic index (`.second-brain-index/`) is regenerable — delete
  and `rebuild` if corrupted. First search downloads the bge-m3 embedder
  (~2.3 GB); set `OBSIDIAN_EMBED_MODEL` for a smaller one if needed.
- Optional MCP registration for MCP-capable clients (read-only tools:
  `obsidian_overview`, `obsidian_search`, `obsidian_read`, `obsidian_backlinks`):

  ```bash
  claude mcp add -s project second-brain \
    -e OBSIDIAN_VAULT="$PWD/vault" -e OBSIDIAN_INDEX_DIR="$PWD/.second-brain-index" \
    -- "$PWD/.vault-tools/sb-venv/bin/second-brain-mcp" serve
  ```

## CUDA execution

The `foldtree2` conda environment is CUDA-capable, but Codex's restricted command sandbox may hide the NVIDIA device nodes. Before concluding that CUDA is unavailable, run GPU training and CUDA checks outside the restricted sandbox. Use:

```bash
source /home/dmoi/miniforge3/etc/profile.d/conda.sh
conda activate foldtree2
python -c "import torch; print(torch.cuda.is_available(), torch.cuda.device_count())"
```

For multi-GPU Lightning runs, use the CUDA accelerator with the requested device count and DDP strategy, for example `--accelerator cuda --devices 2 --strategy ddp_find_unused_parameters_true`.