---
type: insight
verified: 2026-12-17
confidence: high
---

# vault-as-working-memory

This vault is FoldTree2's durable working memory. Agents should consult it
BEFORE re-deriving project knowledge from the codebase, and update it AFTER
learning something durable. Rationale and loop below; usage rules live in
AGENTS.md at the repo root.

## Tooling

- **second-brain-mcp** (cloned at `.vault-tools/second-brain-mcp`, installed
  in `.vault-tools/sb-venv`): offline semantic search over this vault via a
  ChromaDB index. Read-only tools: `obsidian_overview`, `obsidian_search`,
  `obsidian_read`, `obsidian_backlinks`. CLI wrapper: `scripts/vault-search`.
- **obsidian-skills** (cloned at `.vault-tools/obsidian-skills`): reference
  syntax for Obsidian Flavored Markdown (wikilinks, callouts, properties,
  bases, canvas). Consult when writing complex notes.
- **serena** (cloned at `.vault-tools/serena`, optional): LSP-backed semantic
  code navigation/refactoring MCP server for large-codebase work. Complements
  this vault: the vault answers "what do we know / why", serena answers
  "where is this symbol / what references it".

## Why editorial, not archival

Store only durable, distilled knowledge: decisions with rationale, module
responsibilities, data formats, gotchas, current work threads. Do NOT dump
raw code, transcripts, or tool output into the vault — semantic search works
best on a small set of approved notes (see
`.vault-tools/second-brain-mcp/README.md`).

## Update loop (end of a session)

1. Identify 1–5 candidate facts/decisions learned this session that will
   still matter later.
2. Search the vault first (`scripts/vault-search "<query>"`) to avoid
   duplicates; prefer updating an existing note over creating a new one.
3. Write/refresh notes per [[vault-conventions]]; update `_index.md` if a new
   note changes navigation.
4. Re-index: `OBSIDIAN_INDEX_DIR=... second-brain-mcp index` (incremental).
5. Keep `_index.md` and `verified` dates honest — stale memory is worse than
   none.