---
type: reference
verified: 2026-12-17
confidence: high
---

# vault-conventions

How to write and edit notes in this vault. The vault is FoldTree2's working
memory for AI agents (and humans); it is indexed semantically by
`second-brain-mcp` (see [[vault-as-working-memory]]).

## Structure

- `projects/` — project-level overviews (type: `project`): the pipeline, training.
- `knowledge/` — atomic facts about the codebase, data, and tooling (type: `knowledge`).
- `insights/` — distilled conclusions, conventions, and current-work threads (type: `insight`).
- `ref/` — inventories and maps: file listings, docs maps, packaging notes (type: `reference`).
- `_index.md` — the navigation hub; keep it under ~10 KB; update it when adding notes.

## Note rules

1. One filename = one atomic statement/topic. Filename is kebab-case; the H1
   title must match the filename (minus `.md`).
2. YAML frontmatter is required: `type`, `verified` (ISO date of last
   verification against the code), `confidence` (high/medium/low).
3. Bodies stay short (300–1500 chars per `##` section; the indexer chunks on
   headers). Cite repo-relative paths instead of pasting code.
4. Cross-link with wikilinks `[[Note-File-Name]]` (no `.md`). Links resolve by
   filename, so filenames must be unique across the vault.
5. When a fact changes, update the note and bump `verified`. If a note is
   replaced rather than updated, set `superseded_by: "[[new-note]]"` on the old
   one and add a "Replaces [[old-note]]" line to the new one.
6. Never store secrets, model weights, or dataset contents. Pointers and
   summaries only.

## Style

Obsidian Flavored Markdown: wikilinks, callouts (`> [!warning]`), and tags are
supported. The official skill reference lives in
`.vault-tools/obsidian-skills/plugins/obsidian/skills/obsidian-markdown/`.