#!/usr/bin/env python3
"""Decompose the B-arm confound on a case-study family: matrix vs rate-het.

Bulk-B context: b1_lg ran LG+G+I on the AA alignment while b2-b4 ran BARE
MULTI20_GTR{custom matrix} (no +G, no +I). So a b1-vs-b2 delta mixes the
substitution-matrix effect with the presence/absence of rate heterogeneity.

New arms (same relabeled alignment, same KNOBS, identical score_combo chain):
  b5_lg_bare   LG                    -> rate-het effect under LG
  b6_sharp_gi  GTR{sharp}+G+I        -> sharp matrix WITH rate heterogeneity
  b7_flat_gi   GTR{flat}+G+I         -> flat matrix WITH rate heterogeneity

Reference scores for 1058813 (bulk): b1_lg 49, b2_gtr_sharp 67, b3_gtr_flat 67,
b4_gtr_uniform 65, A/v0_orig (code, MULTI40_GTR+I) 64.
Idempotent: score_combo returns cached score.json when present.
"""
import shutil
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / 'scripts'))
sys.path.insert(0, str(REPO / 'scripts' / 'optuna_alphabet'))
import matrix_sharpening_test as m  # noqa: E402

OUT = REPO / 'runs/matrix_sharpening_test'


def relabel(src: Path) -> str:
    """AA -> MULTI_ORDER states, mirroring run_b_combo exactly."""
    lines = []
    for line in src.read_text().splitlines():
        if line.startswith('>'):
            lines.append(line)
        else:
            lines.append(''.join(m.AA_TO_MULTI.get(ch, '-') for ch in line.strip()))
    return '\n'.join(lines) + '\n'


def main():
    import argparse
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--family', default='1058813')
    ap.add_argument('--arms', default='b5_lg_bare,b6_sharp_gi,b7_flat_gi')
    args = ap.parse_args()
    family = args.family
    wanted = [a.strip() for a in args.arms.split(',') if a.strip()]

    plan = m.load_plan()
    entry = plan['families'][family]
    print(f'family {family}: dataset={entry.get("dataset")} '
          f'labels={len(entry["labels"])} lineages={len(entry["lineages"])}',
          flush=True)
    src_aa = m.GRID / 'aa_baseline' / 'families' / family / 'AA' / 'alignment.fasta'
    relabeled_text = relabel(src_aa)

    arms = {
        'b5_lg_bare': ('LG', src_aa),
        'b6_sharp_gi': (f"MULTI20_GTR{{{OUT / 'oracle_matrices' / 'gtr_sharp.txt'}}}+G+I", None),
        'b7_flat_gi': (f"MULTI20_GTR{{{OUT / 'oracle_matrices' / 'gtr_flat.txt'}}}+G+I", None),
    }
    for arm in wanted:
        model, aln_src = arms[arm]
        dest = OUT / 'results' / 'B' / arm / family
        dest.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src_aa, dest / 'aa_alignment.fasta')  # provenance
        if aln_src is not None:
            shutil.copy2(aln_src, dest / 'alignment.fasta')
        else:
            (dest / 'alignment.fasta').write_text(relabeled_text)
        res = m.score_combo(dest, entry, model, plan, m.KNOBS,
                            {'combo': arm, 'family': family, 'mode': 'B'})
        print(f"{arm}: score={res['score']} root={res['root_score']} "
              f"nr={res['root_score_nr']} clipped={res['negative_branches_clipped']} "
              f"model={res['model']}", flush=True)


if __name__ == '__main__':
    main()
