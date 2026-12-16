"""Extraction-only baseline TCS scoring source (v11 semantics).

remote_runner.scoring_functions() AST-parses cfg['baseline_score_source'] and
exec()s ONLY the four top-level FunctionDefs below; module-level code never
executes. The functions are copied verbatim from PURE_BASELINE in
foldtree2/tests/test_curnagl_tcs.py (the executable v11 golden spec: scores
{5, 20, 8} and {3, 16, 4}).

Do NOT import this module. Do NOT point baseline_score_source at
foldtree2/src/trees/treescore.py: its sum_rootscore returns a bare int, while
the v11 protocol (scripts/curnagl/curnagl_tcs.py:58) unpacks
(root_score, root_score_nr).
"""

raise RuntimeError('Extraction-only source: this module must never be imported')


def frac_score(v): return v + 1


def getTaxOverlap(node, treelen=None, scorefun=frac_score):
    if node.is_leaf():
        node.add_feature('score', 0)
        return node.lineage
    sets = [getTaxOverlap(c) for c in node.children]
    node.add_feature('lineage', set.intersection(*sets))
    node.add_feature('score', len(node.lineage) + sum(c.score for c in node.children))
    return node.lineage


def getTaxOverlap_root(node, clades=None):
    if node.is_root():
        universal = set.intersection(*(l.lineage for l in node))
        clades = {x: int(x not in universal) for l in node for x in l.lineage}
        previous = previous_nr = 0
    else:
        previous, previous_nr = node.up.root_score, node.up.root_score_nr
    node.add_feature('root_score', previous + len(node.lineage))
    node.add_feature('root_score_nr', previous_nr + sum(clades[x] for x in node.lineage))
    for child in node.children: getTaxOverlap_root(child, clades)


def sum_rootscore(node):
    return sum(l.root_score for l in node), sum(l.root_score_nr for l in node)