import itertools
import shutil

import numpy as np
import pytest

from scripts.benchmarks.masked_leaf_prediction import (
    candidate_alignment, fit_reference_topology, probabilities, reference_tree,
    select_masks, shared_mask_coordinates, site_probabilities, verify_site_likelihoods,
)
from scripts.benchmark_common import digest, write_fasta


def test_sparse_masks_preserve_other_leaves_and_are_reproducible():
    records = {'a': 'ACGTAC', 'b': 'ACGTAC', 'c': 'ACGTAC',
               'd': 'ACGTAC', 'e': 'ACGTAC', 'f': '------'}
    masked, targets = select_masks(records, list('ACGT'), .5, 42)
    assert (masked, targets) == select_masks(records, list('ACGT'), .5, 42)
    assert len(targets) == 3
    assert len({target['position'] for target in targets}) == 3
    for target in targets:
        assert masked[target['leaf']][target['position']] == '?'
        assert records[target['leaf']][target['position']] == target['truth']
        assert target['other_observed'] == 4
    expanded = candidate_alignment(masked, targets, list('ACGT'))
    for index, target in enumerate(targets):
        assert expanded[target['leaf']][index * 4:index * 4 + 4] == 'ACGT'
        for leaf in records:
            if leaf != target['leaf']:
                assert expanded[leaf][index * 4:index * 4 + 4] == records[leaf][target['position']] * 4
    with pytest.raises(ValueError, match='at least five'):
        select_masks({'a': 'A', 'b': 'A'}, list('ACGT'), .5, 1)


def test_probabilities_are_normalized_and_reject_bad_output():
    targets = [{'position': 0}]
    np.testing.assert_allclose(probabilities([-1001, -1000], targets, ['0', '1']),
                               [[1 / (1 + np.e), np.e / (1 + np.e)]])
    with pytest.raises(ValueError, match='Incomplete or nonfinite'):
        probabilities([0, np.nan], targets, ['0', '1'])


def test_shared_masks_match_leaf_sites_and_exclude_missing_states():
    first = {leaf: 'ACG' for leaf in 'abcdef'}
    second = {leaf: '012' for leaf in 'abcdef'}
    second['a'] = '-12'
    second['b'] = '0?2'
    second['c'] = '0?2'
    alignments = {'AA': first, 'FT2': second}
    supports = {'AA': list('ACG'), 'FT2': list('012')}
    coordinates = shared_mask_coordinates(alignments, supports, 1, 42)
    assert coordinates == shared_mask_coordinates(dict(reversed(list(alignments.items()))), supports, 1, 42)
    assert {position for _, position in coordinates} == {0, 2}
    assert ('a', 0) not in coordinates
    for name in alignments:
        masked, targets = select_masks(alignments[name], supports[name], 1, 42, coordinates)
        assert [(row['leaf'], row['position']) for row in targets] == coordinates
        assert all(masked[leaf][position] == '?' for leaf, position in coordinates)
    with pytest.raises(ValueError, match='identical taxa'):
        shared_mask_coordinates({'AA': first, 'FT2': {'different': '012'}}, supports, .1, 42)
    with pytest.raises(ValueError, match='Mask coordinates'):
        select_masks(first, supports['AA'], .1, 42, [('a', 0), ('b', 0)])


def test_reference_tree_relabels_accessions_and_rejects_mismatched_taxa(tmp_path):
    tree = tmp_path / 'original.nwk'
    tree.write_text('((a|x:0.1,b|x:0.2):0.3,(c|x:0.4,d|x:0.5):0.6,e|x:0.7);\n')
    family = {'family': 'test', 'reference_tree': str(tree),
              'inputs': {str(tree): digest(tree)},
              'taxa': [{'label': f'{x}|x', 'accession': x} for x in 'abcde']}
    output = tmp_path / 'reference.nwk'
    reference_tree(family, {name: '?' for name in 'abcde'}, output)
    from ete3 import Tree
    assert set(Tree(str(output), format=1).get_leaf_names()) == set('abcde')
    with pytest.raises(ValueError, match='Alignment taxa'):
        reference_tree(family, {'missing': '?'}, output)


@pytest.mark.skipif(shutil.which('raxml-ng') is None, reason='RAxML-NG not installed')
def test_fit_reference_topology_uses_masked_alignment_without_search(tmp_path):
    from ete3 import Tree
    tree = tmp_path / 'reference.nwk'
    tree.write_text('((A:0.1,B:0.2):0.3,(C:0.4,D:0.5):0.6,E:0.7);\n')
    rng = np.random.default_rng(42)
    records = {leaf: ''.join(rng.choice(list('ACGT'), size=200)) for leaf in 'ABCDE'}
    records['A'] = '?' + records['A'][1:]
    alignment = tmp_path / 'masked.fasta'
    write_fasta(alignment, records)
    fitted, model = fit_reference_topology(alignment, tree, 'JC', tmp_path / 'fit', 1, 42)
    assert model.is_file()
    assert Tree(str(tree), format=1).robinson_foulds(Tree(str(fitted), format=1), unrooted_trees=True)[0] == 0
    command = (tmp_path / 'fit.command.log').read_text()
    assert '"--evaluate"' in command and '"--search"' not in command


def test_fit_reference_topology_rejects_changed_topology(tmp_path, monkeypatch):
    tree = tmp_path / 'reference.nwk'
    tree.write_text('((A:0.1,B:0.2):0.3,(C:0.4,D:0.5):0.6,E:0.7);\n')
    prefix = tmp_path / 'fit'
    def fake_run(command, log):
        (tmp_path / 'fit.raxml.bestTree').write_text('((A:0.1,C:0.2):0.3,(B:0.4,D:0.5):0.6,E:0.7);\n')
    monkeypatch.setattr('scripts.benchmarks.masked_leaf_prediction.run', fake_run)
    with pytest.raises(ValueError, match='changed the reference topology'):
        fit_reference_topology(tmp_path / 'masked.fasta', tree, 'JC', prefix, 1, 42)


@pytest.mark.skipif(shutil.which('raxml-ng') is None, reason='RAxML-NG not installed')
def test_raxml_masked_leaf_probabilities_match_exact_jc_enumeration(tmp_path):
    states = list('ACGT')
    records = {'A': '?', 'B': 'A', 'C': 'G', 'D': 'T', 'E': 'C'}
    tree = tmp_path / 'tree.nwk'
    tree.write_text('((A:0.1,B:0.2):0.3,(C:0.4,D:0.5):0.6,E:0.7);\n')
    model = tmp_path / 'fitted.model'
    model.write_text('JC, noname = 1-1\n')
    target = [{'leaf': 'A', 'position': 0}]
    observed = site_probabilities(records, target, states, tree, model, tmp_path, 1)[0]
    masked_path = tmp_path / 'masked.fasta'
    write_fasta(masked_path, records)
    verify_site_likelihoods(masked_path, target, states, tree, model, tmp_path, 1)

    def transition(a, b, t):
        decay = np.exp(-4 * t / 3)
        return .25 + (.75 if a == b else -.25) * decay

    expected = []
    for candidate in states:
        likelihood = 0.0
        for root, left, right in itertools.product(states, repeat=3):
            likelihood += .25 * transition(root, left, .3) * transition(root, right, .6) * (
                transition(root, 'C', .7) * transition(left, candidate, .1)
                * transition(left, 'A', .2) * transition(right, 'G', .4)
                * transition(right, 'T', .5))
        expected.append(likelihood)
    expected = np.array(expected) / sum(expected)
    np.testing.assert_allclose(observed, expected, rtol=1e-8, atol=1e-10)
