#!/usr/bin/env python3
"""Predict sparse held-out leaf states using a tree and model fitted after masking."""
from __future__ import annotations

import os as _bootstrap_os, sys as _bootstrap_sys
_bootstrap_root = _bootstrap_os.path.dirname(_bootstrap_os.path.dirname(_bootstrap_os.path.dirname(_bootstrap_os.path.abspath(__file__))))
if _bootstrap_root not in _bootstrap_sys.path:
    _bootstrap_sys.path.insert(0, _bootstrap_root)

import argparse
import csv
import hashlib
import json
from pathlib import Path
import re

import numpy as np
from ete3 import Tree

from scripts.benchmark_common import (
    ROOT, begin_stage, complete_stage, digest, infer_ml, read_fasta, run,
    tool_version, write_fasta, write_json,
)
from scripts.benchmarks.benchmark_cohort import DEFAULT_COHORT, load, resolve_path, verify_stage
from scripts.benchmarks.phylogenetic_information_gain import parse_raxml_sitelh

REPRESENTATIONS = ['AA', '3Di', 'FT2_10', 'FT2_20', 'FT2_30', 'FT2_40', 'FT2_50']
GAIN_ROOTS = {
    'core': ROOT / 'runs/local_benchmarks/oma_joint_comparison_20261001',
    'ten': ROOT / 'runs/local_benchmarks/missing_alphabet_analysis_20261001/joint_comparison',
    'fifty': ROOT / 'runs/local_benchmarks/accepted50_20261006/joint_comparison',
}
EXPERIMENT_ROOT = ROOT / 'runs/local_benchmarks/notebook_frobenius_20260930/experiments'
NATIVE = 'native_tree_native_alignment'
CONTROLLED = 'FoldMason_common_columns_OMA_AA_topology'


def select_masks(records, states, fraction, seed, coordinates=None):
    """Mask at most one observed leaf per eligible column."""
    if not 0 < fraction <= 1:
        raise ValueError('Mask fraction must be in (0, 1]')
    if len(set(states)) != len(states) or not states:
        raise ValueError('States must be nonempty and unique')
    if not records or len({len(seq) for seq in records.values()}) != 1:
        raise ValueError('Alignment must contain equal-length sequences')
    valid = set(states)
    if '?' in valid or '-' in valid:
        raise ValueError('Missing symbols cannot be states')
    leaves = sorted(records)
    candidates = []
    for column in range(len(records[leaves[0]])):
        observed = [leaf for leaf in leaves if records[leaf][column] in valid]
        if len(observed) >= 5:
            candidates.append((column, observed))
    if not candidates:
        raise ValueError('No columns with at least five observed leaves')
    if coordinates is None:
        rng = np.random.default_rng(seed)
        count = max(1, int(round(len(candidates) * fraction)))
        selected = sorted(rng.choice(len(candidates), size=count, replace=False))
        coordinates = [(str(rng.choice(candidates[index][1])), candidates[index][0]) for index in selected]
    eligible = dict(candidates)
    if (not coordinates or len({position for _, position in coordinates}) != len(coordinates)
            or any(leaf not in eligible.get(position, []) for leaf, position in coordinates)):
        raise ValueError('Mask coordinates must select one observed leaf per eligible column')
    targets = []
    masked = {leaf: list(seq) for leaf, seq in records.items()}
    for leaf, column in coordinates:
        observed = eligible[column]
        truth = records[leaf][column]
        peers = [records[other][column] for other in observed if other != leaf]
        counts = np.array([peers.count(state) for state in states])
        baseline = states[int(np.argmax(counts))]
        masked[leaf][column] = '?'
        targets.append({'leaf': leaf, 'position': column, 'truth': truth,
                        'majority_prediction': baseline, 'other_observed': len(peers)})
    return {leaf: ''.join(seq) for leaf, seq in masked.items()}, targets


def shared_mask_coordinates(alignments, supports, fraction, seed):
    """Choose one set of leaf/column coordinates observable in every alphabet."""
    if not alignments or set(alignments) != set(supports):
        raise ValueError('Matched masks require alignments and supports for the same representations')
    first = next(iter(alignments.values()))
    leaves = sorted(first)
    if (not leaves or any(set(records) != set(leaves) for records in alignments.values())
            or len({len(seq) for records in alignments.values() for seq in records.values()}) != 1):
        raise ValueError('Matched alignments must have identical taxa and column counts')
    for states in supports.values():
        if not states or len(set(states)) != len(states) or set(states) & {'?', '-'}:
            raise ValueError('Invalid matched alphabet states')
    common = {leaf: ''.join(
        '0' if all(records[leaf][position] in supports[name] for name, records in alignments.items()) else '-'
        for position in range(len(first[leaf]))) for leaf in leaves}
    _, targets = select_masks(common, ['0'], fraction, seed)
    return [(target['leaf'], target['position']) for target in targets]


def candidate_alignment(masked, targets, states):
    """Place every candidate at a separate site; no other held-out truth is used."""
    leaves = sorted(masked)
    expanded = {leaf: [] for leaf in leaves}
    for target in targets:
        position, target_leaf = target['position'], target['leaf']
        if masked[target_leaf][position] != '?':
            raise ValueError('Target is not masked in the scoring alignment')
        for state in states:
            for leaf in leaves:
                expanded[leaf].append(state if leaf == target_leaf else masked[leaf][position])
    return {leaf: ''.join(seq) for leaf, seq in expanded.items()}


def probabilities(log_likelihoods, targets, states):
    values = np.asarray(log_likelihoods, dtype=float)
    if values.size != len(targets) * len(states) or not np.isfinite(values).all():
        raise ValueError('Incomplete or nonfinite candidate site likelihoods')
    values = values.reshape(len(targets), len(states))
    weights = np.exp(values - values.max(axis=1, keepdims=True))
    return weights / weights.sum(axis=1, keepdims=True)


def site_probabilities(masked, targets, states, tree, model, directory, threads):
    directory = Path(directory)
    if Path(model).is_file():
        fitted = Path(model).read_text().strip()
        match = re.fullmatch(r'(.+),\s*[^,=\n]+\s*=\s*1-\d+', fitted)
        if match is None:
            raise ValueError(f'Expected a single fitted model partition: {model}')
        model = match.group(1)
    alignment = directory / 'candidate_sites.fasta'
    write_fasta(alignment, candidate_alignment(masked, targets, states))
    prefix = directory / 'candidate_sites'
    run(['raxml-ng', '--sitelh', '--redo', '--msa', alignment, '--tree', tree,
         '--model', model, '--opt-model', 'off', '--opt-branches', 'off',
         '--precision', '12', '--threads', threads, '--prefix', prefix],
        directory / 'candidate_sites.command.log')
    return probabilities(parse_raxml_sitelh(Path(str(prefix) + '.raxml.siteLH')), targets, states)


def verify_site_likelihoods(masked_path, targets, states, tree, model, directory, threads):
    """Check that candidate likelihoods sum to the original missing-state likelihood."""
    directory = Path(directory)
    prefix = directory / 'masked_sites'
    run(['raxml-ng', '--sitelh', '--redo', '--msa', masked_path, '--tree', tree,
         '--model', model, '--opt-model', 'off', '--opt-branches', 'off',
         '--precision', '12', '--threads', threads, '--prefix', prefix],
        directory / 'masked_sites.command.log')
    candidates = parse_raxml_sitelh(directory / 'candidate_sites.raxml.siteLH').reshape(len(targets), len(states))
    missing = parse_raxml_sitelh(directory / 'masked_sites.raxml.siteLH')
    maxima = candidates.max(axis=1)
    sums = maxima + np.log(np.exp(candidates - maxima[:, None]).sum(axis=1))
    expected = missing[[target['position'] for target in targets]]
    if not np.isfinite(expected).all() or not np.allclose(sums, expected, rtol=0, atol=1e-7):
        raise ValueError('Candidate likelihoods do not sum to the masked site likelihood')
    return directory / 'masked_sites.raxml.siteLH'


def reference_tree(family, records, output):
    """Relabel the OMA reference tree to the representation's alignment taxa."""
    path = resolve_path(family['reference_tree'])
    if digest(path) != family['inputs'][family['reference_tree']]:
        raise ValueError(f'Frozen reference tree changed: {path}')
    tree = Tree(str(path), format=1)
    labels = {item['label']: item['accession'] for item in family['taxa']}
    if len(labels) != len(family['taxa']) or len(set(labels.values())) != len(labels):
        raise ValueError(f'Ambiguous cohort taxa: {family["family"]}')
    tips = tree.get_leaf_names()
    if len(tips) != len(set(tips)) or set(tips) != set(labels):
        raise ValueError(f'Reference tree taxa mismatch: {path}')
    if set(records) == set(labels):
        pass
    elif set(records) == set(labels.values()):
        for leaf in tree.iter_leaves():
            leaf.name = labels[leaf.name]
    else:
        raise ValueError(f'Alignment taxa do not match reference tree: {family["family"]}')
    tree.write(format=1, outfile=str(output), format_root_node=True)
    return path


def fit_reference_topology(masked_path, reference, model, prefix, threads, seed):
    """Refit model and branches on the masked alignment without searching topology."""
    run(['raxml-ng', '--evaluate', '--redo', '--msa', masked_path, '--tree', reference,
         '--model', model, '--opt-model', 'on', '--opt-branches', 'on',
         '--threads', threads, '--seed', seed, '--prefix', prefix],
        Path(str(prefix) + '.command.log'))
    tree = Path(str(prefix) + '.raxml.bestTree')
    fitted_model = Path(str(prefix) + '.raxml.bestModel')
    source_tree = Tree(str(reference), format=1)
    fitted_tree = Tree(str(tree), format=1)
    if (len(fitted_tree.get_leaf_names()) != len(set(fitted_tree.get_leaf_names()))
            or set(source_tree.get_leaf_names()) != set(fitted_tree.get_leaf_names())
            or source_tree.robinson_foulds(fitted_tree, unrooted_trees=True)[0] != 0):
        raise ValueError('Fitted tree changed the reference topology or taxa')
    return tree, fitted_model


def source_inputs(family, representation, cohort_hash, matched_sites=False):
    family_id = family['family']
    source = 'ten' if representation == 'FT2_10' else 'fifty' if representation == 'FT2_50' else 'core'
    root = GAIN_ROOTS[source]
    comparison = json.loads((root / 'completed.json').read_text())
    if comparison['status'] != 'completed' or comparison['cohort_sha256'] != cohort_hash:
        raise ValueError(f'Comparative cohort is incomplete or changed: {root}')
    native = verify_stage(root / NATIVE / family_id / representation)
    controlled = verify_stage(root / CONTROLLED / family_id / representation)
    if (native['family'] != family_id or controlled['family'] != family_id
            or native['representation'] != representation or controlled['representation'] != representation
            or native['states'] != controlled['states']):
        raise ValueError(f'Inconsistent input provenance: {family_id}/{representation}')
    if representation == 'AA':
        alignment = resolve_path(family['aa_alignment'])
    elif representation == '3Di':
        alignment = Path(native['model']).parent / '3di.aligned.fasta'
    else:
        size = int(representation.removeprefix('FT2_'))
        alignment = EXPERIMENT_ROOT / str(size) / family_id / 'ft2.aligned.fasta'
    expected_hash = native['alignment_sha256']
    if matched_sites:
        alignment = root / CONTROLLED / family_id / representation / 'aligned.fasta'
        expected_hash = controlled['alignment_sha256']
        if controlled['tree_sha256'] != digest(resolve_path(family['reference_tree'])):
            raise ValueError(f'Controlled reference topology changed: {family_id}/{representation}')
    if digest(alignment) != expected_hash:
        raise ValueError(f'Native alignment changed: {alignment}')
    model = controlled['model']
    if representation != 'AA':
        matrix = Path(model.split('{', 1)[1].split('}', 1)[0])
        if digest(matrix) != controlled['model_sha256']:
            raise ValueError(f'Substitution matrix changed: {matrix}')
    return alignment, model, native['states'], controlled['model_sha256']


def benchmark_family(family, representation, cohort_hash, outdir, fraction, seed, threads, starts, version,
                     use_reference_topology=False, coordinates=None, matched_inputs=None):
    matched_sites = coordinates is not None
    if matched_sites and not use_reference_topology:
        raise ValueError('Matched sites require the shared reference topology')
    alignment, model, states, matrix_hash = source_inputs(family, representation, cohort_hash, matched_sites)
    records = read_fasta(alignment, aligned=True)
    seed_bytes = f'{seed}:{family["family"]}:{"matched" if matched_sites else representation}'.encode()
    mask_seed = int.from_bytes(hashlib.sha256(seed_bytes).digest()[:8], 'big')
    masked, targets = select_masks(records, states, fraction, mask_seed, coordinates)
    destination = Path(outdir) / family['family'] / representation
    signature = {'protocol': 'masked_leaf_ml_v2', 'family': family['family'],
                 'representation': representation, 'cohort_sha256': cohort_hash,
                 'alignment': str(alignment), 'alignment_sha256': digest(alignment),
                 'model': model, 'matrix_sha256': matrix_hash, 'states': states,
                 'mask_fraction': fraction, 'seed': seed, 'mask_seed': mask_seed,
                 'threads': threads, 'search_starts_each': starts, 'raxml': version}
    if use_reference_topology:
        reference = resolve_path(family['reference_tree'])
        if digest(reference) != family['inputs'][family['reference_tree']]:
            raise ValueError(f'Frozen reference tree changed: {reference}')
        signature.update(protocol='masked_leaf_ml_reference_v1',
                         reference_tree=str(reference), reference_tree_sha256=digest(reference),
                         topology='OMA_AA_reference_fixed')
    if matched_sites:
        signature.update(protocol='masked_leaf_ml_matched_v1',
                         matched_alignments=matched_inputs,
                         mask_coordinates=[list(pair) for pair in coordinates])
    if not begin_stage(destination, signature):
        return json.loads((destination / 'summary.json').read_text())
    masked_path = destination / 'masked.fasta'
    write_fasta(masked_path, masked)
    if use_reference_topology:
        reference_path = destination / 'reference_tree.nwk'
        reference_tree(family, records, reference_path)
        tree, fitted_model = fit_reference_topology(masked_path, reference_path, model,
                                                    destination / 'fit', threads, seed)
    else:
        tree, fitted_model = infer_ml(masked_path, model, destination / 'fit', threads=threads, seed=seed, starts=starts)
    probs = site_probabilities(masked, targets, states, tree, fitted_model, destination, threads)
    masked_likelihoods = verify_site_likelihoods(masked_path, targets, states, tree, fitted_model, destination, threads)
    output = destination / 'predictions.csv'
    fields = ['family', 'representation', 'leaf', 'position', 'truth', 'prediction',
              'truth_probability', 'max_probability', 'correct', 'majority_prediction',
              'majority_correct', 'other_observed', 'probabilities']
    rows = []
    for target, distribution in zip(targets, probs):
        predicted = states[int(np.argmax(distribution))]
        rows.append({'family': family['family'], 'representation': representation, **target,
                     'prediction': predicted, 'truth_probability': float(distribution[states.index(target['truth'])]),
                     'max_probability': float(distribution.max()), 'correct': int(predicted == target['truth']),
                     'majority_correct': int(target['majority_prediction'] == target['truth']),
                     'probabilities': json.dumps(dict(zip(states, distribution.tolist())), separators=(',', ':'))})
    with output.open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    summary = {'family': family['family'], 'representation': representation, 'n_targets': len(rows),
               'accuracy': float(np.mean([row['correct'] for row in rows])),
               'majority_accuracy': float(np.mean([row['majority_correct'] for row in rows])),
               'mean_truth_probability': float(np.mean([row['truth_probability'] for row in rows])),
               'mean_log_loss': float(-np.mean(np.log(np.maximum([row['truth_probability'] for row in rows],
                                                                  np.finfo(float).tiny))))}
    summary_path = destination / 'summary.json'
    write_json(summary_path, summary)
    outputs = [masked_path, tree, fitted_model, output, summary_path,
               destination / 'candidate_sites.raxml.siteLH', masked_likelihoods]
    if use_reference_topology:
        outputs.append(reference_path)
    complete_stage(destination, signature, outputs)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--outdir', type=Path, required=True)
    parser.add_argument('--cohort', type=Path, default=DEFAULT_COHORT)
    parser.add_argument('--representations', nargs='+', choices=REPRESENTATIONS, default=REPRESENTATIONS)
    parser.add_argument('--max-families', type=int)
    parser.add_argument('--mask-fraction', type=float, default=.05)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--threads', type=int, default=2)
    parser.add_argument('--search-starts', type=int, default=1, help='Number each of random and parsimony starts')
    parser.add_argument('--reference-topology', action='store_true',
                        help='Fix the OMA AA reference topology; refit branches/model on masked data')
    parser.add_argument('--matched-sites', action='store_true',
                        help='Use corresponding controlled columns and identical masks across representations')
    args = parser.parse_args()
    if (args.max_families is not None and args.max_families < 1
            or args.threads < 1 or args.search_starts < 1
            or not 0 < args.mask_fraction <= 1 or len(set(args.representations)) != len(args.representations)):
        parser.error('Invalid family limit, thread/start count, mask fraction, or duplicate representation')
    if args.matched_sites and not args.reference_topology:
        parser.error('--matched-sites requires --reference-topology')
    cohort = load(args.cohort)
    families = sorted(cohort['families'], key=lambda row: row['family'])
    if args.max_families is not None:
        families = families[:args.max_families]
    cohort_hash = digest(args.cohort)
    version = tool_version('raxml-ng')
    signature = {'protocol': 'masked_leaf_ml_cohort_v2', 'cohort_sha256': cohort_hash,
                 'families': [f['family'] for f in families], 'representations': args.representations,
                 'mask_fraction': args.mask_fraction, 'seed': args.seed, 'threads': args.threads,
                 'search_starts_each': args.search_starts, 'raxml': version}
    if args.reference_topology:
        signature.update(protocol='masked_leaf_ml_reference_cohort_v1', topology='OMA_AA_reference_fixed')
    if args.matched_sites:
        signature.update(protocol='masked_leaf_ml_matched_cohort_v1',
                         alignment='FoldMason_corresponding_columns_shared_masks')
    if not begin_stage(args.outdir, signature):
        stored = json.loads((args.outdir / 'summary.json').read_text())
        expected = {(family['family'], representation) for family in families for representation in args.representations}
        if (stored['status'] != 'completed'
                or len(stored['results']) != len(expected)
                or {(row['family'], row['representation']) for row in stored['results']} != expected):
            raise ValueError(f'Completed cohort has invalid coverage: {args.outdir}')
        for row in stored['results']:
            directory = args.outdir / row['family'] / row['representation']
            stage = verify_stage(directory)
            if (stage['family'] != row['family'] or stage['representation'] != row['representation']
                    or stage['cohort_sha256'] != cohort_hash
                    or json.loads((directory / 'summary.json').read_text()) != row):
                raise ValueError(f'Completed family stage differs from cohort summary: {directory}')
        print(f'Verified completed benchmark: {args.outdir}')
        return
    results = []
    for family in families:
        coordinates, matched_inputs = None, None
        if args.matched_sites:
            alignments, supports, matched_inputs = {}, {}, {}
            for representation in args.representations:
                path, _, states, _ = source_inputs(family, representation, cohort_hash, matched_sites=True)
                alignments[representation] = read_fasta(path, aligned=True)
                supports[representation] = states
                matched_inputs[representation] = digest(path)
            mask_seed = int.from_bytes(hashlib.sha256(f'{args.seed}:{family["family"]}:matched'.encode()).digest()[:8], 'big')
            coordinates = shared_mask_coordinates(alignments, supports, args.mask_fraction, mask_seed)
        for representation in args.representations:
            print(f'Running {family["family"]}/{representation}', flush=True)
            results.append(benchmark_family(family, representation, cohort_hash, args.outdir,
                           args.mask_fraction, args.seed, args.threads, args.search_starts, version,
                           args.reference_topology, coordinates, matched_inputs))
    summary = args.outdir / 'summary.json'
    write_json(summary, {'status': 'completed', 'results': results})
    complete_stage(args.outdir, signature, [summary])
    print(f'Completed {len(results)} family/representation comparisons: {summary}')


if __name__ == '__main__':
    main()
