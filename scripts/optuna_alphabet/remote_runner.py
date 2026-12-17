#!/usr/bin/env python3
"""Slim per-family FT2/AA inference + TCS runner for the Curnagl cluster.

Reproduces the v11 TCS protocol exactly (recovery policy
'explicit-undefined-u-as-x-nr-safe-v1' semantics baked in) with tunable knobs:

  mafft_maxiterate  (v11: 1000, applied to both FT2 --text and AA --amino)
  raxml_starts      (v11: 10 -> --tree rand{N},pars{N})
  raxml_seed        (v11: 42)
  raxml_threads     (v11: 1)
  raxml_rate_het    (v11: '+I'; options '+I' | '+I+G4' | '+G4' rate heterogeneity)

Self-contained: only external deps are torch+foldtree2 (encode only), ete3,
numpy. Tool binaries are referenced by absolute path from the plan config.

Usage:
  python remote_runner.py --plan plan.json --output-dir OUT \
      --families f1,f2 --methods AA,TRIAL --bundle BUNDLE_DIR \
      [--knobs '{"mafft_maxiterate": 500}'] [--threads 1] [--aggregate]

  --families accepts a comma list, @file (one per line), or --all.
  --bundle holds <stem>.pt, <stem>_submat.txt, <stem>_mafftmat.mtx (TRIAL method).
  --aggregate collects tcs/score.json into scores.csv + paired deltas vs AA.

Exit 0 on success. Per-family/per-method stages are idempotent: completed
stages with a matching signature and verified output hashes are skipped.
"""
from __future__ import annotations

import argparse
import ast
import hashlib
import json
import math
import os
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np

AA_ORDER = 'ARNDCQEGHILKMFPSTWYV'
MULTI_ORDER = '0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ!\"#$%&\'()*+,/:;<=>@[\\]^_{|}~'

DEFAULT_KNOBS = {'mafft_maxiterate': 1000, 'raxml_starts': 10,
                 'raxml_seed': 42, 'raxml_threads': 1, 'raxml_rate_het': '+I'}
# v11 protocol default for the AA baseline: --localpair --maxiterate 1000,
# evo model LG+G+I. The AA stage is knob-invariant (the mark to beat is
# constant across combos); combo knobs only affect the TRIAL method.
AA_MAFFT_MAXITERATE = 1000
RATE_HET_OPTIONS = ('+I', '+I+G4', '+G4')


# ---------------------------------------------------------------- artifacts

def digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + '.tmp')
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + '\n')
    temporary.replace(path)


def read_fasta(path, aligned=False):
    records, current = {}, None
    for line in Path(path).read_text().splitlines():
        if line.startswith('>'):
            current = line[1:].split()[0]
            if not current or current in records:
                raise ValueError(f'Duplicate/empty FASTA identifier in {path}: {current}')
            records[current] = ''
        elif line.strip():
            if current is None:
                raise ValueError(f'Sequence before header in {path}')
            records[current] += line.strip()
    if not records or any(not s for s in records.values()):
        raise ValueError(f'Empty FASTA sequence: {path}')
    if aligned and len({len(s) for s in records.values()}) != 1:
        raise ValueError(f'Unequal alignment lengths: {path}')
    return records


def write_fasta(path, records):
    Path(path).write_text(''.join(f'>{key}\n{seq}\n' for key, seq in sorted(records.items())))


def run(command, log, stdout=None):
    command = list(map(str, command))
    Path(log).parent.mkdir(parents=True, exist_ok=True)
    with Path(log).open('a') as stream:
        stream.write('\nCOMMAND ' + json.dumps(command) + '\n')
        stream.flush()
        if stdout is None:
            subprocess.run(command, stdout=stream, stderr=stream, check=True)
        else:
            with Path(stdout).open('w') as output:
                subprocess.run(command, stdout=output, stderr=stream, check=True)


def begin_stage(outdir, signature):
    """Reject mixed provenance; only reuse verified complete outputs."""
    outdir = Path(outdir)
    provenance = outdir / 'provenance.json'
    if provenance.exists() and json.loads(provenance.read_text()) != signature:
        raise ValueError(f'Provenance changed: use a new output directory ({outdir})')
    completed = outdir / 'completed.json'
    if completed.exists():
        data = json.loads(completed.read_text())
        if data['signature'] != signature:
            raise ValueError(f'Completion signature differs: {outdir}')
        for name, checksum in data['outputs'].items():
            if digest(outdir / name) != checksum:
                raise ValueError(f'Completed output changed: {outdir / name}')
        return False
    outdir.mkdir(parents=True, exist_ok=True)
    write_json(provenance, signature)
    return True


def complete_stage(outdir, signature, outputs, **metadata):
    Path(outdir).mkdir(parents=True, exist_ok=True)
    write_json(Path(outdir) / 'completed.json',
               {'signature': signature,
                'outputs': {str(Path(p).relative_to(outdir)): digest(p) for p in outputs},
                **metadata})


# ---------------------------------------------------------------- encoding

def codebook_bytes(size):
    replacements = {'"': chr(248), '#': chr(247), '>': chr(249), '=': chr(250), '<': chr(251),
                    '-': chr(252), ' ': chr(253), '\r': chr(254), '\n': chr(255)}
    return [ord(replacements.get(chr(i + 1), chr(i + 1))) for i in range(size)]


def size_from_submat(path):
    values = np.array(Path(path).read_text().split(), dtype=float)
    s = int(round((math.isqrt(8 * len(values) + 1) - 1) / 2))
    if s * (s + 1) // 2 != len(values):
        raise ValueError(f'Cannot infer alphabet size from submat {path} '
                         f'({len(values)} values)')
    if not 2 <= s <= len(MULTI_ORDER):
        raise ValueError(f'Alphabet size {s} outside 2..{len(MULTI_ORDER)} '
                         f'(MULTI_ORDER coverage) for {path}')
    return s


def read_paml(path, size):
    values = np.array(Path(path).read_text().split(), dtype=float)
    if len(values) != size * (size - 1) // 2 + size or not np.isfinite(values).all():
        raise ValueError(f'Invalid PAML matrix dimensions/values: {path}')
    s = np.zeros((size, size))
    offset = 0
    for i in range(1, size):
        s[i, :i] = values[offset:offset + i]
        s[:i, i] = s[i, :i]
        offset += i
    pi = values[offset:]
    if (s < 0).any() or (pi <= 0).any() or not np.isclose(pi.sum(), 1, atol=1e-5):
        raise ValueError(f'Invalid exchangeabilities/stationary frequencies: {path}')
    pi = pi / pi.sum()
    q = s * pi[None, :]
    np.fill_diagonal(q, -q.sum(axis=1))
    rate = -pi @ np.diag(q)
    if rate <= 0 or not np.allclose(pi @ q, 0, atol=1e-10):
        raise ValueError('Matrix is not a valid reversible CTMC')


def learned_alignment(cfg, bundle, size, cohort, dest, threads, maxiterate):
    """FT2 encode -> hex -> mafft text mode -> aligned.hex -> alignment.fasta.

    Mirrors ft2_benchmarkl/src/topology_benchmark.py:learned_alignment with
    --maxiterate tunable and the bundle (encoder/submat/mtx) instead of the
    production entry paths.
    """
    import torch
    sys.path.insert(0, str(cfg['foldtree2_repo']))
    # Always the mk2 converter (single canonical path, no fallback): a missing
    # module must fail loudly, and mk2 is the only sanctioned graph builder.
    from foldtree2.src.graphs.pdbgraphmk2 import PDB2PyG  # noqa: E402
    torch.set_num_threads(threads)
    model = torch.load(bundle['encoder'], map_location=cfg['device'], weights_only=False)
    # Pickle compat: encoders saved before 5e95539 (2026-12-16) predate the
    # structure_only_quantizer attribute; torch.load does not re-run __init__,
    # so restore the legacy default (False = AA channels reach the quantizer).
    if not hasattr(model, 'structure_only_quantizer'):
        model.structure_only_quantizer = False
    model.eval()
    model.device = torch.device(cfg['device'])
    converter = PDB2PyG(aapropcsv=str(Path(cfg['foldtree2_repo']) / 'foldtree2/config/aaindex1.csv'))
    # Preserve codebook index order, not sorted/replaced byte order (matrices use codebook order).
    codes = codebook_bytes(size)
    mapping = {code: MULTI_ORDER[i] for i, code in enumerate(codes)}
    with (dest / 'encoded.hex').open('w') as stream, torch.no_grad():
        for pdb in sorted((cohort / 'structs').glob('*.pdb')):
            graph = converter.struct2pyg(str(pdb))
            if graph is None:  # mk2 returns None on feature-extraction failure
                raise RuntimeError(f'mk2 graph generation failed for {pdb.name}')
            graph = graph.to(cfg['device'])
            z, _ = model(graph)
            tokens = model.vector_quantizer.discretize_z(z)[0].flatten().tolist()
            values = [codes[int(t)] for t in tokens]
            stream.write('>' + pdb.stem + '\n' + ' '.join(f'{v:02x}' for v in values) + '\n')
    hex2maffttext = str(Path(cfg['foldtree2_repo']) / 'foldtree2/mafft_tools/hex2maffttext')
    run([hex2maffttext, dest / 'encoded.hex'], dest / 'command.log', dest / 'encoded.ASCII')
    run([cfg['mafft'], '--text', '--thread', str(threads), '--localpair',
         '--maxiterate', str(maxiterate), '--textmatrix', str(bundle['mafftmat']),
         dest / 'encoded.ASCII'], dest / 'command.log', dest / 'aligned.ASCII')
    maffttext2hex = str(Path(cfg['foldtree2_repo']) / 'foldtree2/mafft_tools/maffttext2hex')
    run([maffttext2hex, dest / 'aligned.ASCII'], dest / 'command.log', dest / 'aligned.hex')
    aligned, name = {}, None
    for line in (dest / 'aligned.hex').read_text().splitlines():
        if line.startswith('>'):
            name = line[1:].strip()
            if name in aligned:
                raise ValueError('MAFFT repeated an identifier')
            aligned[name] = ''
        elif line.strip():
            if name is None:
                raise ValueError('Missing aligned hex header')
            aligned[name] += ''.join('-' if t == '--' else mapping[int(t, 16)] for t in line.split())
    write_fasta(dest / 'alignment.fasta', aligned)


# ---------------------------------------------------------------- inference

def infer_ml(alignment, model, prefix, raxml_ng, threads, seed, starts):
    run([raxml_ng, '--search', '--redo', '--msa', alignment, '--model', model,
         '--tree', f'rand{{{starts}}},pars{{{starts}}}', '--seed', seed,
         '--threads', threads, '--workers', '1', '--prefix', prefix],
        Path(str(prefix) + '.command.log'))
    return Path(str(prefix) + '.raxml.bestTree'), Path(str(prefix) + '.raxml.bestModel')


def splits(t, taxa):
    if set(t.get_leaf_names()) != set(taxa):
        raise ValueError('Tree taxa differ from the frozen cohort; pruning is forbidden')
    all_taxa = frozenset(taxa)
    result = set()
    for node in t.traverse():
        side = frozenset(node.get_leaf_names())
        other = all_taxa - side
        if min(len(side), len(other)) >= 2:
            a, b = tuple(sorted(side)), tuple(sorted(other))
            result.add(min((a, b), key=lambda x: (len(x), x)))
    return result


def infer_family_method(cfg, bundle, size, knobs, family_entry, family, method, dest,
                        plan_sha, threads, signature):
    """One method stage for one family: alignment + ML tree (+ retry policy)."""
    from ete3 import Tree
    if not begin_stage(dest, signature):
        return
    recovery = {'selenocysteine_as_unknown': {}, 'branch_optimizer': 'nr_fast'}
    maxiterate = knobs['mafft_maxiterate']
    if method == 'AA':
        # AA baseline is knob-invariant: v11 default alignment parameters,
        # not the combo's tunable maxiterate (the mark to beat is constant).
        maxiterate = AA_MAFFT_MAXITERATE
        records = read_fasta(dest.parent / 'cohort' / 'aa.fasta')
        recovery['selenocysteine_as_unknown'] = {
            name: [i + 1 for i, residue in enumerate(seq) if residue == 'U']
            for name, seq in records.items() if 'U' in seq}
        normalized = dest / 'aa.input.fasta'
        write_fasta(normalized, {name: seq.replace('U', 'X') for name, seq in records.items()})
        run([cfg['mafft'], '--amino', '--thread', str(threads), '--localpair',
             '--maxiterate', str(maxiterate), normalized],
            dest / 'command.log', dest / 'alignment.fasta')
        model = 'LG+G+I'
    else:
        learned_alignment(cfg, bundle, size, dest.parent / 'cohort', dest, threads, maxiterate)
        model = f'MULTI{size}_GTR{{{bundle["submat"]}}}{knobs["raxml_rate_het"]}'
    records = read_fasta(dest / 'alignment.fasta', aligned=True)
    if set(records) != set(family_entry['labels']):
        raise ValueError('Alignment taxa differ from the frozen cohort')
    raxml_ng = cfg['raxml_ng']
    try:
        tree, fitted = infer_ml(dest / 'alignment.fasta', model, dest / 'ml', raxml_ng,
                                threads, knobs['raxml_seed'], knobs['raxml_starts'])
    except subprocess.CalledProcessError as error:
        log = dest / 'ml.command.log'
        if (not error.cmd or Path(str(error.cmd[0])).name != 'raxml-ng'
                or '--blopt' in error.cmd or not log.is_file()
                or 'BL opt converged to a worse likelihood score'
                not in log.read_text().rsplit('\nCOMMAND ', 1)[-1]):
            raise
        shutil.copy2(log, dest / 'ml.nr_fast.failed.log')
        recovery['branch_optimizer'] = 'nr_safe'
        run([*error.cmd, '--blopt', 'nr_safe'], log)
        tree, fitted = dest / 'ml.raxml.bestTree', dest / 'ml.raxml.bestModel'
    shutil.copy2(tree, dest / 'tree.nwk')
    splits(Tree(str(dest / 'tree.nwk'), format=1), family_entry['labels'])
    write_json(dest / 'execution-policy.json', recovery)
    outputs = [dest / name for name in
               ('tree.nwk', 'alignment.fasta', 'ml.raxml.log', 'execution-policy.json', fitted)]
    if method == 'AA':
        outputs.append(normalized)
    if recovery['branch_optimizer'] == 'nr_safe':
        outputs.append(dest / 'ml.nr_fast.failed.log')
    if method != 'AA':
        outputs += [dest / n for n in ('encoded.hex', 'encoded.ASCII', 'aligned.ASCII', 'aligned.hex')]
    complete_stage(dest, signature, outputs, method=method, family=family)


# ---------------------------------------------------------------- scoring

def scoring_functions(source):
    """Load ONLY four pure baseline functions, never global NCBITaxa/downloads."""
    wanted = {'frac_score', 'getTaxOverlap', 'getTaxOverlap_root', 'sum_rootscore'}
    parsed = ast.parse(Path(source).read_text())
    definitions = [n for n in parsed.body
                   if isinstance(n, ast.FunctionDef) and n.name in wanted]
    if {n.name for n in definitions} != wanted:
        raise ValueError('Baseline TCS functions missing')
    namespace = {}
    exec(compile(ast.Module(body=definitions, type_ignores=[]), str(source), 'exec'), namespace)
    return namespace


def tcs(tree, lineages, functions):
    names = tree.get_leaf_names()
    if len(names) != len(set(names)) or set(names) != set(lineages):
        raise ValueError('Tree taxa differ from frozen taxonomy; pruning is forbidden')
    if any(not value for value in lineages.values()):
        raise ValueError('Missing taxonomy')
    for leaf in tree:
        leaf.add_feature('lineage', set(lineages[leaf.name]))
    functions['getTaxOverlap'](tree)
    functions['getTaxOverlap_root'](tree)
    root_score, root_score_nr = functions['sum_rootscore'](tree)
    scores = {'score': tree.score, 'root_score': root_score, 'root_score_nr': root_score_nr}
    if not all(math.isfinite(v) for v in scores.values()):
        raise ValueError('Nonfinite TCS')
    return scores


def score_family_method(cfg, family_entry, family, method, source, plan_sha, signature):
    """MAD rooting + TCS for one completed inference stage."""
    from ete3 import Tree
    dest = source / 'tcs'
    if not begin_stage(dest, signature):
        return json.loads((dest / 'score.json').read_text())
    if set(read_fasta(source / 'alignment.fasta', aligned=True)) != set(family_entry['labels']):
        raise ValueError('Alignment taxa changed')
    unrooted = Tree(str(source / 'tree.nwk'), format=1)
    names = unrooted.get_leaf_names()
    if (len(names) != len(set(names)) or set(names) != set(family_entry['labels'])
            or set(names) != set(family_entry['lineages'])):
        raise ValueError('Tree taxa differ from frozen taxonomy; pruning is forbidden')
    if any(not lineage for lineage in family_entry['lineages'].values()):
        raise ValueError('Missing taxonomy')
    clipped = 0
    for node in unrooted.traverse():
        if not math.isfinite(node.dist):
            raise ValueError('Nonfinite branch length')
        if node.dist < 0:
            node.dist = 0
            clipped += 1
    unrooted.write(outfile=str(dest / 'tree.nwk'), format=1)
    if (sum(node.dist > 0 for node in unrooted.traverse() if not node.is_root()) < 3):
        result = {'family': family, 'dataset': family_entry['dataset'], 'method': method,
                  'n_taxa': len(family_entry['labels']), 'rooting': 'undefined',
                  'negative_branches_clipped': clipped,
                  'score': None, 'root_score': None, 'root_score_nr': None,
                  'plan_sha256': plan_sha, 'rooted_tree_sha256': None,
                  'score_status': 'undefined',
                  'undefined_reason': 'mad_insufficient_positive_branches'}
        write_json(dest / 'score.json', result)
        complete_stage(dest, signature, [dest / 'tree.nwk', dest / 'score.json'])
        return result
    run([cfg['mad'], '-n', '-s', dest / 'tree.nwk'], dest / 'rooting.log')
    rooted = dest / 'tree.nwk.rooted'
    tree = Tree(str(rooted), format=1)
    for node in tree.traverse():
        if not math.isfinite(node.dist) or node.dist < 0:
            raise ValueError('Invalid rooted branch length')
    result = {'family': family, 'dataset': family_entry['dataset'], 'method': method,
              'n_taxa': len(family_entry['labels']), 'rooting': 'MAD',
              'negative_branches_clipped': clipped,
              **tcs(tree, family_entry['lineages'],
                    scoring_functions(cfg['baseline_score_source'])),
              'plan_sha256': plan_sha, 'rooted_tree_sha256': digest(rooted),
              'score_status': 'defined', 'undefined_reason': ''}
    write_json(dest / 'score.json', result)
    complete_stage(dest, signature, [rooted, dest / 'score.json'])
    return result


# ---------------------------------------------------------------- aggregate

def aggregate(output_dir, trial_methods):
    rows = []
    for score_path in sorted(Path(output_dir).glob('families/*/*/tcs/score.json')):
        data = json.loads(score_path.read_text())
        rows.append(data)
    if not rows:
        raise SystemExit('no score.json rows found under ' + str(output_dir))
    csv_path = Path(output_dir) / 'scores.csv'
    fields = ['family', 'dataset', 'method', 'n_taxa', 'rooting', 'score_status',
              'undefined_reason', 'negative_branches_clipped', 'score',
              'root_score', 'root_score_nr', 'rooted_tree_sha256']
    with csv_path.open('w') as stream:
        stream.write(','.join(fields) + '\n')
        for row in rows:
            stream.write(','.join('' if row.get(f) is None else str(row.get(f))
                                  for f in fields) + '\n')
    by_key = {(r['family'], r['method']): r for r in rows}
    families = sorted({r['family'] for r in rows})
    summary = {'families': len(families), 'rows': len(rows), 'deltas': {}}
    for method in trial_methods:
        deltas = {'score': [], 'root_score': [], 'root_score_nr': []}
        paired = undefined = 0
        for family in families:
            trial = by_key.get((family, method))
            aa = by_key.get((family, 'AA'))
            if trial is None or aa is None:
                continue
            if trial['score_status'] != 'defined' or aa['score_status'] != 'defined':
                undefined += 1
                continue
            paired += 1
            for key in deltas:
                deltas[key].append(trial[key] - aa[key])
        entry = {'paired_families': paired, 'undefined_families': undefined}
        for key, values in deltas.items():
            entry['mean_delta_' + key] = (sum(values) / len(values)) if values else None
        summary['deltas'][method] = entry
    # per-dataset breakdown
    for dataset in sorted({r['dataset'] for r in rows}):
        fams = [f for f in families
                if by_key.get((f, 'AA'), {}).get('dataset') == dataset]
        summary.setdefault('per_dataset', {})[dataset] = {'families': len(fams)}
    write_json(Path(output_dir) / 'summary.json', summary)
    print(json.dumps(summary, indent=2))
    return summary


# ---------------------------------------------------------------- main

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--plan', required=True)
    parser.add_argument('--output-dir', required=True)
    parser.add_argument('--families', default='--all',
                        help='comma list, @file, or --all')
    parser.add_argument('--methods', default='AA,TRIAL')
    parser.add_argument('--bundle', help='trial bundle dir (required for TRIAL method)')
    parser.add_argument('--trial-name', default='TRIAL')
    parser.add_argument('--knobs', default='{}', help='JSON knob overrides')
    parser.add_argument('--threads', type=int, default=1)
    parser.add_argument('--aggregate', action='store_true')
    parser.add_argument('--max-families', type=int, default=0, help='debug: first N only')
    args = parser.parse_args()
    # Resolve to absolute: relative paths get re-joined under per-family dest
    # dirs downstream (e.g. fitted raxml outputs), producing doubled paths.
    args.output_dir = str(Path(args.output_dir).resolve())

    plan_path = Path(args.plan)
    plan = json.loads(plan_path.read_text())
    cfg = plan['config']
    knobs = {**DEFAULT_KNOBS, **json.loads(args.knobs)}
    if knobs['raxml_rate_het'] not in RATE_HET_OPTIONS:
        raise SystemExit(f'raxml_rate_het must be one of {RATE_HET_OPTIONS}')
    if int(knobs['mafft_maxiterate']) < 0 or int(knobs['raxml_starts']) < 1:
        raise SystemExit('mafft_maxiterate must be >= 0 and raxml_starts >= 1')
    threads = args.threads or knobs['raxml_threads']
    for var in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS'):
        os.environ[var] = str(threads)
    cfg.setdefault('mafft', shutil.which('mafft'))
    if not cfg.get('mafft'):
        raise SystemExit('mafft not found; pass cfg["mafft"] in the plan')
    cfg['raxml_ng'] = cfg.get('raxml_ng') or str(
        Path(cfg['foldtree2_repo']) / 'foldtree2/raxml-ng/raxml-ng')
    cfg['mad'] = cfg.get('mad') or str(
        Path(cfg['foldtree2_repo']) / 'foldtree2/madroot/mad')

    methods = [m.strip() for m in args.methods.split(',') if m.strip()]
    if 'TRIAL' in methods:
        methods = [args.trial_name if m == 'TRIAL' else m for m in methods]
    if args.families == '--all':
        families = list(plan['families'])
    elif args.families.startswith('@'):
        families = [line.strip() for line in Path(args.families[1:]).read_text().splitlines()
                    if line.strip()]
    else:
        families = [f.strip() for f in args.families.split(',') if f.strip()]
    missing = [f for f in families if f not in plan['families']]
    if missing:
        raise SystemExit(f'families not in plan: {missing[:5]}')
    if args.max_families:
        families = families[:args.max_families]

    bundle = None
    size = None
    if 'TRIAL' in methods or args.trial_name in methods:
        if not args.bundle:
            raise SystemExit('--bundle required for the TRIAL method')
        bundle_dir = Path(args.bundle)
        encoders = sorted(bundle_dir.glob('*.pt'))
        submats = sorted(bundle_dir.glob('*_submat.txt'))
        mtxs = sorted(bundle_dir.glob('*_mafftmat.mtx'))
        if not (encoders and submats and mtxs):
            raise SystemExit(f'bundle incomplete in {bundle_dir}: '
                             f'{[p.name for p in bundle_dir.iterdir()]}')
        bundle = {'encoder': encoders[0], 'submat': submats[0], 'mafftmat': mtxs[0]}
        read_paml(bundle['submat'], size_from_submat(bundle['submat']))
        size = size_from_submat(bundle['submat'])

    plan_sha = digest(plan_path)
    runner_sha = digest(__file__)
    bundle_sha = {k: digest(v) for k, v in (bundle or {}).items()}
    # Provenance: pin the tool binaries + scoring source actually used (re-hash on
    # the cluster; never trust hashes recorded from another machine).
    tool_sha = {}
    for key, path in (('mad', cfg['mad']), ('raxml_ng', cfg['raxml_ng']),
                      ('mafft', cfg['mafft']),
                      ('baseline_score_source', cfg['baseline_score_source']),
                      ('aaindex1', str(Path(cfg['foldtree2_repo']) / 'foldtree2/config/aaindex1.csv'))):
        if path and Path(path).is_file():
            tool_sha[key] = digest(path)
    for name in ('hex2maffttext', 'maffttext2hex'):
        p = Path(cfg['foldtree2_repo']) / 'foldtree2/mafft_tools' / name
        if p.is_file():
            tool_sha[name] = digest(p)
    output = Path(args.output_dir)
    output.mkdir(parents=True, exist_ok=True)

    failures = []
    for family in families:
        entry = plan['families'][family]
        fam_dir = output / 'families' / family
        # cohort stage (deterministic from plan: aa.fasta + struct symlinks)
        cohort = fam_dir / 'cohort'
        cohort_sig = {'plan_sha256': plan_sha, 'family': family, 'stage': 'cohort'}
        if begin_stage(cohort, cohort_sig):
            cohort.mkdir(parents=True, exist_ok=True)
            (cohort / 'structs').mkdir(exist_ok=True)
            write_fasta(cohort / 'aa.fasta', entry['sequences'])
            for name, pdb in entry['structures'].items():
                target = cohort / 'structs' / (name + '.pdb')
                if not target.exists():
                    target.symlink_to(pdb)
                elif target.resolve() != Path(pdb).resolve():
                    raise ValueError(f'Recovery structure changed: {target}')
            complete_stage(cohort, cohort_sig, [cohort / 'aa.fasta'])
        for method in methods:
            dest = fam_dir / method
            signature = {'plan_sha256': plan_sha, 'family': family, 'method': method,
                         'knobs': knobs, 'bundle_sha256': bundle_sha, 'threads': threads,
                         'runner_sha256': runner_sha, 'tool_sha256': tool_sha}
            try:
                if method == 'AA':
                    infer_family_method(cfg, None, None, knobs, entry, family, method,
                                        dest, plan_sha, threads, signature)
                else:
                    infer_family_method(cfg, bundle, size, knobs, entry, family, method,
                                        dest, plan_sha, threads, signature)
                score_family_method(cfg, entry, family, method, dest, plan_sha, signature)
                print(f'OK {family} {method}', flush=True)
            except Exception as error:  # noqa: BLE001
                failures.append({'family': family, 'method': method, 'error': str(error)})
                print(f'FAIL {family} {method}: {error}', file=sys.stderr, flush=True)

    if args.aggregate:
        trial_methods = [m for m in methods if m != 'AA']
        aggregate(output, trial_methods)
    if failures:
        write_json(output / 'failures.json', failures)
        print(f'{len(failures)} failures -> {output / "failures.json"}', file=sys.stderr)
        return 1
    return 0


if __name__ == '__main__':
    sys.exit(main())