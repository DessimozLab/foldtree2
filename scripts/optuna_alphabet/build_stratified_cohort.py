#!/usr/bin/env python3
"""Build the stratified CATH+OMA cohort plan for remote_runner.

Cohort source: runs/optuna_alphabet/bench/bench_manifest.csv -- 200 v11
benchmark families (100 CATH + 100 OMA HOG), pre-quartiled 25 per
dataset x divergence-quartile cell. User directive 2026-12-17: CATH+OMA
families sampled across divergence quartiles with per-set/per-quartile
breakdowns; full 200 per trial with family-sharded eval (optuna_controller
evaluate_local). The legacy 25-family slice is frozen as one-time reference.

Inputs: family data copied from the Curnagl v11 bench results into
  runs/optuna_alphabet/stratified_cohort/family_data/<fid>/
    structs/*.pdb            per-taxon structures (plain or <acc>_<chain>)
    sequences.fasta          raw unaligned amino acids (preferred source)
    sequences.aligned.fa     gapped fallback (ungapped; family flagged)

Reuses build_local_cohort machinery via import with OUT monkeypatched to
this cohort's directory: taxonomy db, UniProt throttle/cache, resolve_family
validation (structures present, raw sequences gap-free, non-empty lineages),
schema_check. Stages: taxonomy | resolve | plan | leakage | check (all).

leakage: cross-checks cohort accessions against the training pool
(structalnfinal.h5 keys == encoded pool structures). User position: AFDB
cluster splitting makes structural homology leakage unlikely; this stage
measures accession overlap directly and reports it per family.
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import re
import sys
import time
import urllib.error
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / 'scripts' / 'optuna_alphabet'))
import build_local_cohort as bc  # noqa: E402  (import-safe: CLI behind __main__)

OUT = REPO / 'runs' / 'optuna_alphabet' / 'stratified_cohort'
bc.OUT = OUT  # redirect status/progress/caches into the new cohort dir
MANIFEST_CSV = REPO / 'runs' / 'optuna_alphabet' / 'bench' / 'bench_manifest.csv'
DATA_ROOT = OUT / 'family_data'
POOL_H5 = Path('/mnt/data2/datasets/foldtree2/structalnfinal.h5')  # symlink -> /mnt/data1
STRUCT_RE = re.compile(r'^(?P<acc>[A-Z0-9]{6,10}(?:-\d+)?)(?:_.+)?$')


def schema_check(plan):
    """Runner-contract validation (local variant: CATH/OMA ids + datasets;
    bc.schema_check hardcodes the legacy numeric-id/OMA_local/seed contract)."""
    cfg = plan['config']
    for key in ('foldtree2_repo', 'mafft', 'raxml_ng', 'mad', 'baseline_score_source'):
        if not cfg.get(key) or not Path(cfg[key]).exists():
            raise ValueError(f'config path missing/invalid: {key}={cfg.get(key)}')
    families = plan['families']
    if not isinstance(families, dict) or not families:
        raise ValueError('plan.families must be a non-empty object')
    if sorted(families) != plan['selection']['family_ids']:
        raise ValueError('selection family_ids disagree with families keys')
    for family_id, entry in families.items():
        if not entry.get('dataset'):
            raise ValueError(f'{family_id}: dataset missing')
        labels, sequences, structures, lineages = (entry['labels'], entry['sequences'],
                                                   entry['structures'], entry['lineages'])
        if not labels or set(labels) != set(sequences) or set(labels) != set(structures) \
                or set(labels) != set(lineages) or len(set(labels)) != len(labels):
            raise ValueError(f'{family_id}: labels/sequences/structures/lineages key mismatch')
        for label in labels:
            seq = sequences[label]
            if not seq or set(seq) - bc.ALLOWED_RESIDUES:
                raise ValueError(f'{family_id}/{label}: bad sequence')
            lin = lineages[label]
            if not isinstance(lin, list) or not lin or any(not item for item in lin):
                raise ValueError(f'{family_id}/{label}: empty lineage')
            pdb = Path(structures[label])
            if not pdb.is_file():
                raise ValueError(f'{family_id}/{label}: structure missing: {pdb}')


def log(msg):
    line = f'[{datetime.now(timezone.utc).isoformat(timespec="seconds")}] {msg}'
    with bc._progress_lock:
        print(line, flush=True)
        try:
            with open(OUT / 'progress.log', 'a') as fh:
                fh.write(line + '\n')
        except OSError:
            pass


def load_manifest():
    rows = {}
    with open(MANIFEST_CSV) as fh:
        for r in csv.DictReader(fh):
            rows[r['family']] = {'family': r['family'], 'dataset': r['dataset'],
                                 'divergence': float(r['divergence']),
                                 'quartile': r['quartile'], 'n_taxa': int(r['n_taxa'])}
    return rows


def discover(fid, data_root):
    """Data directory -> manifest-like family dict for bc.resolve_family."""
    directory = data_root / fid
    if not directory.is_dir():
        raise ValueError(f'family data directory missing: {directory}')
    structs = sorted((directory / 'structs').glob('*.pdb')) if (directory / 'structs').is_dir() else []
    if not structs:
        raise ValueError('no structs/*.pdb found')
    struct_accs = {}
    for pdb in structs:
        m = STRUCT_RE.match(pdb.stem)
        if not m:
            raise ValueError(f'unparsable structure filename: {pdb.name}')
        struct_accs.setdefault(m.group('acc'), str(pdb))
    # Sequence source: raw preferred; aligned ungapped as flagged fallback.
    raw, aligned = directory / 'sequences.fasta', directory / 'sequences.aligned.fa'
    if raw.is_file():
        records = bc.read_fasta(raw)
        source = 'raw_sequences.fasta'
    elif aligned.is_file():
        records = {k: v.replace('-', '') for k, v in bc.read_fasta(aligned).items()}
        source = 'aligned_ungapped_fallback'
    else:
        raise ValueError('no sequences.fasta or sequences.aligned.fa')
    if not records:
        raise ValueError('empty sequence file')
    labels = sorted(records)
    taxa, missing = [], []
    for label in labels:
        acc = label.split('|')[0]
        if acc in struct_accs:
            taxa.append({'label': label, 'accession': acc,
                         'pdb': os.path.relpath(struct_accs[acc], REPO)})
        else:
            missing.append(label)
    if missing:
        raise ValueError(f'{len(missing)} labels without structure: {missing[:3]}')
    extra = sorted(set(struct_accs) - {t['accession'] for t in taxa})
    rel_dir = os.path.relpath(directory, REPO)
    fam = {'family': fid, 'directory': rel_dir, 'taxa': taxa,
           'sequence_source_hint': source, 'extra_structures': extra}
    return fam


def resolve_one(helper, caches, fid, manifest_row):
    status_path = OUT / 'family_status' / f'{fid}.json'
    existing = bc.read_json(status_path)
    if existing and existing.get('status') == 'ok':
        return existing
    status = {'family': fid,
              'checked_at_utc': datetime.now(timezone.utc).isoformat(timespec='seconds')}
    try:
        fam = discover(fid, DATA_ROOT)
        status['sequence_source'] = fam['sequence_source_hint']
        if fam['extra_structures']:
            status['extra_structures'] = fam['extra_structures']
        if len(fam['taxa']) != manifest_row['n_taxa']:
            status['n_taxa_warning'] = f'data {len(fam["taxa"])} != manifest {manifest_row["n_taxa"]}'
        # Delegate validation + lineage resolution to the shared machinery.
        inner = bc.resolve_family(helper, caches, fam)
        status.update({k: v for k, v in inner.items() if k != 'family'})
    except (ValueError, FileNotFoundError, KeyError, urllib.error.HTTPError, OSError) as error:
        status.update(status='ineligible', reason=f'{type(error).__name__}: {error}')
    bc.write_json(status_path, status)
    caches.save()
    return status


def stage_resolve(helper, limit=0, only=None):
    manifest = load_manifest()
    fids = sorted(only) if only else sorted(manifest)
    if limit:
        fids = fids[:limit]
    caches = bc.LineageCaches(helper, OUT / 'taxonomy' / 'taxa.sqlite')
    t0 = time.time()
    done = 0
    with ThreadPoolExecutor(max_workers=4) as ex:
        futs = {ex.submit(resolve_one, helper, caches, fid, manifest[fid]): fid for fid in fids}
        for fut in futs:
            pass
        for fut, fid in ((f, fids[i]) for i, f in enumerate(futs)):
            try:
                st = fut.result()
            except Exception as error:  # resolve_one catches internally; belt-and-braces
                st = {'status': 'ineligible', 'reason': f'{type(error).__name__}: {error}'}
            done += 1
            log(f'resolve {done}/{len(fids)} {fid}: {st.get("status")} '
                f'({time.time() - t0:.0f}s)')
    ok = sum(1 for p in (OUT / 'family_status').glob('*.json')
             if bc.read_json(p).get('status') == 'ok')
    log(f'resolve complete: {ok} ok of {len(fids)} attempted')


def stage_plan():
    manifest = load_manifest()
    statuses = {p.stem: bc.read_json(p) for p in sorted((OUT / 'family_status').glob('*.json'))}
    eligible = sorted(fid for fid, s in statuses.items()
                      if s and s.get('status') == 'ok' and fid in manifest)
    if not eligible:
        raise SystemExit('no eligible families; run --stage resolve first')
    caches_data = bc.read_json(OUT / 'lineage_cache.json', {'by_accession': {}, 'by_taxid': {}})
    families, stratification, warnings = {}, {}, []
    for fid in eligible:
        fam = discover(fid, DATA_ROOT)
        status = statuses[fid]
        source_name, sequences = bc.resolve_sequences(fam)
        if source_name != status.get('sequence_source'):
            raise ValueError(f'{fid}: sequence source changed since resolve '
                             f'({status.get("sequence_source")} -> {source_name})')
        labels, structures, lineages = [], {}, {}
        for taxon in fam['taxa']:
            label = taxon['label']
            pdb = REPO / taxon['pdb']
            if not pdb.is_file():
                raise ValueError(f'{fid}/{label}: pdb vanished: {pdb}')
            hit = caches_data['by_accession'].get(taxon['accession'])
            if not hit:
                raise ValueError(f'{fid}/{label}: no cached lineage for {taxon["accession"]}')
            lineage = caches_data['by_taxid'].get(str(hit['taxid']))
            if not lineage:
                raise ValueError(f'{fid}/{label}: no cached lineage for taxid {hit["taxid"]}')
            labels.append(label)
            structures[label] = str(pdb.resolve())
            lineages[label] = [item for item in lineage.split(', ')]
            if not sequences.get(label):
                raise ValueError(f'{fid}/{label}: empty sequence')
        row = manifest[fid]
        families[fid] = {'dataset': row['dataset'], 'labels': labels,
                         'sequences': {l: sequences[l] for l in labels},
                         'structures': structures, 'lineages': lineages}
        stratification[fid] = {'dataset': row['dataset'], 'divergence': row['divergence'],
                               'quartile': row['quartile'], 'n_taxa_manifest': row['n_taxa'],
                               'sequence_source': status.get('sequence_source')}
        if status.get('n_taxa_warning'):
            warnings.append({'family': fid, **{'n_taxa': status['n_taxa_warning']}})
        if status.get('sequence_source') == 'aligned_ungapped_fallback':
            warnings.append({'family': fid, 'sequence_source': 'aligned_ungapped_fallback'})
    plan = {'config': {'foldtree2_repo': str(REPO), 'mafft': bc.TOOL_MAFFT,
                       'raxml_ng': bc.TOOL_RAXML, 'mad': bc.TOOL_MAD,
                       'baseline_score_source': str(bc.BASELINE_SCORE_SOURCE),
                       'device': bc.DEVICE},
            'families': families,
            'selection': {'source': 'bench_manifest.csv stratified 200 (user directive 2026-12-17)',
                          'n_requested': len(manifest), 'n_eligible': len(eligible),
                          'family_ids': eligible},
            'stratification': stratification}
    schema_check(plan)
    bc.write_json(OUT / 'plan.json', plan)
    ineligible = {fid: statuses[fid].get('reason', 'unknown')
                  for fid, s in statuses.items()
                  if s.get('status') != 'ok' and fid in manifest}
    report = {'built_at_utc': datetime.now(timezone.utc).isoformat(timespec='seconds'),
              'builder': {'path': str(Path(__file__).resolve()), 'sha256': bc.digest(__file__)},
              'manifest': {'path': str(MANIFEST_CSV), 'sha256': bc.digest(MANIFEST_CSV),
                           'n_families': len(manifest)},
              'counts': {'eligible': len(eligible), 'ineligible': len(ineligible)},
              'quartile_cells': {}, 'warnings': warnings,
              'ineligible_families': ineligible}
    for fid in eligible:
        cell = f"{stratification[fid]['dataset']}_{stratification[fid]['quartile']}"
        report['quartile_cells'][cell] = report['quartile_cells'].get(cell, 0) + 1
    bc.write_json(OUT / 'build_report.json', report)
    log(f'plan written: {len(eligible)} families, cells={report["quartile_cells"]}')


def stage_leakage():
    import h5py
    if not POOL_H5.is_file():
        raise SystemExit(f'pool h5 unreadable: {POOL_H5}')
    with h5py.File(POOL_H5, 'r', locking=False) as f:
        pool = {k for k in f.keys()}
    plan = bc.read_json(OUT / 'plan.json')
    per_family, total_taxa, total_overlap = {}, 0, 0
    for fid, entry in sorted(plan['families'].items()):
        accs = {label.split('|')[0] for label in entry['labels']}
        overlap = accs & pool
        per_family[fid] = {'n_taxa': len(accs), 'n_overlap': len(overlap),
                           'overlap_frac': round(len(overlap) / len(accs), 3) if accs else None}
        total_taxa += len(accs)
        total_overlap += len(overlap)
    report = {'pool_h5': str(POOL_H5), 'pool_keys': len(pool),
              'n_families': len(per_family),
              'summary': {'total_taxa': total_taxa, 'total_overlap': total_overlap,
                          'overlap_frac': round(total_overlap / total_taxa, 4) if total_taxa else None,
                          'families_with_overlap': sum(1 for v in per_family.values() if v['n_overlap'])},
              'per_family': per_family}
    bc.write_json(OUT / 'leakage_report.json', report)
    log(f'leakage: {report["summary"]}')


def stage_check():
    manifest = load_manifest()
    plan = bc.read_json(OUT / 'plan.json')
    schema_check(plan)
    cells = {}
    for fid, st in plan['stratification'].items():
        key = f"{st['dataset']}_{st['quartile']}"
        cells[key] = cells.get(key, 0) + 1
    print(json.dumps({'n_families': len(plan['families']), 'cells': cells,
                      'manifest_n': len(manifest)}, indent=2))


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--stage', default='all',
                    choices=['all', 'taxonomy', 'resolve', 'plan', 'leakage', 'check'])
    ap.add_argument('--limit', type=int, default=0)
    ap.add_argument('--only', default='', help='comma-separated family ids')
    args = ap.parse_args()
    only = [f.strip() for f in args.only.split(',') if f.strip()]
    OUT.mkdir(parents=True, exist_ok=True)
    helper = bc.load_helper()
    stages = ['taxonomy', 'resolve', 'plan', 'leakage', 'check'] if args.stage == 'all' else [args.stage]
    for stage in stages:
        log(f'== stage {stage} ==')
        if stage == 'taxonomy':
            bc.ensure_taxonomy(helper)
        elif stage == 'resolve':
            stage_resolve(helper, limit=args.limit, only=only or None)
        elif stage == 'plan':
            stage_plan()
        elif stage == 'leakage':
            stage_leakage()
        elif stage == 'check':
            stage_check()


if __name__ == '__main__':
    main()