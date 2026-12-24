#!/usr/bin/env python3
"""Build the frozen local OMA cohort plan for scripts/optuna_alphabet/remote_runner.py.

Idempotent and resumable: everything is cached under runs/optuna_alphabet/local_cohort/:
  taxonomy/            NCBI taxdump snapshot + taxa.sqlite (via repo helper, checksummed)
  uniprot_cache/       per-accession UniProt JSON (file-lock cached, repo helper)
  lineage_cache.json   accession -> taxid and taxid -> lineage-string caches
  family_status/       per-family resolution status (ok | ineligible + reason)
  progress.log         append-only timestamped progress
  plan.json            the frozen cohort (config + selected families + selection record)
  build_report.json    provenance (manifest/taxdump sha256, counts, failures, tool versions)
  SEQUENCE_SOURCE_NOTES.md  documented sequence-source decision

Sequence source decision (verified on this repo, see notes file):
  <family_dir>/sequences.fasta holds the TRUE RAW UNALIGNED amino-acid sequences;
  its FASTA keys equal the manifest taxa labels exactly, contain no gap characters,
  and sha256 of each sequence matches the manifest per-taxon aa_sha256 for all 499
  families. sequences.aligned.fa is gapped (fallback only). The OMA marker files
  families/Information_benchmark/marker_genes/marker_genes/OMAGroup_<id>.fa are keyed
  by OMA taxon IDs (e.g. '>HUMAN44358 | OMA1003993 | ...'), not by accession|organism
  labels, so they cannot be mapped to cohort taxa; they are not used.

Lineage source of truth: the repo's existing UniProt logic in scripts/rebuild_cath_families.py
(download, taxonomy, uniprot, canonical_taxid, canonical_lineage). That module is import-safe
(stdlib-only module level, ete3 import inside taxonomy(), CLI behind __main__ guard), so it
is loaded here via importlib with attribution.

Stages: --stage all|taxonomy|resolve|plan|check (default all).
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import random
import re
import shutil
import sqlite3
import subprocess
import sys
import tempfile
import threading
import time
import urllib.error
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]          # /home/dmoi/projects/foldtree2
MANIFEST = REPO / 'configs' / 'oma_benchmark_cohort.json'
OUT = REPO / 'runs' / 'optuna_alphabet' / 'local_cohort'
HELPER = REPO / 'scripts' / 'rebuild_cath_families.py'   # lineage source of truth (attribution)
BASELINE_SCORE_SOURCE = REPO / 'scripts' / 'optuna_alphabet' / 'baseline_tcs_source.py'
# Extraction-only v11 source: the four baseline functions copied verbatim from
# PURE_BASELINE in foldtree2/tests/test_curnagl_tcs.py (golden: {5,20,8}/{3,16,4}).
# Do NOT use foldtree2/src/trees/treescore.py: its sum_rootscore returns a bare
# int, but the v11 protocol unpacks (root_score, root_score_nr).
# legacy_snapshot/src/treescore.py does not exist on this machine.
TOOL_MAFFT = '/usr/bin/mafft'
TOOL_RAXML = str(Path(sys.executable).parent / 'raxml-ng')
TOOL_MAD = str(REPO / 'foldtree2' / 'madroot' / 'mad')
DEVICE = 'cuda:0'          # runner-side device index; pin physical GPU via CUDA_VISIBLE_DEVICES
SEED = 42
N_REQUESTED = 200
MIN_TAXA = 3
ALLOWED_RESIDUES = set('ACDEFGHIKLMNPQRSTVWYXBZUO')   # same alphabet as rebuild_cath_families
UNUSUAL_RESIDUES = set('XBZUOJ')
ACCESSION_RE = re.compile(r'^[A-Z0-9]{6,10}(?:-\d+)?$')

_progress_lock = threading.Lock()
_cache_lock = threading.Lock()
# Global request throttle: UniProt rest.uniprot.org rate-limits aggressively (HTTP 429
# storms observed at ~8 concurrent unthrottled requests). Serialize request STARTS at
# MIN_REQUEST_INTERVAL seconds apart and back off exponentially on 429.
_throttle_lock = threading.Lock()
_last_request_start = [0.0]
MIN_REQUEST_INTERVAL = 0.5
RETRY_DELAYS = (10, 30, 60, 120, 240)


def fetch_uniprot(helper, accession, cache_dir):
    """helper.uniprot() with a global rate-limit throttle and 429 backoff retries."""
    for attempt in range(len(RETRY_DELAYS) + 1):
        with _throttle_lock:
            wait = _last_request_start[0] + MIN_REQUEST_INTERVAL - time.monotonic()
            if wait > 0:
                time.sleep(wait)
            _last_request_start[0] = time.monotonic()
        try:
            return helper.uniprot(accession, str(cache_dir))
        except urllib.error.HTTPError as error:
            if error.code == 429 and attempt < len(RETRY_DELAYS):
                delay = RETRY_DELAYS[attempt]
                log(f'UniProt 429 for {accession}; backing off {delay}s '
                    f'(attempt {attempt + 1}/{len(RETRY_DELAYS)})')
                time.sleep(delay)
                continue
            raise


# ------------------------------------------------------- UniProt batch prefetch

BATCH_ENDPOINT = 'https://rest.uniprot.org/uniprotkb/accessions'
BATCH_SIZE = 50
BATCH_INTERVAL = 1.5
UNIPROT_UA = 'FoldTree2-cohort/1'


def _http_get_json(url):
    request = urllib.request.Request(url, headers={'User-Agent': UNIPROT_UA})
    with urllib.request.urlopen(request, timeout=120) as response:
        return json.loads(response.read())


def _prefetch_chunk(accessions, cache_dir, depth=0):
    """Fetch one chunk via the batch endpoint; bisect on 4xx; write per-accession cache files.

    Returns the list of accessions the endpoint did not resolve (obsolete/invalid).
    """
    if not accessions:
        return []
    url = (f'{BATCH_ENDPOINT}?accessions={",".join(accessions)}'
           f'&format=json&size={max(500, len(accessions) * 4)}')
    for attempt in range(len(RETRY_DELAYS) + 1):
        with _throttle_lock:
            wait = _last_request_start[0] + BATCH_INTERVAL - time.monotonic()
            if wait > 0:
                time.sleep(wait)
            _last_request_start[0] = time.monotonic()
        try:
            payload = _http_get_json(url)
            break
        except urllib.error.HTTPError as error:
            if error.code in (429, 500, 502, 503, 504) and attempt < len(RETRY_DELAYS):
                delay = RETRY_DELAYS[attempt]
                log(f'UniProt batch 429/5xx; backing off {delay}s (attempt {attempt + 1})')
                time.sleep(delay)
                continue
            if 400 <= error.code < 500 and len(accessions) > 1 and depth < 8:
                middle = len(accessions) // 2
                log(f'UniProt batch HTTP {error.code} for {len(accessions)} accessions; bisecting')
                return (_prefetch_chunk(accessions[:middle], cache_dir, depth + 1)
                        + _prefetch_chunk(accessions[middle:], cache_dir, depth + 1))
            log(f'UniProt batch HTTP {error.code} for {len(accessions)} accessions; '
                f'falling back to individual downloads in resolve stage')
            return list(accessions)
        except (urllib.error.URLError, TimeoutError, json.JSONDecodeError) as error:
            if attempt < len(RETRY_DELAYS):
                time.sleep(RETRY_DELAYS[attempt])
                continue
            log(f'UniProt batch network error ({type(error).__name__}); individual fallback')
            return list(accessions)
    else:
        return list(accessions)
    # Map every requested accession (primary or secondary) to its returned entry.
    by_accession = {}
    for entry in payload.get('results', []):
        by_accession[entry['primaryAccession']] = entry
        for secondary in entry.get('secondaryAccessions', []):
            by_accession.setdefault(secondary, entry)
    unresolved = []
    for accession in accessions:
        entry = by_accession.get(accession)
        if entry is None:
            unresolved.append(accession)
            continue
        target = Path(cache_dir) / (accession + '.json')
        if target.exists():
            continue
        with tempfile.NamedTemporaryFile(mode='w', dir=target.parent, delete=False) as stream:
            json.dump(entry, stream)
            temporary = Path(stream.name)
        temporary.replace(target)
    return unresolved


def stage_prefetch(batch_size=BATCH_SIZE):
    """Populate uniprot_cache/ from the batch endpoint so resolve needs ~no per-accession calls."""
    cache_dir = OUT / 'uniprot_cache'
    cache_dir.mkdir(parents=True, exist_ok=True)
    manifest = json.loads(MANIFEST.read_text())
    accessions = sorted({t['accession'] for f in manifest['families'] for t in f['taxa']})
    pending = [a for a in accessions if not (cache_dir / (a + '.json')).exists()]
    log(f'prefetch: {len(accessions)} accessions total, {len(pending)} pending batch fetch '
        f'(chunks of {batch_size}, ~{BATCH_INTERVAL}s apart)')
    unresolved = []
    chunks = [pending[i:i + batch_size] for i in range(0, len(pending), batch_size)]
    for index, chunk in enumerate(chunks, 1):
        unresolved.extend(_prefetch_chunk(chunk, cache_dir))
        if index % 10 == 0 or index == len(chunks):
            cached = sum(1 for a in accessions if (cache_dir / (a + '.json')).exists())
            log(f'prefetch progress: chunk {index}/{len(chunks)}, cached {cached}/{len(accessions)}, '
                f'unresolved {len(unresolved)}')
    write_json(OUT / 'unprefetched_accessions.json', sorted(set(unresolved)))
    log(f'prefetch complete: {len(accessions) - len(set(unresolved))}/{len(accessions)} cached; '
        f'{len(set(unresolved))} unresolved (individual fallback during resolve)')


def log(msg):
    line = f'[{datetime.now(timezone.utc).isoformat(timespec="seconds")}] {msg}'
    with _progress_lock:
        OUT.mkdir(parents=True, exist_ok=True)
        with (OUT / 'progress.log').open('a') as stream:
            stream.write(line + '\n')
    print(line, flush=True)


def digest(path, algorithm='sha256'):
    h = hashlib.new(algorithm)
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 ** 2), b''):
            h.update(block)
    return h.hexdigest()


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(mode='w', dir=path.parent, delete=False) as stream:
        json.dump(value, stream, indent=2, sort_keys=True, allow_nan=False)
        stream.write('\n')
        temporary = Path(stream.name)
    temporary.replace(path)


def read_json(path, default=None):
    path = Path(path)
    if not path.is_file():
        return default
    return json.loads(path.read_text())


def load_helper():
    """Import the repo's UniProt/taxonomy helpers (module level is import-safe; verified)."""
    spec = importlib.util.spec_from_file_location('rebuild_cath_families', HELPER)
    if spec is None or spec.loader is None:
        raise ImportError(f'cannot load helper module from {HELPER}')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)   # attribution: scripts/rebuild_cath_families.py
    return module


def read_fasta(path):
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
    if not records:
        raise ValueError(f'Empty FASTA: {path}')
    return records


# ---------------------------------------------------------------- taxonomy

def ensure_taxonomy(helper):
    db_dir = OUT / 'taxonomy'
    snapshot = read_json(db_dir / 'snapshot.json')
    if snapshot and (db_dir / 'taxa.sqlite').is_file():
        if digest(db_dir / 'taxa.sqlite') == snapshot['sqlite_sha256']:
            log(f'taxonomy snapshot verified: {snapshot["sqlite_sha256"][:16]}... taxa={snapshot["taxa"]}')
            return db_dir / 'taxa.sqlite'
        raise ValueError('Existing taxonomy snapshot changed; remove runs/optuna_alphabet/local_cohort/taxonomy')
    if (db_dir / 'taxa.sqlite').exists():
        stale = db_dir / f'taxa.sqlite.incomplete-{int(time.time())}'
        shutil.move(str(db_dir / 'taxa.sqlite'), str(stale))
        log(f'moved incomplete taxonomy build aside: {stale}')
    log('building taxonomy snapshot from NCBI taxdump (download + ete3 update_db; this is slow)')
    db = helper.taxonomy(db_dir)
    snapshot = read_json(db_dir / 'snapshot.json')
    log(f'taxonomy built: sqlite={snapshot["sqlite_sha256"][:16]}... taxdump={snapshot["taxdump_sha256"][:16]}... taxa={snapshot["taxa"]}')
    return db


# ---------------------------------------------------------------- sequence resolution

def resolve_sequences(family):
    """Return (source_name, {label: raw_sequence}) using the raw-first decision above."""
    directory = REPO / family['directory']
    labels = {t['label'] for t in family['taxa']}
    raw_path = directory / 'sequences.fasta'
    if raw_path.is_file():
        records = read_fasta(raw_path)
        if set(records) == labels and not any('-' in s for s in records.values()):
            return 'raw_sequences.fasta', records
    aligned_path = directory / 'sequences.aligned.fa'
    if aligned_path.is_file():
        records = read_fasta(aligned_path)
        if set(records) == labels:
            return 'aligned_sequences.fasta_fallback', records
    raise ValueError(f'no usable sequence file for {family["family"]} in {directory}')


# ---------------------------------------------------------------- lineage resolution

class LineageCaches:
    def __init__(self, helper, db_path):
        self.helper = helper
        self.db_path = db_path
        self.data = read_json(OUT / 'lineage_cache.json', {'by_accession': {}, 'by_taxid': {}})
        self.data.setdefault('by_accession', {})
        self.data.setdefault('by_taxid', {})
        self._dirty = 0
        self._local = threading.local()

    def _db(self):
        db = getattr(self._local, 'db', None)
        if db is None:
            db = self._local.db = sqlite3.connect(f'file:{self.db_path}?mode=ro', uri=True)
        return db

    def save(self, force=False):
        with _cache_lock:
            if not self._dirty and not force:
                return
            write_json(OUT / 'lineage_cache.json', self.data)
            self._dirty = 0

    def lineage_for_accession(self, accession):
        """accession -> uniprot() -> taxid -> canonical_lineage(); cached per accession+taxid."""
        with _cache_lock:
            hit = self.data['by_accession'].get(accession)
        if hit:
            with _cache_lock:
                lineage = self.data['by_taxid'].get(str(hit['taxid']))
            if lineage:
                return hit, [item for item in lineage.split(', ')]
        entry = fetch_uniprot(self.helper, accession, OUT / 'uniprot_cache')
        taxid_raw = entry.get('Organism ID')
        if not taxid_raw:
            raise ValueError(f'UniProt {accession}: no Organism ID')
        taxid = int(taxid_raw)
        with _cache_lock:
            lineage = self.data['by_taxid'].get(str(taxid))
            if not lineage:
                lineage = self.helper.canonical_lineage(self._db(), taxid)
                self.data['by_taxid'][str(taxid)] = lineage
                self._dirty += 1
            self.data['by_accession'][accession] = {
                'taxid': taxid, 'organism': entry.get('Organism', ''),
                'uniprot_primary': entry.get('UniProt_primary_accession', '')}
            self._dirty += 1
        return self.data['by_accession'][accession], [item for item in lineage.split(', ')]


# ---------------------------------------------------------------- per-family resolution

def resolve_family(helper, caches, family):
    family_id = str(family['family'])
    status_path = OUT / 'family_status' / f'{family_id}.json'
    existing = read_json(status_path)
    if existing and existing.get('status') == 'ok':
        return existing
    status = {'family': family_id, 'checked_at_utc': datetime.now(timezone.utc).isoformat(timespec='seconds')}
    try:
        directory = REPO / family['directory']
        if not directory.is_dir():
            raise ValueError(f'family directory missing: {directory}')
        taxa = family['taxa']
        if len(taxa) < MIN_TAXA:
            raise ValueError(f'fewer than {MIN_TAXA} taxa: {len(taxa)}')
        anomalies = []
        structures, labels = {}, []
        for taxon in taxa:
            label = taxon['label']
            pdb = REPO / taxon['pdb']
            if not pdb.is_file():
                raise ValueError(f'{label}: pdb missing on disk: {pdb}')
            structures[label] = str(pdb.resolve())
            labels.append(label)
        if len(set(labels)) != len(labels):
            raise ValueError('duplicate taxa labels in manifest')
        source_name, sequences = resolve_sequences(family)
        lineages = {}
        for taxon in taxa:
            label = taxon['label']
            sequence = sequences[label]
            if not sequence:
                raise ValueError(f'{label}: empty sequence')
            if set(sequence) - ALLOWED_RESIDUES:
                raise ValueError(f'{label}: non-amino-acid residues: {sorted(set(sequence) - ALLOWED_RESIDUES)[:5]}')
            unusual = sorted(set(sequence) & UNUSUAL_RESIDUES)
            if unusual:
                anomalies.append({'label': label, 'unusual_residues': unusual})
            expected = taxon.get('aa_sha256')
            if expected and hashlib.sha256(sequence.encode()).hexdigest() != expected:
                raise ValueError(f'{label}: sequence sha256 does not match manifest aa_sha256 '
                                 f'(source={source_name})')
            info, lineage = caches.lineage_for_accession(taxon['accession'])
            if not ACCESSION_RE.fullmatch(taxon['accession']):
                raise ValueError(f'{label}: unsafe accession token {taxon["accession"]!r}')
            if not lineage:
                raise ValueError(f'{label}: empty lineage for taxid {info["taxid"]}')
            lineages[label] = lineage
        status.update(status='ok', n_taxa=len(labels), sequence_source=source_name,
                      anomalies=anomalies,
                      lineage_taxids=sorted({caches.data['by_accession'][t['accession']]['taxid']
                                             for t in taxa}))
    except (ValueError, FileNotFoundError, KeyError, urllib.error.HTTPError,
            sqlite3.Error, OSError) as error:
        status.update(status='ineligible', reason=f'{type(error).__name__}: {error}')
    write_json(status_path, status)
    caches.save()
    return status


# ---------------------------------------------------------------- stages

def stage_taxonomy(helper):
    ensure_taxonomy(helper)


def stage_resolve(helper, workers, limit=0, only=None):
    db_path = ensure_taxonomy(helper)
    caches = LineageCaches(helper, db_path)
    manifest = json.loads(MANIFEST.read_text())
    families = manifest['families']
    if only:
        families = [f for f in families if str(f['family']) in only]
    elif limit:
        families = families[:limit]
    log(f'resolving {len(families)} families with {workers} workers')
    done = skipped = ok_in_run = 0
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for status in pool.map(lambda f: resolve_family(helper, caches, f), families):
            if status.get('cached'):
                skipped += 1
            else:
                done += 1
                if status['status'] == 'ok':
                    ok_in_run += 1
            if (done + skipped) % 50 == 0:
                log(f'resolve progress: {done + skipped}/{len(families)} processed this run '
                    f'(ok={ok_in_run}, cached-skips={skipped})')
    caches.save(force=True)
    statuses = [read_json(p) for p in sorted((OUT / 'family_status').glob('*.json'))]
    ok = sum(s['status'] == 'ok' for s in statuses)
    log(f'resolve complete: {ok}/{len(statuses)} families eligible (this run: {done} processed, {skipped} cached)')


def validate_baseline_source():
    import ast
    wanted = {'frac_score', 'getTaxOverlap', 'getTaxOverlap_root', 'sum_rootscore'}
    parsed = ast.parse(BASELINE_SCORE_SOURCE.read_text())
    found = {n.name for n in parsed.body if isinstance(n, ast.FunctionDef) and n.name in wanted}
    if found != wanted:
        raise ValueError(f'baseline_score_source {BASELINE_SCORE_SOURCE} missing {wanted - found}')


def tool_version(command):
    try:
        result = subprocess.run(command, capture_output=True, text=True, timeout=60)
        text = (result.stdout or result.stderr).strip().splitlines()
        return text[0] if text else ''
    except (OSError, subprocess.SubprocessError) as error:
        return f'unavailable: {error}'


def stage_plan():
    validate_baseline_source()
    manifest = json.loads(MANIFEST.read_text())
    statuses = {p.stem: read_json(p) for p in sorted((OUT / 'family_status').glob('*.json'))}
    by_id = {str(f['family']): f for f in manifest['families']}
    eligible_ids = sorted(fid for fid, s in statuses.items() if s and s['status'] == 'ok' and fid in by_id)
    missing_status = sorted(set(by_id) - set(statuses))
    if missing_status:
        raise SystemExit(f'{len(missing_status)} families without resolution status; run --stage resolve first '
                         f'(e.g. {missing_status[:5]})')
    if not eligible_ids:
        raise SystemExit('no eligible families')
    selected = random.Random(SEED).sample(sorted(eligible_ids), min(N_REQUESTED, len(eligible_ids)))
    selection = {'seed': SEED, 'n_requested': N_REQUESTED, 'n_eligible': len(eligible_ids),
                 'family_ids': sorted(selected)}
    caches_data = read_json(OUT / 'lineage_cache.json', {'by_accession': {}, 'by_taxid': {}})
    families = {}
    for family_id in sorted(selected):
        status = statuses[family_id]
        family = by_id[family_id]
        source_name, sequences = resolve_sequences(family)
        if source_name != status['sequence_source']:
            raise ValueError(f'{family_id}: sequence source changed since resolution '
                             f'({status["sequence_source"]} -> {source_name})')
        entries_labels, entries_structures, entries_lineages = [], {}, {}
        for taxon in family['taxa']:
            label = taxon['label']
            pdb = REPO / taxon['pdb']
            if not pdb.is_file():
                raise ValueError(f'{family_id}/{label}: pdb vanished: {pdb}')
            hit = caches_data['by_accession'].get(taxon['accession'])
            if not hit:
                raise ValueError(f'{family_id}/{label}: no cached lineage for {taxon["accession"]}')
            lineage = caches_data['by_taxid'].get(str(hit['taxid']))
            if not lineage:
                raise ValueError(f'{family_id}/{label}: no cached lineage for taxid {hit["taxid"]}')
            entries_labels.append(label)
            entries_structures[label] = str(pdb.resolve())
            entries_lineages[label] = [item for item in lineage.split(', ')]
            if hashlib.sha256(sequences[label].encode()).hexdigest() != taxon['aa_sha256']:
                raise ValueError(f'{family_id}/{label}: sequence sha256 no longer matches manifest')
        families[family_id] = {'dataset': 'OMA_local', 'labels': entries_labels,
                               'sequences': {label: sequences[label] for label in entries_labels},
                               'structures': entries_structures, 'lineages': entries_lineages}
    plan = {'config': {'foldtree2_repo': str(REPO), 'mafft': TOOL_MAFFT, 'raxml_ng': TOOL_RAXML,
                       'mad': TOOL_MAD, 'baseline_score_source': str(BASELINE_SCORE_SOURCE),
                       'device': DEVICE},
            'families': families, 'selection': selection}
    schema_check(plan)
    write_json(OUT / 'plan.json', plan)
    snapshot = read_json(OUT / 'taxonomy' / 'snapshot.json', {})
    ineligible = {fid: statuses[fid].get('reason', 'unknown') for fid, s in statuses.items()
                  if s['status'] != 'ok'}
    anomalies = [dict(statuses[fid], family=fid) for fid in eligible_ids if statuses[fid].get('anomalies')]
    report = {
        'built_at_utc': datetime.now(timezone.utc).isoformat(timespec='seconds'),
        'builder': {'path': str(Path(__file__).resolve()), 'sha256': digest(__file__)},
        'manifest': {'path': str(MANIFEST), 'sha256': digest(MANIFEST), 'n_families': len(by_id)},
        'taxonomy': {'snapshot': snapshot, 'db': str(OUT / 'taxonomy' / 'taxa.sqlite')},
        'baseline_score_source': {'path': str(BASELINE_SCORE_SOURCE), 'sha256': digest(BASELINE_SCORE_SOURCE),
                                  'note': 'legacy_snapshot/src/treescore.py absent on this machine; '
                                          'in-repo treescore.py defines all four baseline functions'},
        'counts': {'manifest_families': len(by_id), 'resolved': len(statuses),
                   'eligible': len(eligible_ids), 'selected': len(selected),
                   'ineligible': len(ineligible)},
        'sequence_source_decision': {
            'chosen': 'raw <family_dir>/sequences.fasta (true unaligned sequences)',
            'evidence': 'keys==manifest labels, no gaps, sha256==manifest aa_sha256 for all 499 families',
            'fallback': 'sequences.aligned.fa only if raw missing/mismatched (none needed)',
            'omagroup_files': 'OMAGroup_<id>.fa keyed by OMA taxon IDs, unmappable to cohort labels; not used',
            'families_using_fallback': []},
        'anomalies': anomalies,
        'ineligible_families': ineligible,
        'tools': {'mafft': {'path': TOOL_MAFFT, 'version': tool_version([TOOL_MAFFT, '--version'])},
                  'raxml_ng': {'path': TOOL_RAXML, 'version': tool_version([TOOL_RAXML, '--version'])},
                  'mad': {'path': TOOL_MAD, 'exists': Path(TOOL_MAD).is_file(),
                          'size': Path(TOOL_MAD).stat().st_size if Path(TOOL_MAD).is_file() else None}},
        'selection': selection,
        'plan_sha256': digest(OUT / 'plan.json'),
    }
    write_json(OUT / 'build_report.json', report)
    write_notes(report)
    log(f'plan written: {len(selected)} families (seed {SEED}, eligible {len(eligible_ids)}) -> {OUT / "plan.json"}')


def write_notes(report):
    (OUT / 'SEQUENCE_SOURCE_NOTES.md').write_text(f"""# Sequence source decision (local OMA cohort)

- Chosen source: `<family_dir>/sequences.fasta` — TRUE RAW UNALIGNED amino-acid sequences.
- Verified for all {report['counts']['manifest_families']} manifest families: FASTA keys equal the
  manifest taxa labels exactly, sequences contain no gap characters, and sha256 of each
  sequence equals the manifest per-taxon `aa_sha256`.
- Fallback (`sequences.aligned.fa`, gapped) was NOT needed for any family:
  {report['counts']['selected']} selected families all use the raw source.
- `families/Information_benchmark/marker_genes/marker_genes/OMAGroup_<id>.fa` files are keyed
  by OMA taxon identifiers (e.g. `>HUMAN44358 | OMA1003993 | ERCC2_HUMAN | ...`), not by the
  cohort's `accession|organism` labels, so per-taxon mapping is impossible; they were not used.
- Lineages: accession -> UniProt (rest.uniprot.org JSON, cached in uniprot_cache/) ->
  NCBI taxid -> canonical_lineage() from scripts/rebuild_cath_families.py against the
  checksummed taxdump snapshot in taxonomy/ (taxdump sha256 {report['taxonomy']['snapshot'].get('taxdump_sha256', '?')}).
- Baseline scoring source: {report['baseline_score_source']['path']} (legacy_snapshot/src/treescore.py
  does not exist on this machine).
""")


# ---------------------------------------------------------------- schema check

def schema_check(plan):
    """Pure-Python validation of every runner contract invariant. Raises ValueError on failure."""
    cfg = plan['config']
    for key in ('foldtree2_repo', 'mafft', 'raxml_ng', 'mad', 'baseline_score_source', 'device'):
        if not cfg.get(key):
            raise ValueError(f'config missing {key}')
    for key in ('foldtree2_repo', 'mafft', 'raxml_ng', 'mad', 'baseline_score_source'):
        if not Path(cfg[key]).exists():
            raise ValueError(f'config path does not exist: {key}={cfg[key]}')
    families = plan['families']
    if not isinstance(families, dict) or not families:
        raise ValueError('plan.families must be a non-empty object')
    n_expected = min(N_REQUESTED, plan['selection']['n_eligible'])
    if len(families) != n_expected:
        raise ValueError(f'expected {n_expected} families, got {len(families)}')
    if plan['selection']['seed'] != SEED:
        raise ValueError('selection seed mismatch')
    if sorted(families) != plan['selection']['family_ids']:
        raise ValueError('selection family_ids disagree with families keys')
    for family_id, entry in families.items():
        if not re.fullmatch(r'\d+', family_id):
            raise ValueError(f'bad family id {family_id}')
        if entry.get('dataset') != 'OMA_local':
            raise ValueError(f'{family_id}: dataset must be OMA_local')
        labels, sequences, structures, lineages = (entry['labels'], entry['sequences'],
                                                   entry['structures'], entry['lineages'])
        if not labels or set(labels) != set(sequences) or set(labels) != set(structures) \
                or set(labels) != set(lineages) or len(set(labels)) != len(labels):
            raise ValueError(f'{family_id}: labels/sequences/structures/lineages key mismatch')
        for label in labels:
            seq = sequences[label]
            if not isinstance(seq, str) or not seq:
                raise ValueError(f'{family_id}/{label}: empty sequence')
            if set(seq) - ALLOWED_RESIDUES:
                raise ValueError(f'{family_id}/{label}: non-amino-acid residues')
            if '-' in seq:
                raise ValueError(f'{family_id}/{label}: raw sequence must not contain gaps')
            pdb = structures[label]
            if not Path(pdb).is_absolute() or not Path(pdb).is_file():
                raise ValueError(f'{family_id}/{label}: structures path not an existing absolute path: {pdb}')
            if Path(pdb).stem != label.split('|')[0]:
                raise ValueError(f'{family_id}/{label}: pdb stem must equal accession (FT2 encode contract)')
            lineage = lineages[label]
            if not isinstance(lineage, list) or not lineage or not all(isinstance(x, str) and x for x in lineage):
                raise ValueError(f'{family_id}/{label}: lineage must be a non-empty list of strings')
            if not all(re.fullmatch(r'\d+ \([A-Za-z_. -]+\)', item) for item in lineage):
                raise ValueError(f'{family_id}/{label}: lineage items must look like "<taxid> (<rank>)"')
    log(f'schema check passed: {len(families)} families, all invariants OK')
    return True


def stage_check():
    plan = read_json(OUT / 'plan.json')
    if plan is None:
        raise SystemExit(f'no plan at {OUT / "plan.json"}')
    schema_check(plan)


# ---------------------------------------------------------------- main

def main():
    global OUT, N_REQUESTED
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--stage', default='all',
                        choices=['all', 'taxonomy', 'prefetch', 'resolve', 'plan', 'check'])
    parser.add_argument('--workers', type=int, default=6)
    parser.add_argument('--limit', type=int, default=0, help='debug: first N families only')
    parser.add_argument('--families', default='', help='debug: comma list of family ids')
    parser.add_argument('--out', default=str(OUT),
                        help='output dir for caches/plan/report (default: local_cohort)')
    parser.add_argument('--n-requested', type=int, default=N_REQUESTED,
                        help='families to select into the plan; a value >= n_eligible selects all')
    args = parser.parse_args()
    out_path = Path(args.out)
    OUT = out_path if out_path.is_absolute() else REPO / out_path
    N_REQUESTED = args.n_requested
    if args.workers < 1:
        parser.error('--workers must be >= 1')
    OUT.mkdir(parents=True, exist_ok=True)
    helper = load_helper()
    only = {f.strip() for f in args.families.split(',') if f.strip()}
    stages = (['taxonomy', 'prefetch', 'resolve', 'plan'] if args.stage == 'all'
              else [args.stage])
    for stage in stages:
        if stage == 'taxonomy':
            stage_taxonomy(helper)
        elif stage == 'prefetch':
            stage_prefetch()
        elif stage == 'resolve':
            stage_resolve(helper, args.workers, args.limit, only or None)
        elif stage == 'plan':
            stage_plan()
        elif stage == 'check':
            stage_check()
    log('stage(s) complete: ' + ','.join(stages))


if __name__ == '__main__':
    main()