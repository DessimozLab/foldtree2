#!/usr/bin/env python
"""Compare foldtree2 training runs from text logs or TensorBoard event dirs.

Usage:
    python scripts/compare_training_logs.py PATH [PATH ...] [--json OUT.json]
                                             [--compare-section N]

PATH is either:
  - a training .log text file (epoch blocks written by learn_monodecoder), or
  - a directory containing events.out.tfevents.* (TensorBoard scalars).
Prefix a path with NAME= to override the display label.

Text logs may contain SEVERAL concatenated runs: when epoch numbering
restarts (an epoch marker <= the previous one), a new section starts
(e.g. a resumed run appended to the same log). Each section is summarized
and labeled "NAME §k". The side-by-side val-AA-accuracy table compares
section 1 of each run by default (--compare-section N selects another).

Epoch convention for tfevents: step 0 == epoch 1 (verified against the
baseline_40char_nb run1 text log).
"""

import argparse
import glob
import json
import os
import re
import sys

# ---------------------------------------------------------------- text logs

EPOCH_MARKER = re.compile(r'^Epoch (\d+):', re.M)

TEXT_PATTERNS = {
    'train': (r'Train - AA Loss: ([\d.eE+-]+), Edge Loss: ([\d.eE+-]+), VQ Loss: ([\d.eE+-]+)',
              ('train_aa', 'train_edge', 'train_vq')),
    'train_logit': (r'Train - Angles.*?Logit Loss: ([\d.eE+-]+)', ('train_logit',)),
    'val': (r'Val\s+- AA Loss: ([\d.eE+-]+), Edge Loss: ([\d.eE+-]+), VQ Loss: ([\d.eE+-]+)',
            ('val_aa', 'val_edge', 'val_vq')),
    'val_acc': (r'Val\s+- AA Accuracy: ([\d.eE+-]+)\s*%', ('val_acc',)),
    'val_logit': (r'Val\s+- Angles.*?Logit Loss: ([\d.eE+-]+)', ('val_logit',)),
    'totals': (r'Train Total Loss: ([\d.eE+-]+), Val Total Loss: ([\d.eE+-]+), LR: ([\d.eE+-]+)',
               ('train_total', 'val_total', 'lr')),
    'commit': (r'Commitment Cost: ([\d.eE+-]+)', ('commitment',)),
}


def parse_text_log(path):
    """-> list of sections; each section is {epoch: {field: value}}.

    A new section starts whenever the epoch number does not increase
    (resumed runs restart numbering at 1 in the same appended log).
    """
    text = open(path, encoding='utf-8', errors='replace').read()
    markers = list(EPOCH_MARKER.finditer(text))
    if not markers:  # fallback: unanchored (tqdm \r contamination)
        markers = list(re.finditer(r'Epoch (\d+):', text))
    sections = []
    cur = None
    prev_epoch = None
    for i, m in enumerate(markers):
        epoch = int(m.group(1))
        if cur is None or (prev_epoch is not None and epoch <= prev_epoch):
            cur = {}
            sections.append(cur)
        prev_epoch = epoch
        end = markers[i + 1].start() if i + 1 < len(markers) else len(text)
        block = text[m.end():end]
        for _, (pattern, keys) in TEXT_PATTERNS.items():
            g = re.search(pattern, block)
            if g:
                for k, v in zip(keys, g.groups()):
                    cur[epoch] = cur.get(epoch, {})
                    cur[epoch][k] = float(v)
    return [s for s in sections if s]


# ------------------------------------------------------------ tfevents dirs

TB_TAG_MAP = {
    'Train/AA_Loss': 'train_aa',
    'Train/Edge_Loss': 'train_edge',
    'Train/VQ_Loss': 'train_vq',
    'Train/Logit_Loss': 'train_logit',
    'Train/Total_Loss': 'train_total',
    'Val/aa_loss': 'val_aa',
    'Val/aa_accuracy': 'val_acc',
    'Val/edge_loss': 'val_edge',
    'Val/vq_loss': 'val_vq',
    'Val/logit_loss': 'val_logit',
    'Val/loss': 'val_total',
    'Training/Commitment_Cost': 'commitment',
    'Learning_Rate': 'lr',
}


def parse_tb_dir(path):
    from tensorboard.backend.event_processing import event_accumulator
    ea = event_accumulator.EventAccumulator(path, size_guidance={'scalars': 0})
    ea.Reload()
    tags = ea.Tags()['scalars']
    runs = {}
    for tag, field in TB_TAG_MAP.items():
        if tag not in tags:
            continue
        for ev in ea.Scalars(tag):
            epoch = ev.step + 1  # step 0 == epoch 1
            rec = runs.setdefault(epoch, {})
            v = ev.value
            if field == 'val_acc' and v <= 1.0:
                v *= 100.0  # TB stores fractions; text logs store percent
            rec[field] = v
    return [runs] if runs else []


# ------------------------------------------------------------------ output

FIELDS_TABLE = [
    ('val_acc', 'ValAA%'), ('train_aa', 'TrAA'), ('val_aa', 'VaAA'),
    ('train_edge', 'TrEdge'), ('val_edge', 'VaEdge'),
    ('train_logit', 'TrLogit'), ('val_logit', 'VaLogit'),
    ('val_total', 'VaTotal'), ('commitment', 'Commit'),
]


def fmt(v, nd=4):
    return f'{v:.{nd}f}' if isinstance(v, float) else '-'


def summarize(name, kind, path, sec_idx, runs, n_sections):
    epochs = sorted(runs)
    label = f'{name} §{sec_idx + 1}' if n_sections > 1 else name
    print(f'\n## {label} [{kind}] {path}  ({len(epochs)} epochs, {epochs[0]}-{epochs[-1]})\n')
    accs = [(e, runs[e].get('val_acc')) for e in epochs if runs[e].get('val_acc') is not None]
    best = max(accs, key=lambda t: t[1]) if accs else None
    logits = [runs[e].get('val_logit') for e in epochs if runs[e].get('val_logit') is not None]
    edges = [runs[e].get('val_edge') for e in epochs if runs[e].get('val_edge') is not None]
    if best:
        print(f'- best val AA acc: **{best[1]:.2f}%** @ epoch {best[0]}')
    if logits:
        print(f'- val Logit: first {logits[0]:.4f} -> last {logits[-1]:.4f} (min {min(logits):.4f})')
    if edges:
        print(f'- val Edge: first {edges[0]:.4f} -> last {edges[-1]:.4f}')
    print()
    header = '| epoch | ' + ' | '.join(h for _, h in FIELDS_TABLE) + ' |'
    print(header)
    print('|' + '---|' * (len(FIELDS_TABLE) + 1))
    for e in epochs:
        row = [str(e)] + [fmt(runs[e].get(f)) for f, _ in FIELDS_TABLE]
        print('| ' + ' | '.join(row) + ' |')


def compare_acc(entries, sec_idx):
    """Side-by-side val AA accuracy: entries = [(label, runs), ...]."""
    if len(entries) < 2:
        return
    print(f'\n## Val AA accuracy — side by side (§{sec_idx + 1} of each run)\n')
    header = '| epoch | ' + ' | '.join(n for n, _ in entries) + ' |'
    print(header)
    print('|' + '---|' * (len(entries) + 1))
    epochs = sorted({e for _, r in entries for e in r})
    for e in epochs:
        row = [str(e)]
        for _, runs in entries:
            v = runs.get(e, {}).get('val_acc')
            row.append(f'{v:.2f}' if v is not None else '-')
        print('| ' + ' | '.join(row) + ' |')


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('paths', nargs='+', help='log file or tfevents dir; optional NAME= prefix')
    ap.add_argument('--json', help='dump parsed {label: [sections]} to this path')
    ap.add_argument('--compare-section', type=int, default=1, metavar='N',
                    help='1-based section index to compare side by side (default 1)')
    args = ap.parse_args()

    parsed = []
    for spec in args.paths:
        if '=' in spec and not os.path.exists(spec):
            name, path = spec.split('=', 1)
        else:
            path, name = spec, None
        if name is None:
            base = os.path.basename(os.path.normpath(path))
            name = base if not path.endswith('.log') else os.path.splitext(base)[0]
        if os.path.isdir(path) and glob.glob(os.path.join(path, 'events.out.tfevents.*')):
            sections = parse_tb_dir(path)
            kind = 'tfevents'
        elif os.path.isfile(path):
            sections = parse_text_log(path)
            kind = 'text'
        else:
            print(f'WARNING: {path}: not a log file or tfevents dir — skipped', file=sys.stderr)
            continue
        if not sections:
            print(f'WARNING: {path}: no epoch data parsed ({kind}) — skipped', file=sys.stderr)
            continue
        parsed.append((name, path, kind, sections))

    for name, path, kind, sections in parsed:
        for i, runs in enumerate(sections):
            summarize(name, kind, path, i, runs, len(sections))

    sec_idx = args.compare_section - 1
    entries = []
    for name, _, _, sections in parsed:
        if sec_idx < len(sections):
            entries.append((f'{name} §{sec_idx + 1}' if len(sections) > 1 else name,
                            sections[sec_idx]))
    compare_acc(entries, sec_idx)

    if args.json:
        with open(args.json, 'w') as f:
            json.dump({n: [{str(e): r for e, r in s.items()} for s in secs]
                       for n, _, _, secs in parsed}, f, indent=1)
        print(f'\nJSON dumped to {args.json}')


if __name__ == '__main__':
    main()