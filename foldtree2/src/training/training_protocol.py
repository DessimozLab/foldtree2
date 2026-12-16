"""Shared, deterministic protein split matching test_monodecoders.ipynb."""

import torch
from torch.utils.data import Subset


def load_oma_group_map(path):
    """Load an accession->OMA-group TSV into {accession: group_id_or_None}.

    Accepts rows ``accession<TAB>group`` with optional '#' comments and an
    optional 'accession\tgroup' header. OMA group 0 (or an unparseable value)
    means 'no group assignment' and maps to None (treated as a singleton).
    """
    oma_groups = {}
    with open(path) as fh:
        for row in fh:
            row = row.rstrip('\n')
            if not row or row.startswith('#') or row.startswith('accession\t'):
                continue
            acc, _, grp = row.partition('\t')
            try:
                g = int(grp)
            except ValueError:
                g = None
            oma_groups[acc] = g if g else None
    return oma_groups


def held_out_split(dataset, fraction=0.1, seed=7, group_ids=None):
    """Reserve a deterministic held-out fraction of the dataset.

    group_ids is None (default): legacy protocol matching
    test_monodecoders.ipynb -- the beginning of a locally seeded permutation
    of indices becomes the validation set.

    group_ids is a per-index sequence of group labels (int) or None. Each
    distinct label forms one group; None labels are singletons. Groups are
    shuffled with a locally seeded generator and added to validation whole,
    until the target count is reached, so homologous structures never cross
    the train/val boundary (P1-3). Validation is filled in shuffled group
    order and may overshoot the target by less than one group's size.
    Training gets everything else. The global RNG is never touched.
    """
    if len(dataset) < 2 or not 0 < fraction < 1:
        raise ValueError('Need at least two structures and a split fraction in (0, 1)')
    count = min(max(1, int(round(len(dataset) * fraction))), len(dataset) - 1)
    if group_ids is None:
        indices = torch.randperm(len(dataset), generator=torch.Generator().manual_seed(seed)).tolist()
        return Subset(dataset, indices[count:]), Subset(dataset, indices[:count])

    group_ids = list(group_ids)
    if len(group_ids) != len(dataset):
        raise ValueError(f'group_ids has {len(group_ids)} entries but dataset has {len(dataset)}')
    groups = {}
    for idx, g in enumerate(group_ids):
        key = ('singleton', idx) if g is None else g
        groups.setdefault(key, []).append(idx)

    def _sort_key(k):
        # Singletons sort before labeled groups; both deterministically.
        return (0, k[1]) if isinstance(k, tuple) else (1, k)

    keys = sorted(groups, key=_sort_key)
    order = torch.randperm(len(keys), generator=torch.Generator().manual_seed(seed)).tolist()
    val_indices, train_indices, val_total = [], [], 0
    for pos in order:
        members = groups[keys[pos]]
        if val_total >= count:
            train_indices.extend(members)
        else:
            val_indices.extend(members)
            val_total += len(members)
    return Subset(dataset, train_indices), Subset(dataset, val_indices)