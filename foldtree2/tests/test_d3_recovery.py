"""D3 flag-gated auxiliary recovery (Tier-1 chi/CB, Tier-2 bond channels).

Synthetic mk2-layout graphs, CPU-only. Exercises the exact wiring helpers
used by learn_monodecoder (foldtree2/src/models/d3_recovery.py): flag-off
paths must be inert (no module construction, zero losses, no store access),
and flag-on paths must produce finite, differentiable losses with the
documented masking semantics.
"""
import types

import torch
from torch_geometric.data import HeteroData

from foldtree2.src.models.bond_recovery import (
    BOND_CHANNEL_COLS,
    DEFAULT_BOND_CHANNELS,
    BondChannelHead,
    bond_channel_loss,
)
from foldtree2.src.models.d3_recovery import (
    build_d3_modules,
    compute_d3_recovery_losses,
    D3Metrics,
)
from foldtree2.src.models.sidechain_refiner import AA_ORDER, MAX_CHI_BY_AA

ET = ('res', 'contactPoints', 'res')
AAS = 'AGCKRPI'  # cycle; includes Gly (no CB, no chi) and Ala (no chi)
CPU = torch.device('cpu')


def _args(**over):
    base = dict(
        sidechain_recovery=False, sidechain_weight=1.0,
        bond_channel_recovery=False, bond_channel_weight=1.0,
        embedding_dim=16,
    )
    base.update(over)
    return types.SimpleNamespace(**base)


def _letters(n):
    return [AAS[i % len(AAS)] for i in range(n)]


def _mk_graph(n=14, n_edges=24, seed=0, edge_attr_12=True,
              with_chi=True, with_cb=True):
    """Synthetic single-graph HeteroData in the mk2 node/edge layout."""
    g = torch.Generator().manual_seed(seed)
    data = HeteroData()
    letters = _letters(n)
    aa = torch.zeros(n, 20)
    for i, ch in enumerate(letters):
        aa[i, AA_ORDER.index(ch)] = 1.0
    data['AA'].x = aa
    # coords (N,3) = CA positions; R_true (N,3,3) local->global
    # (real layout, verified against the scratch mk2 h5 2026-12-16;
    #  random rotations are fine - losses only need finite tensors)
    data['coords'].x = torch.randn(n, 3, generator=g)
    data['R_true'].x = torch.randn(n, 3, 3, generator=g)
    ca = data['coords'].x
    if with_cb:
        data['cbcoords'].x = ca + 0.5 * torch.randn(n, 3, generator=g)
    if with_chi:
        chi = torch.zeros(n, 2 * max(MAX_CHI_BY_AA.values()))
        for i, ch in enumerate(letters):
            for k in range(MAX_CHI_BY_AA[ch]):
                ang = 6.28 * torch.rand(1, generator=g)
                chi[i, 2 * k] = torch.sin(ang)
                chi[i, 2 * k + 1] = torch.cos(ang)
        data['chi'].x = chi
    edge_index = torch.stack([
        torch.randint(0, n, (n_edges,), generator=g),
        torch.randint(0, n, (n_edges,), generator=g),
    ], dim=0)
    data[ET].edge_index = edge_index
    if edge_attr_12:
        ea = torch.rand(n_edges, 12, generator=g)
        # col 0 on the coalesced (2x distance) scale, as stored by mk2
        ea[:, 0] = 6.0 + 20.0 * torch.rand(n_edges, generator=g)
        ea[:, BOND_CHANNEL_COLS['disulfide']] = 0.0
        ea[:, BOND_CHANNEL_COLS['pi_stacking']] = 0.0
        pos = torch.randperm(n_edges, generator=g)[:3]
        # realistic coalesced values: 2.0 = mutual pair, 1.0 = one-directional
        ea[pos[:2], BOND_CHANNEL_COLS['disulfide']] = 2.0
        ea[pos[2:], BOND_CHANNEL_COLS['disulfide']] = 1.0
        ea[pos[:2], BOND_CHANNEL_COLS['pi_stacking']] = 2.0
        data[ET].edge_attr = ea
    else:
        data[ET].edge_attr = torch.rand(n_edges, generator=g)  # legacy 1-D layout
    data['res'].x = torch.randn(n, 8, generator=g)
    return data


def test_flags_off_is_inert():
    args = _args()  # both flags off
    data = _mk_graph()
    refiner, head, params = build_d3_modules(args, CPU)
    assert refiner is None and head is None and params == []
    z = torch.randn(data['res'].x.shape[0], args.embedding_dim)
    sc, bond, diag = compute_d3_recovery_losses(
        args, data, z, {}, data[ET].edge_index, None, None, CPU, {})
    assert float(sc) == 0.0 and float(bond) == 0.0
    assert not diag['sidechain_active'] and not diag['bond_active']


def test_sidechain_flag_on_finite_differentiable_loss():
    args = _args(sidechain_recovery=True)
    data = _mk_graph()
    refiner, head, params = build_d3_modules(args, CPU)
    assert refiner is not None and head is None and len(params) > 0
    n = data['res'].x.shape[0]
    z = torch.randn(n, args.embedding_dim)
    out = {'quat_pred': torch.randn(n, 4), 'trans_pred': torch.randn(n, 3)}
    sc, bond, diag = compute_d3_recovery_losses(
        args, data, z, out, data[ET].edge_index, refiner, None, CPU, {})
    assert diag['sidechain_active'] and not diag['bond_active']
    assert torch.isfinite(sc) and float(sc.detach()) > 0.0  # random preds != GT
    sc.backward()
    assert any(p.grad is not None and torch.isfinite(p.grad).all()
               for p in refiner.parameters())


def test_chi_mask_excludes_unscored_slots():
    # Gly/Ala have no chi; mk2 (0,0) fills must be excluded from scoring.
    args = _args(sidechain_recovery=True)
    data = _mk_graph()
    n = data['res'].x.shape[0]
    expected = sum(MAX_CHI_BY_AA[ch] for ch in _letters(n))
    refiner, _, _ = build_d3_modules(args, CPU)
    z = torch.randn(n, args.embedding_dim)
    _, _, diag = compute_d3_recovery_losses(
        args, data, z, {}, data[ET].edge_index, refiner, None, CPU, {})
    assert diag['sidechain_active']
    assert diag['n_chi_slots'] == 4 * n
    assert diag['n_chi_scored'] == expected
    assert expected < 4 * n  # sanity: some slots must be masked out


def test_sidechain_missing_stores_warns_once():
    args = _args(sidechain_recovery=True)
    data = _mk_graph(with_chi=False, with_cb=False)
    refiner, _, _ = build_d3_modules(args, CPU)
    z = torch.randn(data['res'].x.shape[0], args.embedding_dim)
    warn = {}
    sc, _, diag = compute_d3_recovery_losses(
        args, data, z, {}, None, refiner, None, CPU, warn)
    assert not diag['sidechain_active'] and float(sc) == 0.0
    assert warn.get('sidechain_warned') is True
    # idempotent: second call stays inactive and does not re-warn
    sc2, _, diag2 = compute_d3_recovery_losses(
        args, data, z, {}, None, refiner, None, CPU, warn)
    assert not diag2['sidechain_active'] and float(sc2) == 0.0


def test_bond_flag_on_balanced_loss_and_grads():
    args = _args(bond_channel_recovery=True)
    data = _mk_graph()
    _, head, params = build_d3_modules(args, CPU)
    assert head is not None and head.channel_names == DEFAULT_BOND_CHANNELS
    n = data['res'].x.shape[0]
    z = torch.randn(n, args.embedding_dim)
    ei = data[ET].edge_index
    ea = data[ET].edge_attr
    logits = head(z, ei, ea[:, 0])
    assert logits.shape == (ei.shape[1], len(DEFAULT_BOND_CHANNELS))
    # loss contract: BINARY targets (mk2 coalesced cols carry 2.0 for mutual
    # pairs - pdbgraphmk2.py :1328); callers binarize with > 0.5.
    targets = (ea[:, [BOND_CHANNEL_COLS[c] for c in DEFAULT_BOND_CHANNELS]] > 0.5).float()
    loss, diag = bond_channel_loss(logits, targets)
    assert torch.isfinite(loss)
    assert diag['n_edges'] == ei.shape[1] and diag['pos_counts'] == [3.0, 2.0]
    _, bond, diag2 = compute_d3_recovery_losses(
        args, data, z, {}, ei, None, head, CPU, {})
    assert diag2['bond_active'] and torch.isfinite(bond)
    # integration guard: the compute path must binarize the coalesced values
    # (unbinarized it would report [5.0, 4.0] instead of [3.0, 2.0]).
    assert diag2['bond_pos_counts'] == [3.0, 2.0]
    bond.backward()
    assert any(p.grad is not None for p in head.parameters())


def test_bond_legacy_edge_attr_idle():
    args = _args(bond_channel_recovery=True)
    data = _mk_graph(edge_attr_12=False)
    _, head, _ = build_d3_modules(args, CPU)
    z = torch.randn(data['res'].x.shape[0], args.embedding_dim)
    _, bond, diag = compute_d3_recovery_losses(
        args, data, z, {}, data[ET].edge_index, None, head, CPU, {})
    assert not diag['bond_active'] and float(bond) == 0.0


def test_bond_empty_edges_and_col_layout():
    # structural guard: bond one-hot block occupies cols 6-11 distinctly
    assert sorted(BOND_CHANNEL_COLS.values()) == [6, 7, 8, 9, 10, 11]
    assert len(set(BOND_CHANNEL_COLS)) == 6
    # empty edge set must not crash the loss
    logits = torch.randn(0, 2)
    targets = torch.zeros(0, 2)
    loss, diag = bond_channel_loss(logits, targets)
    assert float(loss) == 0.0 and diag['n_edges'] == 0


def test_chi_slot_counts_match_converter():
    # mk2 CHI_ATOMS (3-letter keyed) must agree with the refiner's
    # MAX_CHI_BY_AA (1-letter keyed), else the mask would mislabel which
    # sin/cos slots are valid observations.
    from foldtree2.src.graphs.pdbgraphmk2 import CHI_ATOMS
    three2one = {'ALA': 'A', 'ARG': 'R', 'ASN': 'N', 'ASP': 'D', 'CYS': 'C',
                 'GLN': 'Q', 'GLU': 'E', 'GLY': 'G', 'HIS': 'H', 'ILE': 'I',
                 'LEU': 'L', 'LYS': 'K', 'MET': 'M', 'PHE': 'F', 'PRO': 'P',
                 'SER': 'S', 'THR': 'T', 'TRP': 'W', 'TYR': 'Y', 'VAL': 'V'}
    assert set(CHI_ATOMS) == set(three2one)
    for three, one in three2one.items():
        assert len(CHI_ATOMS[three]) == MAX_CHI_BY_AA[one], three


def test_d3_metrics_accumulate():
    m = D3Metrics()
    assert m.channel_names == DEFAULT_BOND_CHANNELS
    m.update({'sidechain_active': True, 'bond_active': True,
              'chi_loss': 1.0, 'cb_loss': 2.0, 'chi_conf_loss': 0.5,
              'n_bond_edges': 10, 'bond_pos_counts': [3.0, 2.0]}, 0.25)
    m.update({'sidechain_active': True, 'bond_active': False,
              'chi_loss': 3.0, 'cb_loss': 4.0, 'chi_conf_loss': 1.5}, 0.0)
    avg = m.averages()
    assert avg['d3/batches'] == 2
    assert abs(avg['d3/chi_loss'] - 2.0) < 1e-9
    assert abs(avg['d3/cb_loss'] - 3.0) < 1e-9
    assert abs(avg['d3/bond_loss'] - 0.125) < 1e-9
    assert avg['d3/bond_edges'] == 10
    assert avg['d3/bond_pos_disulfide'] == 3
    assert avg['d3/bond_pos_pi_stacking'] == 2
