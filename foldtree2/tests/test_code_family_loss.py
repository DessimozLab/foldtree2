"""P2-3: family-aware (OMA-group) code-distinguishability loss tests.

Covers:
- soft code usage (row normalization, temperature sharpness, gradient flow
  into z AND the codebook),
- per-structure usage aggregation,
- the pull/push contrastive term (same-group pull, different-group hinge
  push, singleton handling, degenerate-batch guards, pair-count diag),
- code_family_term end-to-end (None/empty/misaligned inputs, gradients),
- FamilyIdxWrapper (attribute attachment, None -> -1, length validation),
- PyG collation: graph-level family_idx survives Batch.from_data_list and
  aligns with data['res'].batch (the wiring contract),
- get_codebook on stub quantizers (Embedding and missing-attribute cases).
"""

import torch
import torch.nn as nn
import pytest

from foldtree2.src.losses.code_family import (
    FamilyIdxWrapper,
    code_family_contrastive_loss,
    code_family_term,
    get_codebook,
    soft_code_usage,
    structure_usage,
)


# ---------------------------------------------------------------- soft usage

def test_soft_usage_rows_sum_to_one():
    torch.manual_seed(0)
    z = torch.randn(7, 5)
    cb = torch.randn(4, 5)
    s = soft_code_usage(z, cb, temperature=0.5)
    assert s.shape == (7, 4)
    assert torch.allclose(s.sum(-1), torch.ones(7), atol=1e-5)
    assert (s >= 0).all()


def test_soft_usage_sharpens_with_low_temperature():
    torch.manual_seed(0)
    z = torch.randn(6, 5)
    cb = torch.randn(4, 5)
    sharp = soft_code_usage(z, cb, temperature=0.01)
    soft = soft_code_usage(z, cb, temperature=10.0)
    # sharper distribution => higher max prob on average
    assert sharp.max(-1).values.mean() > soft.max(-1).values.mean()


def test_soft_usage_gradients_flow_to_z_and_codebook():
    torch.manual_seed(0)
    z = torch.randn(5, 4, requires_grad=True)
    cb = torch.randn(3, 4, requires_grad=True)
    s = soft_code_usage(z, cb, temperature=0.2)
    s.sum().backward()
    assert z.grad is not None and z.grad.abs().sum() > 0
    assert cb.grad is not None and cb.grad.abs().sum() > 0


def test_soft_usage_rejects_nonpositive_temperature():
    with pytest.raises(ValueError):
        soft_code_usage(torch.randn(2, 3), torch.randn(2, 3), temperature=0.0)


# ---------------------------------------------------------- structure usage

def test_structure_usage_means():
    soft = torch.tensor([[1.0, 0.0], [0.0, 1.0], [0.5, 0.5], [1.0, 0.0]])
    batch = torch.tensor([0, 0, 1, 1])
    u = structure_usage(soft, batch, num_graphs=2)
    expected = torch.tensor([[0.5, 0.5], [0.75, 0.25]])
    assert torch.allclose(u, expected)
    assert torch.allclose(u.sum(-1), torch.ones(2), atol=1e-6)


def test_structure_usage_empty_batch():
    soft = torch.rand(0, 3)
    u = structure_usage(soft, torch.tensor([], dtype=torch.long), num_graphs=0)
    assert u.shape == (0, 3)


# ------------------------------------------------- contrastive pull/push term

def _usage(rows):
    u = torch.tensor(rows, dtype=torch.float)
    return u / u.sum(-1, keepdim=True)


def test_pull_zero_for_identical_same_group_usage():
    u = _usage([[1.0, 3.0], [1.0, 3.0]])
    loss, diag = code_family_contrastive_loss(u, torch.tensor([5, 5]))
    assert diag['n_same_pairs'] == 1
    assert diag['n_diff_pairs'] == 0
    assert float(loss) == pytest.approx(0.0, abs=1e-6)


def test_pull_grows_with_same_group_divergence():
    gid = torch.tensor([5, 5])
    close = _usage([[1.0, 3.0], [1.5, 2.5]])
    far = _usage([[3.0, 1.0], [1.0, 3.0]])
    l_close, d_close = code_family_contrastive_loss(close, gid)
    l_far, d_far = code_family_contrastive_loss(far, gid)
    assert d_close['pull_l1'] < d_far['pull_l1']
    assert float(l_far) > float(l_close)


def test_push_hinge_respects_margin():
    gid = torch.tensor([1, 2])
    # rows [1,0] and [0.5,0.5]: L1 = 0.5 + 0.5 = 1.0
    u = _usage([[1.0, 0.0], [0.5, 0.5]])
    _, d = code_family_contrastive_loss(u, gid, margin=1.5, push_weight=1.0,
                                        pull_weight=0.0)
    assert d['n_diff_pairs'] == 1
    assert d['push_hinge'] == pytest.approx(0.5, abs=1e-6)
    # above margin => hinge clamps to zero
    _, d2 = code_family_contrastive_loss(u, gid, margin=0.5, push_weight=1.0,
                                         pull_weight=0.0)
    assert d2['push_hinge'] == pytest.approx(0.0, abs=1e-6)


def test_singletons_produce_zero_loss():
    u = _usage([[1.0, 1.0], [2.0, 3.0], [1.0, 4.0]])
    loss, diag = code_family_contrastive_loss(u, torch.tensor([-1, -1, -1]))
    assert float(loss) == 0.0
    assert diag['n_same_pairs'] == 0 and diag['n_diff_pairs'] == 0


def test_mixed_singletons_and_groups():
    u = _usage([[1.0, 1.0], [2.0, 2.0], [1.0, 1.0], [3.0, 1.0]])
    gid = torch.tensor([7, -1, 7, 9])
    loss, diag = code_family_contrastive_loss(u, gid)
    # same-group: (0,2); diff-group valid pairs: (0,3),(1 excluded),(2,3)
    assert diag['n_same_pairs'] == 1
    assert diag['n_diff_pairs'] == 2
    assert torch.isfinite(loss)


def test_single_structure_is_zero():
    u = _usage([[1.0, 1.0]])
    loss, diag = code_family_contrastive_loss(u, torch.tensor([3]))
    assert float(loss) == 0.0
    assert diag['n_same_pairs'] == 0


def test_contrastive_gradient_flows_to_usage():
    u = _usage([[1.0, 3.0], [2.0, 2.0]]).requires_grad_(True)
    loss, _ = code_family_contrastive_loss(u, torch.tensor([4, 4]))
    loss.backward()
    assert u.grad is not None and u.grad.abs().sum() > 0


def test_group_ids_length_mismatch_raises():
    u = _usage([[1.0, 1.0], [2.0, 2.0]])
    with pytest.raises(ValueError):
        code_family_contrastive_loss(u, torch.tensor([1]))


# ------------------------------------------------------- code_family_term

def test_term_none_family_idx_is_zero():
    z = torch.randn(4, 3)
    cb = torch.randn(2, 3)
    batch = torch.tensor([0, 0, 1, 1])
    loss, diag = code_family_term(z, batch, None, cb, temperature=0.1,
                                  pull_weight=0.1, push_weight=0.1,
                                  margin=0.25, device='cpu')
    assert float(loss) == 0.0
    assert diag['n_same_pairs'] == 0


def test_term_empty_batch_is_zero():
    loss, _ = code_family_term(torch.randn(0, 3),
                               torch.tensor([], dtype=torch.long),
                               torch.tensor([1]), torch.randn(2, 3),
                               temperature=0.1, pull_weight=0.1,
                               push_weight=0.1, margin=0.25, device='cpu')
    assert float(loss) == 0.0


def test_term_misaligned_family_idx_raises():
    z = torch.randn(4, 3)
    batch = torch.tensor([0, 0, 1, 1])
    with pytest.raises(ValueError):
        code_family_term(z, batch, torch.tensor([1, 2, 3]), torch.randn(2, 3),
                         temperature=0.1, pull_weight=0.1, push_weight=0.1,
                         margin=0.25, device='cpu')


def test_term_end_to_end_gradient():
    torch.manual_seed(0)
    z = torch.randn(6, 4, requires_grad=True)
    cb = torch.randn(3, 4, requires_grad=True)
    batch = torch.tensor([0, 0, 1, 1, 2, 2])
    gids = torch.tensor([3, 3, 4])  # graphs 0,1 same group; graph 2 other
    loss, diag = code_family_term(z, batch, gids, cb, temperature=0.1,
                                  pull_weight=1.0, push_weight=1.0,
                                  margin=0.25, device='cpu')
    assert diag['n_same_pairs'] + diag['n_diff_pairs'] > 0
    loss.backward()
    assert z.grad is not None and z.grad.abs().sum() > 0
    assert cb.grad is not None and cb.grad.abs().sum() > 0


# ---------------------------------------------------------- codebook helper

def test_get_codebook_from_embedding():
    class Q:
        embeddings = nn.Embedding(5, 3)
    cb = get_codebook(Q())
    assert cb.shape == (5, 3)


def test_get_codebook_missing_raises():
    class Q:
        pass
    with pytest.raises(AttributeError):
        get_codebook(Q())


# ---------------------------------------------------------- dataset wrapper

class _FakeInner(torch.utils.data.Dataset):
    def __len__(self):
        return 3

    def __getitem__(self, i):
        from torch_geometric.data import HeteroData
        d = HeteroData()
        d['res'].x = torch.randn(4 + i, 2)
        return d


def test_wrapper_attaches_family_idx():
    inner = _FakeInner()
    w = FamilyIdxWrapper(inner, [7, None, 9])
    assert len(w) == 3
    s0 = w[0]
    assert s0.family_idx.dtype == torch.long
    assert int(s0.family_idx.reshape(-1)[0]) == 7
    s1 = w[1]
    assert int(s1.family_idx.reshape(-1)[0]) == -1  # None -> singleton
    s2 = w[2]
    assert int(s2.family_idx.reshape(-1)[0]) == 9


def test_wrapper_length_mismatch_raises():
    with pytest.raises(ValueError):
        FamilyIdxWrapper(_FakeInner(), [1])


def test_wrapper_delegates_inner_attributes():
    """The split-metadata writer reads .indices off the train dataset; the
    wrapper must proxy it (order-preserving) instead of hiding it."""
    base = list(range(9))
    subset = torch.utils.data.Subset(base, [3, 1, 4, 0])
    w = FamilyIdxWrapper(subset, [None] * 4)
    assert w.indices == subset.indices
    assert len(w) == 4
    with pytest.raises(AttributeError):
        w.this_attribute_does_not_exist


def test_wrapper_collation_contract():
    """graph-level family_idx must survive Batch.from_data_list and align
    with data['res'].batch — the contract code_family_term relies on."""
    from torch_geometric.data import Batch
    inner = _FakeInner()
    w = FamilyIdxWrapper(inner, [7, 8, None])
    samples = [w[i] for i in range(3)]
    batch = Batch.from_data_list(samples)
    assert hasattr(batch, 'family_idx'), 'family_idx dropped by collation'
    gids = batch.family_idx.reshape(-1)
    num_graphs = int(batch['res'].batch.max().item()) + 1
    assert gids.shape[0] == num_graphs
    assert [int(g) for g in gids] == [7, 8, -1]


# ------------------------------------------- integration with the real loss

def test_term_matches_manual_components():
    """code_family_term == pull_weight*mean_L1(same) + push_weight*hinge(diff)."""
    torch.manual_seed(1)
    z = torch.randn(5, 4)
    cb = torch.randn(3, 4)
    batch = torch.tensor([0, 0, 1, 1, 2])
    gids = torch.tensor([2, 2, 5])  # graphs 0,1 same group; graph 2 other
    loss, diag = code_family_term(z, batch, gids, cb, temperature=0.3,
                                  pull_weight=0.7, push_weight=0.4,
                                  margin=0.3, device='cpu')
    # manual recomputation
    soft = soft_code_usage(z, cb, 0.3)
    usage = structure_usage(soft, batch, 3)
    l1 = (usage.unsqueeze(0) - usage.unsqueeze(1)).abs().sum(-1)
    gid_t = gids
    same = (gid_t.unsqueeze(0) == gid_t.unsqueeze(1)) & torch.triu(
        torch.ones(3, 3, dtype=torch.bool), 1)
    diff = (gid_t.unsqueeze(0) != gid_t.unsqueeze(1)) & torch.triu(
        torch.ones(3, 3, dtype=torch.bool), 1)
    manual = 0.7 * l1[same].mean() + 0.4 * (0.3 - l1[diff]).clamp(min=0).mean()
    assert float(loss) == pytest.approx(float(manual), abs=1e-5)
    assert diag['n_same_pairs'] == int(same.sum())
    assert diag['n_diff_pairs'] == int(diff.sum())
