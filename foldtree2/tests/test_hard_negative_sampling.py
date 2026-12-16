"""P2-2: sequence-band hard negative sampling tests.

Covers the two new losses.py helpers:
- sequence_band_negative_edges: samples intra-graph non-contact pairs with
  |i-j| <= band, both directions per pair (force_undirected convention).
- mix_hard_negative_edges: replaces a frac fraction of uniform negative
  pairs with band pairs, preserving total pair count (up to shortfalls).

Plus signature checks that recon_loss_diag / recon_loss_diag_with_regs accept
the new parameters with backward-compatible defaults.
"""

import inspect

import pytest
import torch

from foldtree2.src.losses.losses import (
    mix_hard_negative_edges,
    recon_loss_diag,
    recon_loss_diag_with_regs,
    sequence_band_negative_edges,
)


def _two_graph_batch():
    """graph0: nodes 0-9, graph1: nodes 10-24. Returns (pos_edge_index, batch)."""
    pos = torch.tensor([[0, 1, 3, 10, 11, 14],
                        [3, 4, 8, 12, 20, 24]])
    batch = torch.tensor([0] * 10 + [1] * 15)
    return pos, batch


def _pairs(ei):
    """Recover undirected pairs from a both-directions edge_index."""
    if ei.size(1) == 0:
        return set()
    lo = torch.minimum(ei[0], ei[1])
    hi = torch.maximum(ei[0], ei[1])
    return set(zip(lo.tolist(), hi.tolist()))


def _assert_both_directions(ei):
    pairs = set(map(tuple, ei.t().tolist()))
    for (i, j) in pairs:
        assert (j, i) in pairs, f"missing reverse direction for ({i},{j})"


class TestSequenceBandNegativeEdges:
    def test_within_band_and_not_positive(self):
        pos, batch = _two_graph_batch()
        torch.manual_seed(0)
        ei = sequence_band_negative_edges(pos, batch, band=5, num_pairs=20)
        assert ei.size(0) == 2 and ei.size(1) > 0
        assert ei.size(1) <= 40  # 20 pairs x 2 directions
        pos_set = _pairs(pos)
        for i, j in _pairs(ei):
            assert abs(int(i) - int(j)) <= 5
            assert (int(i), int(j)) not in pos_set
            assert i != j
        _assert_both_directions(ei)

    def test_positive_pairs_never_sampled(self):
        # n=6 graph, band=2: every |i-j|<=2 pair is a positive -> no candidates.
        pairs = [(i, i + d) for d in (1, 2) for i in range(6 - d)]
        pos = torch.tensor([[i for i, _ in pairs], [j for _, j in pairs]])
        batch = torch.zeros(6, dtype=torch.long)
        ei = sequence_band_negative_edges(pos, batch, band=2, num_pairs=50)
        assert ei.numel() == 0

    def test_num_pairs_respected_when_pool_large(self):
        pos, batch = _two_graph_batch()
        torch.manual_seed(1)
        ei = sequence_band_negative_edges(pos, batch, band=8, num_pairs=15)
        # pool: ~10*8 + 15*8 minus positives >> 15, so exact count expected
        assert ei.size(1) == 30

    def test_determinism_same_seed(self):
        pos, batch = _two_graph_batch()
        torch.manual_seed(42)
        a = sequence_band_negative_edges(pos, batch, band=4, num_pairs=10)
        torch.manual_seed(42)
        b = sequence_band_negative_edges(pos, batch, band=4, num_pairs=10)
        assert torch.equal(a, b)

    def test_zero_or_negative_inputs(self):
        pos, batch = _two_graph_batch()
        assert sequence_band_negative_edges(pos, batch, band=0, num_pairs=10).numel() == 0
        assert sequence_band_negative_edges(pos, batch, band=5, num_pairs=0).numel() == 0


class TestMixHardNegativeEdges:
    def _uniform_sample(self, pos, batch, seed=7):
        from torch_geometric.utils import batched_negative_sampling
        torch.manual_seed(seed)
        ei = batched_negative_sampling(pos, batch, force_undirected=True)
        return ei[:, ei[0] != ei[1]]

    def test_frac_zero_returns_input(self):
        pos, batch = _two_graph_batch()
        uni = self._uniform_sample(pos, batch)
        out = mix_hard_negative_edges(uni, pos, batch, band=5, frac=0.0)
        assert torch.equal(out, uni)

    def test_band_zero_returns_input(self):
        pos, batch = _two_graph_batch()
        uni = self._uniform_sample(pos, batch)
        out = mix_hard_negative_edges(uni, pos, batch, band=0, frac=0.5)
        assert torch.equal(out, uni)

    def test_fraction_replaces_pairs(self):
        pos, batch = _two_graph_batch()
        uni = self._uniform_sample(pos, batch)
        uni_pairs = _pairs(uni)
        torch.manual_seed(3)
        out = mix_hard_negative_edges(uni, pos, batch, band=5, frac=0.5)
        out_pairs = _pairs(out)
        n_uni = len(uni_pairs)
        # total pairs preserved (up to band shortfall): ~n_uni
        assert abs(len(out_pairs) - n_uni) <= max(1, n_uni // 4)
        # every output pair is either a kept uniform pair or a band pair
        for (i, j) in out_pairs:
            assert (i, j) in uni_pairs or abs(i - j) <= 5
            assert (i, j) not in _pairs(pos)
        _assert_both_directions(out)

    def test_frac_one_is_all_band(self):
        pos, batch = _two_graph_batch()
        uni = self._uniform_sample(pos, batch)
        torch.manual_seed(4)
        out = mix_hard_negative_edges(uni, pos, batch, band=3, frac=1.0)
        pos_set = _pairs(pos)
        assert out.size(1) > 0
        for (i, j) in _pairs(out):
            assert abs(i - j) <= 3
            assert (i, j) not in pos_set

    def test_invalid_frac_raises(self):
        pos, batch = _two_graph_batch()
        uni = self._uniform_sample(pos, batch)
        with pytest.raises(ValueError):
            mix_hard_negative_edges(uni, pos, batch, band=5, frac=1.5)
        with pytest.raises(ValueError):
            mix_hard_negative_edges(uni, pos, batch, band=5, frac=-0.1)


class TestLossSignatures:
    @pytest.mark.parametrize("fn", [recon_loss_diag, recon_loss_diag_with_regs])
    def test_accepts_hard_negative_params(self, fn):
        sig = inspect.signature(fn)
        assert "hard_negative_band" in sig.parameters
        assert "hard_negative_frac" in sig.parameters
        assert sig.parameters["hard_negative_band"].default == 0
        assert sig.parameters["hard_negative_frac"].default == 0.0


class TestEncodingBaseRegression:
    """Regression: mix_hard_negative_edges must encode pairs with the batch
    NODE COUNT as base, not the graph count. With n_total >> num_graphs a
    graph-count base collides and decodes to out-of-range node indices
    (CUDA device-side assert in the decoder gather). Old buggy base for the
    batch below: batch.max()+2 = 4 while indices span [0, 150)."""

    def _big_batch(self):
        # 3 graphs x 50 nodes -> n_total = 150, batch.max() = 2
        batch = torch.arange(3).repeat_interleave(50)
        pos = torch.stack([
            torch.tensor([0, 5, 60, 120]),
            torch.tensor([30, 40, 90, 140]),
        ])
        return pos, batch

    def _uniform_sample(self, pos, batch):
        torch.manual_seed(123)
        n = batch.size(0)
        i = torch.randint(0, n, (64,))
        j = torch.randint(0, n, (64,))
        ei = torch.stack([torch.cat([i, j]), torch.cat([j, i])])
        return ei[:, ei[0] != ei[1]]

    def test_mixed_indices_within_node_range(self):
        pos, batch = self._big_batch()
        uni = self._uniform_sample(pos, batch)
        n_total = batch.size(0)
        torch.manual_seed(0)
        mixed = mix_hard_negative_edges(uni, pos, batch, band=10, frac=0.5)
        assert mixed.numel() > 0
        assert int(mixed.min()) >= 0
        assert int(mixed.max()) < n_total  # old base decoded to ~186 > 149

    def test_kept_pairs_are_original_pairs(self):
        pos, batch = self._big_batch()
        uni = self._uniform_sample(pos, batch)
        n_total = batch.size(0)
        torch.manual_seed(7)
        mixed = mix_hard_negative_edges(uni, pos, batch, band=10, frac=0.0)
        # frac=0 -> input unchanged
        assert torch.equal(mixed, uni)
        torch.manual_seed(7)
        mixed = mix_hard_negative_edges(uni, pos, batch, band=10, frac=1.0)
        # frac=1 -> pure band pairs: valid range, intra-graph, within band,
        # and never a positive pair
        assert int(mixed.max()) < n_total
        pairs = _pairs(mixed)
        pos_pairs = _pairs(pos)
        for lo, hi in pairs:
            assert batch[lo] == batch[hi]
            assert abs(int(lo) - int(hi)) <= 10
            assert (lo, hi) not in pos_pairs

    def test_determinism_same_seed_big_batch(self):
        pos, batch = self._big_batch()
        uni = self._uniform_sample(pos, batch)
        torch.manual_seed(42)
        a = mix_hard_negative_edges(uni, pos, batch, band=10, frac=0.5)
        torch.manual_seed(42)
        b = mix_hard_negative_edges(uni, pos, batch, band=10, frac=0.5)
        assert torch.equal(a, b)