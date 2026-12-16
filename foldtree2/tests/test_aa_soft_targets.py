"""P2-1: conservation-aware AA loss tests.

Covers:
- default behavior is byte-identical to the legacy hard-CE path,
- configurable label smoothing,
- BLOSUM-style soft targets (manual soft-CE equivalence, optimum at the soft
  distribution, gradient flow),
- per-residue rarity weighting (manual weighted-mean equivalence),
- empty-batch guard,
- the blosum module itself (row normalization, validation, cache).
"""

import torch
import torch.nn.functional as F
import pytest

from foldtree2.src.losses.blosum import AA_ORDER, BLOSUM62_GRID, soft_target_matrix
from foldtree2.src.losses.losses import aa_reconstruction_loss


def _onehot(labels):
    x = torch.zeros(len(labels), 20)
    x[torch.arange(len(labels)), torch.tensor(labels)] = 1.0
    return x


class TestAaReconstructionLossDefaults:
    def test_default_matches_legacy_hard_ce(self):
        torch.manual_seed(0)
        x = _onehot([3, 7, 0, 19, 5, 5, 1, 1])
        logits = torch.randn(8, 20)
        got = aa_reconstruction_loss(x, logits)
        want = F.cross_entropy(logits, x.argmax(-1), label_smoothing=0.1)
        assert torch.allclose(got, want)

    def test_label_smoothing_param_effect(self):
        torch.manual_seed(1)
        x = _onehot([2, 9, 4, 11])
        logits = torch.randn(4, 20)
        ls0 = aa_reconstruction_loss(x, logits, label_smoothing=0.0)
        ls1 = aa_reconstruction_loss(x, logits, label_smoothing=0.1)
        ls2 = aa_reconstruction_loss(x, logits, label_smoothing=0.2)
        assert not torch.allclose(ls0, ls1)
        assert not torch.allclose(ls1, ls2)
        assert torch.allclose(ls0, F.cross_entropy(logits, x.argmax(-1), label_smoothing=0.0))

    def test_empty_batch_returns_zero_not_nan(self):
        x = torch.zeros(0, 20)
        logits = torch.randn(0, 20)
        got = aa_reconstruction_loss(x, logits)
        assert got.item() == 0.0
        assert torch.isfinite(got)


class TestAaSoftTargets:
    def test_manual_soft_ce_equivalence(self):
        torch.manual_seed(2)
        labels = [0, 5, 12, 17, 3, 8]
        x = _onehot(labels)
        logits = torch.randn(len(labels), 20)
        soft = soft_target_matrix(3.0)
        got = aa_reconstruction_loss(x, logits, soft_targets=soft)
        target = torch.tensor(labels)
        want = -(soft[target] * F.log_softmax(logits, dim=-1)).sum(dim=-1).mean()
        assert torch.allclose(got, want, atol=1e-6)

    def test_soft_differs_from_hard(self):
        torch.manual_seed(3)
        x = _onehot([1, 6, 13, 18])
        logits = torch.randn(4, 20)
        soft = soft_target_matrix(3.0)
        hard = aa_reconstruction_loss(x, logits, label_smoothing=0.0)
        softloss = aa_reconstruction_loss(x, logits, soft_targets=soft)
        assert not torch.allclose(hard, softloss)

    def test_optimum_at_soft_distribution(self):
        # logits = log(soft rows) -> log_softmax(logits) == log(soft), so the
        # soft CE equals the target entropy (Gibbs: the minimiser over logits)
        soft = soft_target_matrix(2.5)
        labels = [4, 9, 0, 15]
        x = _onehot(labels)
        log_probs = torch.log(soft[torch.tensor(labels)])
        loss = aa_reconstruction_loss(x, log_probs, soft_targets=soft)
        entropy = -(soft[torch.tensor(labels)] * log_probs).sum(dim=-1).mean()
        assert torch.allclose(loss, entropy, atol=1e-5)
        assert entropy.item() > 0  # sanity: a real (positive) entropy
        # optimum beats random logits on the same targets
        torch.manual_seed(11)
        random_logits = torch.randn(4, 20)
        random_loss = aa_reconstruction_loss(x, random_logits, soft_targets=soft)
        assert loss.item() < random_loss.item()

    def test_gradient_flows(self):
        torch.manual_seed(4)
        x = _onehot([2, 7, 11])
        logits = torch.randn(3, 20, requires_grad=True)
        soft = soft_target_matrix(3.0)
        loss = aa_reconstruction_loss(x, logits, soft_targets=soft)
        loss.backward()
        assert logits.grad is not None
        assert torch.isfinite(logits.grad).all()
        assert logits.grad.abs().sum() > 0


class TestAaRarityWeighting:
    def test_manual_weighted_mean_equivalence(self):
        torch.manual_seed(5)
        # 19x class 0, 1x class 19 -> freq 0.95 / 0.05, mean freq 0.05
        labels = [0] * 19 + [19]
        x = _onehot(labels)
        logits = torch.randn(20, 20)
        alpha = 0.5
        got = aa_reconstruction_loss(x, logits, rarity_alpha=alpha)
        # independent recomputation from the documented formula
        ce = F.cross_entropy(logits, x.argmax(-1), label_smoothing=0.1, reduction='none')
        freq = torch.tensor([0.05, 0.05])  # mean of the (normalized) freq vector
        w0 = (0.05 / 0.95) ** alpha
        w19 = (0.05 / 0.05) ** alpha
        w = torch.tensor([w0] * 19 + [w19])
        want = (w * ce).sum() / w.sum()
        assert torch.allclose(got, want, atol=1e-6)

    def test_rarity_upweights_rare_residue(self):
        # make the rare residue's CE huge (confidently WRONG class); weighting
        # must raise the loss vs unweighted
        torch.manual_seed(6)
        labels = [0] * 19 + [19]
        x = _onehot(labels)
        logits = torch.randn(20, 20)
        logits[19, 5] += 50.0  # confidently predicts class 5, truth is 19
        unweighted = aa_reconstruction_loss(x, logits, label_smoothing=0.0)
        weighted = aa_reconstruction_loss(x, logits, label_smoothing=0.0, rarity_alpha=0.5)
        assert weighted.item() > unweighted.item()

    def test_alpha_zero_is_default(self):
        torch.manual_seed(7)
        x = _onehot([1, 2, 3])
        logits = torch.randn(3, 20)
        a = aa_reconstruction_loss(x, logits, rarity_alpha=0.0)
        b = aa_reconstruction_loss(x, logits)
        assert torch.allclose(a, b)


class TestBlosumModule:
    def test_grid_symmetric_and_valid(self):
        g = BLOSUM62_GRID
        assert len(g) == 20 and all(len(r) == 20 for r in g)
        for i in range(20):
            assert g[i][i] > 0
            for j in range(20):
                assert g[i][j] == g[j][i]

    def test_soft_matrix_normalized(self):
        s = soft_target_matrix(3.0)
        assert s.shape == (20, 20)
        assert torch.allclose(s.sum(dim=1), torch.ones(20), atol=1e-5)
        assert (s >= 0).all()

    def test_temperature_monotonicity(self):
        iG = AA_ORDER.index('G')
        iE = AA_ORDER.index('E')
        flat = soft_target_matrix(8.0)[iG, iE]
        sharp = soft_target_matrix(1.5)[iG, iE]
        # higher T -> flatter distribution -> MORE mass on a dissimilar pair
        # (approaching uniform 1/20), less concentration on the true AA
        assert flat > sharp
        self_true = AA_ORDER.index('G')
        assert soft_target_matrix(8.0)[self_true, self_true] < soft_target_matrix(1.5)[self_true, self_true]

    def test_validation(self):
        with pytest.raises(ValueError):
            soft_target_matrix(0.0)
        with pytest.raises(ValueError):
            soft_target_matrix(3.0, aa_order=''.join(sorted(AA_ORDER)))

    def test_cache_identity(self):
        a = soft_target_matrix(3.0)
        b = soft_target_matrix(3.0)
        assert a is b