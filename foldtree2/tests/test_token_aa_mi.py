"""CPU tests for the encoder-level token<->AA mutual-information (MI) term.

Covers the plug-in estimator helper (token_aa_mutual_information) and the
graph-carrying _last_qsoft retention in VectorQuantizerEMA.forward that
feeds it from learn_monodecoder's training step.
"""
import torch

from foldtree2.src.models.quantizers import (
    VectorQuantizerEMA,
    token_aa_mutual_information,
)


def _mk(**kw):
    torch.manual_seed(0)
    return VectorQuantizerEMA(num_embeddings=4, embedding_dim=3,
                              commitment_cost=0.25, **kw)


# ---------------- helper: plug-in MI estimator ----------------

def test_identical_rows_give_zero_mi():
    # Assignments independent of labels: every row has the same q_soft, so
    # joint(k,a) == p_k(k) * p_a(a) and the plug-in MI is ~0.
    torch.manual_seed(0)
    row = torch.softmax(torch.randn(6), dim=-1)
    q = row.unsqueeze(0).expand(32, 6).contiguous()
    labels = torch.randint(0, 4, (32,))
    mi = token_aa_mutual_information(q, labels)
    assert mi.dim() == 0
    assert abs(float(mi.detach())) < 1e-6


def test_correlated_assignments_give_positive_mi():
    # Each AA class a is assigned (nearly) deterministically to code a:
    # strong token<->AA dependence -> MI clearly > 0.
    torch.manual_seed(0)
    K, A, per_class = 4, 4, 16
    q_rows = []
    labels = []
    for a in range(A):
        logits = torch.full((K,), -5.0)
        logits[a] = 5.0
        q_rows.append(torch.softmax(logits, dim=-1))
        labels.append(torch.full((per_class,), a))
    q = torch.stack(q_rows).repeat_interleave(per_class, dim=0)
    labels = torch.cat(labels)
    mi = token_aa_mutual_information(q, labels)
    assert float(mi.detach()) > 0.5  # near-deterministic assignment -> MI ~ log(A)


def test_gradient_flows_to_qsoft():
    torch.manual_seed(0)
    q = torch.softmax(torch.randn(16, 5), dim=-1).requires_grad_(True)
    labels = torch.randint(0, 3, (16,))
    mi = token_aa_mutual_information(q, labels)
    mi.backward()
    assert q.grad is not None
    assert torch.isfinite(q.grad).all()
    # MI depends on q (not a constant), so the grad must be nonzero somewhere
    assert q.grad.abs().sum() > 0


# ---------------- VectorQuantizerEMA retains graph-carrying q_soft ----------------

def test_forward_sets_last_qsoft():
    q = _mk()
    q.train()
    x = torch.randn(2, 5, 3)
    quantized, vq_loss = q(x)
    qs = q._last_qsoft
    assert qs is not None
    assert qs.shape == (10, 4)  # [N, K] with N = 2*5 residues
    assert qs.requires_grad  # graph-carrying: MI term needs the encoder path
    assert torch.isfinite(quantized).all() and torch.isfinite(vq_loss)


def test_mi_on_quantizer_qsoft_is_finite():
    # End-to-end shape of the training-step usage: labels from the quantizer
    # input's argmax classes, MI computed on the retained soft assignments.
    torch.manual_seed(0)
    q = _mk()
    q.train()
    x = torch.randn(2, 5, 3)
    q(x)
    aa_labels = torch.randint(0, 4, (10,))
    mi = token_aa_mutual_information(q._last_qsoft, aa_labels)
    assert torch.isfinite(mi)
    assert float(mi.detach()) >= 0.0