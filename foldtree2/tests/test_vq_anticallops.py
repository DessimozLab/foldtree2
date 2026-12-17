"""CPU tests for VQ anti-collapse options + usage diagnostics.

Contract: defaults must reproduce historical behavior exactly; every new
mode is opt-in (vq_init='uniform_k', reset_periodic=False, anneal_steps=0,
cosine_vq=False, reset_strategy='randn').
"""
import math

import torch
import torch.nn.functional as F

from foldtree2.src.models.quantizers import VectorQuantizerEMA

D, K, N = 8, 6, 40


def _mk(**kw):
    torch.manual_seed(0)
    return VectorQuantizerEMA(num_embeddings=K, embedding_dim=D,
                              commitment_cost=0.9, **kw)


def _x(scale=1.0):
    torch.manual_seed(1)
    return torch.randn(N, D) * scale


def _batch():
    return torch.arange(N) // 8


# ---------------- defaults preserve historical behavior ----------------

def test_default_init_matches_historical_range():
    q = _mk()
    w = q.embeddings.weight.data
    assert w.abs().max().item() <= 1.0 / K + 1e-9


def test_default_options_stored():
    q = _mk()
    assert q.vq_init == 'uniform_k'
    assert q.reset_strategy == 'randn'
    assert q.reset_periodic is False
    assert q.anneal_steps == 0
    assert q.cosine_vq is False
    assert q.rotation_renorm is False


def test_default_forward_ste_and_finite_loss():
    q = _mk()
    q.train()
    x = _x()
    x.requires_grad_(True)
    w_before = q.embeddings.weight.data.clone()  # EMA mutates embeddings in-forward
    quantized, loss = q(x, batch=_batch())
    assert torch.isfinite(loss)
    # STE: forward value is the codeword (each row equals a pre-forward embedding row)
    flat = quantized.view(-1, D)
    diff = (flat.unsqueeze(1) - w_before.unsqueeze(0)).abs().sum(dim=2)  # [N,K]
    assert diff.min(dim=1).values.max().item() < 1e-5
    # ...while gradients flow through x
    loss.backward()
    assert x.grad is not None and x.grad.abs().sum().item() > 0
    assert q._tau_eff_used == 1.0  # annealing off by default


def test_anneal_off_by_default():
    q = _mk()
    q.train()
    q(_x(), batch=_batch())
    assert q._tau_eff_used == 1.0


# ---------------- fix 4: init scale ----------------

def test_uniform_unit_init():
    q = _mk(vq_init='uniform_unit')
    w = q.embeddings.weight.data
    assert w.abs().max().item() <= 1.0 + 1e-9
    assert w.abs().max().item() > 0.5  # actually spread, not degenerate


def test_kmeans_lazy_init_moves_codebook_toward_data():
    q = _mk(vq_init='kmeans')
    q.train()
    before = q.embeddings.weight.data.clone()
    x = _x()
    q(x, batch=_batch())
    after = q.embeddings.weight.data
    assert not torch.allclose(before, after)
    assert q._lazy_init_done
    # k-means++ centers are data rows refined by Lloyd => near the cloud
    d = torch.cdist(after, x).min(dim=1).values
    assert d.max().item() < 2.5


def test_unknown_init_rejected():
    try:
        _mk(vq_init='bogus')
        raised = False
    except ValueError:
        raised = True
    assert raised


# ---------------- fix 5: dead-code revival ----------------

def test_reset_gating_periodic():
    q = _mk(reset=True, reset_periodic=True, reset_interval=10)
    q.train()
    calls = []
    q.reset_unused_embeddings = lambda flat_x=None: calls.append(q._global_step)
    x, b = _x(), _batch()
    for _ in range(12):
        q(x, batch=b)
    assert calls == [10]  # only every 10th step


def test_reset_every_step_when_not_periodic():
    q = _mk(reset=True)  # historical: every training step
    q.train()
    calls = []
    q.reset_unused_embeddings = lambda flat_x=None: calls.append(q._global_step)
    x, b = _x(), _batch()
    for _ in range(3):
        q(x, batch=b)
    assert len(calls) == 3


def test_reset_sample_strategy_uses_batch_rows():
    q = _mk(reset_strategy='sample', reset_threshold=10**9)  # all codes unused
    x = _x()
    q.reset_unused_embeddings(flat_x=x)
    w = q.embeddings.weight.data
    dmin = (w.unsqueeze(1) - x.unsqueeze(0)).abs().sum(dim=2).min(dim=1).values
    assert dmin.max().item() < 1e-5, "revived rows must be exact batch rows"


def test_reset_split_strategy_clusters_around_top_code():
    q = _mk(reset_strategy='split', reset_threshold=1)
    x = _x()
    with torch.no_grad():
        q.embeddings.weight.data.copy_(torch.randn(K, D) * 0.01)
        q.embeddings.weight.data[0] = x.mean(dim=0)
        q.embedding_usage_count.copy_(torch.tensor([N] + [0] * (K - 1)))
    w_before = q.embeddings.weight.data.clone()
    q.reset_unused_embeddings(flat_x=x)
    w_after = q.embeddings.weight.data
    # dominant code (count N >= threshold 1) survives untouched
    assert torch.equal(w_after[0], w_before[0])
    noise_scale = float(w_before.std()) * 0.1 + 1e-6
    dev = (w_after[1:] - w_after[0]).abs().max().item()
    assert dev < noise_scale * 6 + 1e-9
    assert (q.embedding_usage_count[1:] == 0).all()


def test_reset_randn_is_historical_default():
    q = _mk(reset_strategy='randn', reset_threshold=10**9)
    before = q.embeddings.weight.data.clone()
    q.reset_unused_embeddings()  # no flat_x needed for randn
    after = q.embeddings.weight.data
    assert not torch.allclose(before, after)  # churned with N(0,1)


# ---------------- fix 6: assignment annealing ----------------

def test_anneal_tau_decays_to_kl_tau():
    q = _mk(anneal_steps=10, anneal_tau_start=10.0)
    q.train()
    x, b = _x(), _batch()
    q(x, batch=b)
    tau_early = q._tau_eff_used
    for _ in range(9):
        q(x, batch=b)
    tau_late = q._tau_eff_used
    assert tau_early > tau_late
    assert abs(tau_late - 1.0) < 1e-6  # cosine_anneal(10 -> 1, t=10, T=10) == end


def test_anneal_tau_start_estimated_from_data():
    q = _mk(anneal_steps=5)  # no explicit start => median-distance estimate
    q.train()
    x, b = _x(), _batch()
    q(x, batch=b)
    assert q._tau_start_est is not None and q._tau_start_est > 0
    assert q._tau_eff_used <= q._tau_start_est + 1e-9


# ---------------- fix 7: cosine VQ + rotation renorm ----------------

def test_cosine_assignment_scale_invariant():
    q = _mk(cosine_vq=True)
    q.eval()
    x = _x()
    i1, _ = q.discretize_z(x)
    i2, _ = q.discretize_z(x * 3.0)
    assert torch.equal(i1, i2)


def test_cosine_and_euclidean_geometries_differ():
    # codewords along a ray with different norms: euclidean prefers the
    # nearer-magnitude codeword, cosine prefers the direction
    torch.manual_seed(0)
    qe = VectorQuantizerEMA(num_embeddings=2, embedding_dim=2, commitment_cost=0.9)
    qc = VectorQuantizerEMA(num_embeddings=2, embedding_dim=2, commitment_cost=0.9,
                            cosine_vq=True)
    with torch.no_grad():
        for q in (qe, qc):
            q.embeddings.weight.data.copy_(torch.tensor([[1.0, 0.0], [2.0, 3.0]]))
    x = torch.tensor([[10.0, 0.0]])
    i_e, _ = qe.discretize_z(x)   # magnitude: ||x-e1||=9 < ||x-e2||~8.5 -> e1? see below
    i_c, _ = qc.discretize_z(x)   # direction: cos(e1)=1 -> e0
    assert int(i_c[0]) == 0
    assert int(i_e[0]) == 1


def test_cosine_forward_ste_and_renorm():
    q = _mk(cosine_vq=True, rotation_renorm=True)
    q.train()
    x = _x()
    x.requires_grad_(True)
    w_before = q.embeddings.weight.data.clone()  # EMA+renorm mutate embeddings in-forward
    quantized, loss = q(x, batch=_batch())
    assert torch.isfinite(loss)
    # STE: codeword direction (pre-forward, normalized) rescaled by ||x|| per row
    flat = quantized.view(-1, D)
    row_norms = x.detach().view(-1, D).norm(dim=1, keepdim=True)
    dirs = F.normalize(flat, dim=1)
    e_dirs = F.normalize(w_before, dim=1)
    d = (dirs.unsqueeze(1) - e_dirs.unsqueeze(0)).abs().sum(dim=2)
    assert d.min(dim=1).values.max().item() < 1e-4
    assert torch.allclose(flat.norm(dim=1), row_norms.squeeze(1), atol=1e-4)
    loss.backward()
    assert x.grad is not None and x.grad.abs().sum().item() > 0
    norms = q.embeddings.weight.data.norm(dim=1)
    assert torch.allclose(norms, torch.ones(K), atol=1e-5)  # renorm keeps sphere


# ---------------- diagnostics ----------------

def test_stale_pickled_instance_gets_class_defaults():
    # torch.load(weights_only=False) restores pickles bypassing __init__;
    # instances saved before the anti-collapse attrs must still run forward
    # with historical semantics via class-level fallbacks.
    q = _mk()
    for attr in ('vq_init', 'reset_strategy', 'reset_periodic', 'reset_interval',
                 'anneal_steps', 'anneal_tau_start', 'cosine_vq', 'rotation_renorm',
                 '_global_step', '_lazy_init_done', '_tau_start_est', '_tau_eff_used'):
        q.__dict__.pop(attr, None)
    assert q.vq_init == 'uniform_k' and q.cosine_vq is False
    assert q.reset_periodic is False and q.anneal_steps == 0
    assert q._global_step == 0 and q._tau_start_est is None
    q.train()
    quantized, loss = q(_x(), batch=_batch())
    assert torch.isfinite(loss)
    assert q._global_step == 1  # instance attr materialized on increment


def test_fresh_init_shadows_class_defaults():
    q = _mk(vq_init='uniform_unit', cosine_vq=True, reset_periodic=True)
    for attr in ('vq_init', 'cosine_vq', 'reset_periodic'):
        assert attr in q.__dict__, f"{attr} must be an instance attr"
    assert q.vq_init == 'uniform_unit' and q.cosine_vq is True and q.reset_periodic is True


def test_diagnostics_zero_counts():
    q = _mk()
    d = q.vq_usage_diagnostics()
    assert d['total_assignments'] == 0.0
    assert d['usage_entropy'] is None
    assert d['effective_alphabet'] is None


def test_diagnostics_values():
    q = _mk()
    counts = torch.zeros(K, dtype=torch.long)
    counts[0], counts[1] = 90, 10
    q.embedding_usage_count.copy_(counts)
    d = q.vq_usage_diagnostics(rare_share=0.05)
    p = torch.tensor([0.9, 0.1] + [0.0] * (K - 2), dtype=torch.float64)
    H = float(-(p * (p + 1e-12).log()).sum())
    assert abs(d['usage_entropy'] - H) < 1e-9
    assert abs(d['effective_alphabet'] - math.exp(H)) < 1e-9
    assert abs(d['usage_entropy_norm'] - H / math.log(K)) < 1e-9
    assert abs(d['top1_share'] - 0.9) < 1e-9
    assert abs(d['top5_share'] - 1.0) < 1e-9
    assert abs(d['rare_code_frac'] - 4 / 6) < 1e-9   # codes 2..5 below 0.05/6 share
    assert abs(d['zero_code_frac'] - 4 / 6) < 1e-9


def test_diagnostics_accumulate_during_training():
    q = _mk()
    q.train()
    x, b = _x(), _batch()
    for _ in range(3):
        q(x, batch=b)
    d = q.vq_usage_diagnostics()
    assert d['total_assignments'] == float(3 * N)
    assert d['effective_alphabet'] is not None and d['effective_alphabet'] >= 1.0