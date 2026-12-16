"""P2-3: family-aware (OMA-group) code-distinguishability loss.

COMPARTMENTALIZED: everything here is inert unless learn_monodecoder is run
with --code-family-contrastive (which also requires --oma-group-map). With
the flag off, no dataset wrapper is built, no extra UW task is registered,
and the loss term is a constant zero that changes nothing.

Problem (docs/code_review_todo_2026-12-15.md P2-3): nothing in training
rewards discrete codes separating homologs — only continuous z is trained
and the alphabet is never decoded in-loop. Diagnostics finding #1
(runs/diagnostics_tcs_gap): homolog pairs are spuriously MORE divergent in
code space than in AA space (pdist_excess correlates -0.43 with TCS delta),
i.e. code usage carries non-phylogenetic noise.

Mechanism:
  * FamilyIdxWrapper attaches a per-structure OMA group id (graph-level
    int tensor; -1 = singleton/unknown) to each training sample so the
    collated batch carries data.family_idx (G, 1).
  * soft_code_usage: differentiable SOFT code usage per residue — cosine
    similarity between residue embedding z and codebook embeddings, scaled
    by 1/temperature, softmaxed. Hard nearest-neighbour discretization
    (the actual alphabet) is untouched; gradients flow through the soft
    assignment into z AND the codebook embeddings.
  * structure_usage: mean soft usage per structure (G, K), rows sum to 1.
  * code_family_contrastive_loss:
      pull = mean L1(usage_i, usage_j) over same-group pairs (gid >= 0)
      push = mean hinge max(0, margin - L1) over different-group pairs
      loss = pull_weight * pull + push_weight * push
    Same-group structures are pushed toward identical code-usage profiles
    (attacks pdist_excess directly); different-group structures are pushed
    apart beyond a margin (family-aware separability). No valid pairs ->
    zero loss.

Defaults live in learn_monodecoder's parser (--code-family-* flags).
"""
from __future__ import annotations

import torch
import torch.nn.functional as F


def get_codebook(quantizer) -> torch.Tensor:
    """(K, D) codebook embedding matrix from a VectorQuantizer(-EMA).

    Both classes in foldtree2/src/models/quantizers.py expose
    ``self.embeddings = nn.Embedding(...)``; the returned tensor keeps its
    grad_fn so the family term also shapes the codebook geometry.
    """
    emb = getattr(quantizer, 'embeddings', None)
    if emb is None:
        raise AttributeError(
            f'{type(quantizer).__name__} has no .embeddings attribute; '
            'expected VectorQuantizer or VectorQuantizerEMA')
    return getattr(emb, 'weight', emb)


def soft_code_usage(z: torch.Tensor, codebook: torch.Tensor,
                    temperature: float) -> torch.Tensor:
    """(N, D) residue embeddings -> (N, K) soft code-usage distribution.

    Cosine similarity / temperature, then softmax over codes. Scale-free
    in ||z||, so the temperature is the only sharpness knob.
    """
    if temperature <= 0:
        raise ValueError(f'temperature must be > 0, got {temperature}')
    zn = F.normalize(z, dim=-1, eps=1e-8)
    cn = F.normalize(codebook, dim=-1, eps=1e-8)
    logits = (zn @ cn.t()) / float(temperature)
    return F.softmax(logits, dim=-1)


def structure_usage(soft: torch.Tensor, batch: torch.Tensor,
                    num_graphs: int) -> torch.Tensor:
    """(N, K) per-residue soft usage + node->graph vector -> (G, K) means."""
    if num_graphs <= 0:
        return soft.new_zeros((0, soft.shape[1]))
    counts = torch.bincount(batch, minlength=num_graphs).clamp(min=1)
    sums = soft.new_zeros((num_graphs, soft.shape[1]))
    sums.index_add_(0, batch, soft)
    return sums / counts.unsqueeze(1)


def code_family_contrastive_loss(usage: torch.Tensor, group_ids: torch.Tensor,
                                 pull_weight: float = 0.1,
                                 push_weight: float = 0.1,
                                 margin: float = 0.25):
    """Family-aware pull/push over per-structure soft code usage.

    usage: (G, K) row-normalized; group_ids: (G,) long, -1 = singleton.
    Returns (loss, diag). loss is a differentiable scalar (or a detached
    zero when no valid pair exists); diag carries pair counts and component
    means for logging.
    """
    g = usage.shape[0]
    diag = {'n_same_pairs': 0, 'n_diff_pairs': 0, 'pull_l1': 0.0,
            'push_hinge': 0.0}
    zero = usage.new_zeros(())
    if g < 2:
        return zero, diag
    gid = group_ids.reshape(-1)
    if gid.shape[0] != g:
        raise ValueError(f'group_ids length {gid.shape[0]} != usage rows {g}')
    valid = gid >= 0
    if int(valid.sum()) < 2:
        return zero, diag
    # pairwise L1 between usage rows: (G, G)
    l1 = (usage.unsqueeze(0) - usage.unsqueeze(1)).abs().sum(-1)
    same = valid.unsqueeze(1) & valid.unsqueeze(0) & (gid.unsqueeze(1) == gid.unsqueeze(0))
    diff = valid.unsqueeze(1) & valid.unsqueeze(0) & (gid.unsqueeze(1) != gid.unsqueeze(0))
    iu = torch.triu(torch.ones(g, g, dtype=torch.bool, device=usage.device), 1)
    same &= iu
    diff &= iu
    n_same = int(same.sum())
    n_diff = int(diff.sum())
    diag['n_same_pairs'], diag['n_diff_pairs'] = n_same, n_diff
    loss = usage.new_zeros(())
    if n_same:
        pull = l1[same].mean()
        diag['pull_l1'] = float(pull.detach())
        loss = loss + pull_weight * pull
    if n_diff:
        push = (margin - l1[diff]).clamp(min=0.0).mean()
        diag['push_hinge'] = float(push.detach())
        loss = loss + push_weight * push
    return loss, diag


def code_family_term(z, batch, family_idx, codebook, *, temperature,
                     pull_weight, push_weight, margin, device):
    """One-call P2-3 term for the training loops (both precision paths).

    z: (N, D) or (N, 1, D) residue embeddings from the encoder;
    batch: node->graph vector (data['res'].batch);
    family_idx: graph-level (G, 1) or (G,) long tensor of OMA group ids
    (-1 = singleton/unknown), or None when the batch carries none;
    codebook: (K, D) embeddings from the quantizer.

    Returns (loss, diag). loss is a constant zero (no graph, no params)
    when family_idx is None, the batch is empty, or no valid pair exists —
    so with the flag off this is never even called by the wiring.
    """
    empty_diag = {'n_same_pairs': 0, 'n_diff_pairs': 0, 'pull_l1': 0.0,
                  'push_hinge': 0.0}
    zero = torch.tensor(0.0, device=device)
    if family_idx is None or batch.numel() == 0:
        return zero, empty_diag
    gids = family_idx.reshape(-1)
    num_graphs = int(batch.max().item()) + 1
    if gids.shape[0] != num_graphs:
        # Defensive: misaligned metadata must not silently corrupt the term.
        raise ValueError(
            f'family_idx has {gids.shape[0]} entries but the batch has '
            f'{num_graphs} graphs')
    if num_graphs < 2:
        return zero, empty_diag
    soft = soft_code_usage(z.reshape(-1, z.shape[-1]).float(),
                           codebook.float(), temperature)
    usage = structure_usage(soft, batch, num_graphs)
    return code_family_contrastive_loss(usage, gids,
                                        pull_weight=pull_weight,
                                        push_weight=push_weight,
                                        margin=margin)


class FamilyIdxWrapper(torch.utils.data.Dataset):
    """Delegates to an inner dataset; attaches a graph-level ``family_idx``
    int64 tensor of shape (1,): the OMA group id, or -1 for singleton /
    unknown. PyG Batch.from_data_list concatenates global tensor attributes,
    so the collated batch carries data.family_idx (G, 1).

    Only constructed when --code-family-contrastive is on; with the flag
    off the dataset pipeline is bit-identical to before.
    """

    def __init__(self, inner, group_ids):
        self.inner = inner
        self.group_ids = [None if g is None else int(g) for g in group_ids]
        if len(self.group_ids) != len(inner):
            raise ValueError(
                f'group_ids has {len(self.group_ids)} entries but the inner '
                f'dataset has {len(inner)}')

    def __len__(self):
        return len(self.inner)

    def __getattr__(self, name):
        # Transparent proxy for reads the training script makes on the raw
        # dataset (e.g. Subset.indices for the split-metadata json). The
        # wrapper preserves iteration order, so delegated indices stay valid.
        # Guard our own fields and dunders against recursion.
        if name.startswith('_') or name in ('inner', 'group_ids'):
            raise AttributeError(name)
        return getattr(self.inner, name)

    def __getitem__(self, i):
        sample = self.inner[i]
        gid = self.group_ids[i]
        sample.family_idx = torch.tensor([-1 if gid is None else gid],
                                         dtype=torch.long)
        return sample
