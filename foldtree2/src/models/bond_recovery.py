"""Tier-2 bond-channel recovery head/loss (D3, flag-gated).

mk2-built datasets carry 12-channel edge_attr on res->res edges:
[distance_or_weight, relation_onehot x5, bond_type_onehot x6] where the
bond one-hot columns are peptide_bond, contact, pi_stacking, ionic,
disulfide, hbond (see pdbgraphmk2.py build_edge_attr / _compute_bond_type_maps).
Legacy-built h5s have 1-D scalar edge_attr only; the training wiring
disables this term when that layout is detected.

The head reads residue latents + edge distance on contactPoints edges and
predicts rare chemical bond classes (disulfide, pi-stacking by default).
Positives are rare-event labels, so the loss auto-balances per batch via
pos_weight (capped) rather than plain BCE.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

# Column offsets of the bond-type one-hot block inside the mk2 12-channel
# edge_attr layout: [distance_or_weight, relation_onehot x5, bond_type_onehot x6].
BOND_CHANNEL_COLS = {
    'peptide_bond': 6,
    'contact': 7,
    'pi_stacking': 8,
    'ionic': 9,
    'disulfide': 10,
    'hbond': 11,
}

DEFAULT_BOND_CHANNELS = ('disulfide', 'pi_stacking')


class BondChannelHead(nn.Module):
    """Pairwise MLP: [z_src, z_dst, distance] -> per-channel class logits."""

    def __init__(self, latent_dim, hidden_dim=128, channel_names=DEFAULT_BOND_CHANNELS):
        super().__init__()
        self.channel_names = tuple(channel_names)
        self.mlp = nn.Sequential(
            nn.Linear(2 * latent_dim + 1, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, len(self.channel_names)),
        )

    def forward(self, z, edge_index, dist):
        src, dst = edge_index[0], edge_index[1]
        x = torch.cat([z[src], z[dst], dist.reshape(-1, 1).to(dtype=z.dtype)], dim=-1)
        return self.mlp(x)


def bond_channel_loss(logits, targets, pos_weight_cap=500.0):
    """Balanced BCE for rare bond classes.

    Args:
        logits: (E, C) per-channel logits in the head's channel order.
        targets: (E, C) float labels in {0, 1}, same channel order. Must be
            BINARY - mk2's coalesced bond columns carry 2.0 for mutual pairs
            (to_undirected sum at pdbgraphmk2.py :1328); binarize with > 0.5
            before calling.
        pos_weight_cap: cap on the auto pos_weight (neg/pos per channel).
            Measured on the 400-structure scratch mk2 subset (runs/d3_scratch_mk2/
            rarity_stats.json): disulfide ~1:3072 edges, pi_stacking ~1:470 -
            a cap of 50 leaves positives at ~1.6% of edge gradient mass; 500
            keeps them ~14% (disulfide) without letting single positives
            dominate.

    Returns:
        (loss, diag) with diag = {'n_edges': int, 'pos_counts': [floats]}.
    """
    n_edges, n_channels = logits.shape
    if n_edges == 0:
        return logits.sum() * 0.0, {'n_edges': 0, 'pos_counts': [0.0] * n_channels}
    pos = targets.sum(dim=0)
    neg = n_edges - pos
    pos_weight = (neg / pos.clamp_min(1.0)).clamp(max=pos_weight_cap)
    loss = F.binary_cross_entropy_with_logits(
        logits, targets, pos_weight=pos_weight, reduction='mean'
    )
    return loss, {'n_edges': int(n_edges),
                  'pos_counts': [float(c) for c in pos.detach().cpu().tolist()]}
