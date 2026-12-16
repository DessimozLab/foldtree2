"""D3 flag-gated auxiliary recovery terms for learn_monodecoder.

Kept in an importable module (unlike the trainer script, which executes
argparse at import time) so tests exercise the exact wiring used in
training. Both terms are flag-gated and constant-zero when their flag is
off, when the modules were not built, or when the batch lacks the mk2
targets/stores (warn-once via ``warn_state``). Fixed weights by design:
they intentionally bypass uncertainty weighting.

Tier-1 (``--sidechain-recovery``): SidechainRefiner predicts chi1-4
sin/cos and the CA->CB direction from the VQ residue latents. Targets:
  - chi GT: mk2 ``chi`` store (N, 8) = [sin(chi1), cos(chi1), ...]; mk2
    fills absent torsions with (0, 0), which are NOT scorable
    observations - the refiner's AA-type mask is extended with a
    zero-norm GT check so partial side chains are not scored as
    zero-angle observations.
  - cb_dir GT: R_true^T @ normalize(cbcoords - CA), the CA->CB unit
    vector in the residue local frame (R_true maps local->global).
    Gly has no CB (mk2 stores a pseudo-CB) and is masked by the
    refiner's cb_mask.
Tier-2 (``--bond-channel-recovery``): BondChannelHead reads
[z_src, z_dst, distance] on contactPoints edges and predicts rare bond
classes (disulfide, pi-stacking) from the mk2 12-channel edge_attr
bond one-hot block (cols 6-11).
"""

import torch

from foldtree2.src.models.bond_recovery import (
    BOND_CHANNEL_COLS,
    DEFAULT_BOND_CHANNELS,
    BondChannelHead,
    bond_channel_loss,
)
from foldtree2.src.models.sidechain_refiner import (
    SidechainRefiner,
    sidechain_total_loss,
)

CONTACT_ET = ('res', 'contactPoints', 'res')
_SIDECHAIN_STORES = ('chi', 'cbcoords', 'coords', 'R_true', 'AA')


def build_d3_modules(args, device):
    """Construct the flag-gated D3 recovery modules.

    Returns (sidechain_refiner, bond_head, aux_params); entries are None /
    empty when the corresponding flag is off, so optimizer wiring is inert.
    """
    sidechain_refiner = None
    bond_head = None
    if args.sidechain_recovery:
        sidechain_refiner = SidechainRefiner(
            latent_dim=args.embedding_dim, predict_rotamers=False
        ).to(device)
        print('D3 sidechain recovery: ENABLED (chi/CB aux targets; '
              'requires mk2 chi/cbcoords/coords/R_true stores)')
    if args.bond_channel_recovery:
        bond_head = BondChannelHead(latent_dim=args.embedding_dim).to(device)
        print(f'D3 bond-channel recovery: ENABLED ({bond_head.channel_names}; '
              'requires mk2 12-channel edge_attr)')
    aux_params = []
    if sidechain_refiner is not None:
        aux_params += list(sidechain_refiner.parameters())
    if bond_head is not None:
        aux_params += list(bond_head.parameters())
    return sidechain_refiner, bond_head, aux_params


def compute_d3_recovery_losses(args, data, z, out, edge_index,
                               sidechain_refiner, bond_head, device, warn_state):
    """Compute the flag-gated D3 auxiliary losses for one batch.

    Returns (sidechain_loss, bond_loss, diag). Both losses already include
    their weight multipliers; ``diag`` carries activity flags plus
    per-component values for logging (see D3Metrics.update).
    """
    sidechain_loss = torch.zeros((), device=device)
    bond_loss = torch.zeros((), device=device)
    diag = {'sidechain_active': False, 'bond_active': False}

    # ---- Tier-1: chi sin/cos + CB direction recovery ----
    if args.sidechain_recovery and sidechain_refiner is not None:
        if all(store in data.node_types for store in _SIDECHAIN_STORES):
            aa_idx = data['AA'].x.argmax(dim=1)
            ref = sidechain_refiner(
                z.float(),
                aa_idx,
                quat_pred=(out.get('quat_pred').float()
                           if out.get('quat_pred') is not None else None),
                trans_pred=(out.get('trans_pred').float()
                            if out.get('trans_pred') is not None else None),
                batch=(data['res'].batch
                       if getattr(data['res'], 'batch', None) is not None else None),
            )
            # chi GT: (N, 2*MAX_CHI) -> (N, MAX_CHI, 2) [sin, cos] pairs.
            true_chi = data['chi'].x.float().reshape(-1, ref['chi_sin_cos'].shape[1], 2)
            # mk2 fills absent torsions with (0, 0): zero-norm GT slots are
            # not observations - extend the AA-type mask so they are skipped.
            chi_mask = ref['chi_mask'] & (true_chi.norm(dim=-1) > 0)
            # cb_dir GT: CA->CB unit vector rotated into the local frame.
            # coords (N,3) = CA positions (mk2 builds it from arr['ca']);
            # R_true (N,3,3) is a separate store mapping local->global.
            ca = data['coords'].x.float()
            cb_vec = data['cbcoords'].x.float() - ca
            cb_global = cb_vec / (cb_vec.norm(dim=-1, keepdim=True) + 1e-8)
            r_true = data['R_true'].x.float()
            cb_dir_true = torch.einsum('nij,nj->ni', r_true.transpose(1, 2), cb_global)
            pred = dict(ref)
            pred['chi_mask'] = chi_mask
            for key in ('chi_sin_cos', 'cb_dir', 'chi_confidence'):
                pred[key] = pred[key].float()
            sc = sidechain_total_loss(
                pred,
                {'chi_sin_cos': true_chi, 'cb_dir': cb_dir_true},
            )
            sidechain_loss = args.sidechain_weight * sc['sidechain_total']
            diag.update({
                'sidechain_active': True,
                'chi_loss': float(sc['chi_loss'].item()),
                'cb_loss': float(sc['cb_loss'].item()),
                'chi_conf_loss': float(sc['chi_conf_loss'].item()),
                'n_chi_slots': int(chi_mask.numel()),
                'n_chi_scored': int(chi_mask.sum().item()),
            })
        elif not warn_state.get('sidechain_warned'):
            warn_state['sidechain_warned'] = True
            print('D3 sidechain recovery: batch lacks '
                  'chi/cbcoords/coords/R_true stores (mk2-built data required); '
                  'term idle for this run')

    # ---- Tier-2: rare bond-class recovery on contact edges ----
    if args.bond_channel_recovery and bond_head is not None:
        edge_store = data[CONTACT_ET] if CONTACT_ET in data.edge_types else None
        edge_attr = getattr(edge_store, 'edge_attr', None) if edge_store is not None else None
        if (edge_index is not None and edge_attr is not None
                and edge_attr.dim() == 2 and edge_attr.shape[1] >= 12):
            target_cols = [BOND_CHANNEL_COLS[name] for name in bond_head.channel_names]
            # mk2 builds contactPoints edge_attr via to_undirected(coalesce=sum)
            # (pdbgraphmk2.py :1328): the directed edge list is merged pair-wise,
            # so bond columns carry {0, 1, 2} (2.0 = both directions met the
            # criterion) and col 0 is 2x the true distance. BCE targets must be
            # binary -> threshold. Verified on the scratch subset 2026-12-16.
            targets = (edge_attr[:, target_cols] > 0.5).float()
            # Distance stays on the coalesced scale: uniform across all
            # contactPoints rows and the head is a learned MLP - halving it
            # would hard-code an assumption about edge-list symmetry.
            dist = edge_attr[:, 0].float()
            logits = bond_head(z.float(), edge_index, dist)
            raw_loss, bond_diag = bond_channel_loss(logits, targets)
            bond_loss = args.bond_channel_weight * raw_loss
            diag.update({
                'bond_active': True,
                'n_bond_edges': bond_diag['n_edges'],
                'bond_pos_counts': bond_diag['pos_counts'],
            })
        elif not warn_state.get('bond_warned'):
            warn_state['bond_warned'] = True
            print('D3 bond-channel recovery: contactPoints edge_attr is not the '
                  'mk2 12-channel layout; term idle for this run')

    return sidechain_loss, bond_loss, diag


class D3Metrics:
    """Per-epoch accumulators for D3 diagnostics (inert when flags off)."""

    def __init__(self, channel_names=None):
        self.channel_names = (tuple(channel_names) if channel_names
                              else tuple(DEFAULT_BOND_CHANNELS))
        self.reset()

    def reset(self):
        self.batches = 0
        self.chi = 0.0
        self.cb = 0.0
        self.chi_conf = 0.0
        self.bond = 0.0
        self.bond_edges = 0
        self.bond_pos = {name: 0 for name in self.channel_names}

    def update(self, diag, bond_loss_value):
        """Record one ACTIVE batch (diag from compute_d3_recovery_losses)."""
        self.batches += 1
        self.chi += diag.get('chi_loss', 0.0)
        self.cb += diag.get('cb_loss', 0.0)
        self.chi_conf += diag.get('chi_conf_loss', 0.0)
        self.bond += bond_loss_value
        if diag.get('bond_active'):
            self.bond_edges += diag.get('n_bond_edges', 0)
            for name, count in zip(self.channel_names, diag.get('bond_pos_counts', [])):
                self.bond_pos[name] += int(count)

    def averages(self):
        n = max(self.batches, 1)
        out = {
            'd3/batches': self.batches,
            'd3/chi_loss': self.chi / n,
            'd3/cb_loss': self.cb / n,
            'd3/chi_conf_loss': self.chi_conf / n,
            'd3/bond_loss': self.bond / n,
            'd3/bond_edges': self.bond_edges,
        }
        for name in self.channel_names:
            out[f'd3/bond_pos_{name}'] = self.bond_pos[name]
        return out
