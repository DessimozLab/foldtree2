import unittest

import torch
import torch.nn as nn
from torch_geometric.data import HeteroData

from foldtree2.src.losses.fape import (
    backbone_dihedrals_from_n_ca_c,
    ca_local_step_targets,
    ca_bond_length_loss,
    ca_pairwise_distance_loss,
    ca_step_loss,
    coarse_backbone_dihedrals_from_ca_frames,
    coarse_backbone_atoms_from_ca_frames,
    coarse_backbone_fape_loss,
    coarse_ca_loss,
    distogram_loss,
    equivariant_ca_frame_rotmat,
    integrate_ca_steps,
    integrate_local_ca_steps,
    sample_random_pairs_by_batch,
    shift_prev_valid,
)
from foldtree2.src.models.mono_decoders import MultiMonoDecoder, Transformer_Geometry_Decoder
from foldtree2.src.graphs.pdbgraphmk2 import _dihedral_rad, _make_torsion_bins
from foldtree2.learn_geometry_lightning import GeometryFocusedModule, ca_torsion_targets
from foldtree2.src.models.se3_struct_decoder import StagedTransformerRefiner, se3_denoiser


class TestCoarseCALoss(unittest.TestCase):
    def test_atom_graph_has_mandatory_covalent_edges(self):
        adj = se3_denoiser._covalent_atom_contacts(num_residues=3, atoms_per_residue=4, device=torch.device("cpu"))
        ca_idx, c_idx, cb_idx, n_idx = 0, 1, 2, 3

        for residue_idx in range(3):
            base = residue_idx * 4
            for src_atom, dst_atom in ((n_idx, ca_idx), (ca_idx, c_idx), (ca_idx, cb_idx)):
                src = base + src_atom
                dst = base + dst_atom
                self.assertTrue(adj[src, dst])
                self.assertTrue(adj[dst, src])

        for residue_idx in range(2):
            src = residue_idx * 4 + c_idx
            dst = (residue_idx + 1) * 4 + n_idx
            self.assertTrue(adj[src, dst])
            self.assertTrue(adj[dst, src])

    def test_staged_step_coordinate_round_trip(self):
        coords = torch.tensor([
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [3.0, 1.0, 0.0],
            [0.0, 0.0, 0.0],
            [0.0, 2.0, 0.0],
        ])
        batch = torch.tensor([0, 0, 0, 1, 1])
        steps = StagedTransformerRefiner._coords_to_steps(coords, batch)
        rebuilt = StagedTransformerRefiner._coords_from_steps(steps, batch)
        self.assertTrue(torch.allclose(rebuilt, coords))

    def test_derived_frames_rotate_with_coordinates(self):
        generator = torch.Generator().manual_seed(17)
        random_matrix = torch.randn(3, 3, generator=generator)
        q, _ = torch.linalg.qr(random_matrix)
        if torch.linalg.det(q) < 0:
            q[:, 0] *= -1

        ca = torch.stack([
            torch.arange(7, dtype=torch.float32),
            torch.sin(torch.arange(7, dtype=torch.float32)),
            torch.cos(torch.arange(7, dtype=torch.float32)),
        ], dim=-1)
        n = ca + torch.tensor([[-0.5, 0.8, 0.2]]).expand_as(ca)
        c = ca + torch.tensor([[1.4, -0.3, 0.6]]).expand_as(ca)

        ca_rot = ca @ q.T
        n_rot = n @ q.T
        c_rot = c @ q.T

        R, t, _, _ = GeometryFocusedModule._frames_from_ca_only(ca)
        R_rot, t_rot, _, _ = GeometryFocusedModule._frames_from_ca_only(ca_rot)
        self.assertTrue(torch.allclose(R_rot, q @ R, atol=1e-5, rtol=1e-5))
        self.assertTrue(torch.allclose(t_rot, t @ q.T, atol=1e-5, rtol=1e-5))

        nca_R = GeometryFocusedModule._frames_from_n_ca_c(n, ca, c)
        nca_R_rot = GeometryFocusedModule._frames_from_n_ca_c(n_rot, ca_rot, c_rot)
        self.assertTrue(torch.allclose(nca_R_rot, q @ nca_R, atol=1e-5, rtol=1e-5))

    def test_two_residue_chain_flags_twist_undefined(self):
        # Every residue of a two-residue chain has perfectly collinear
        # neighbor-extrapolated segments, so CA geometry alone cannot fix a
        # twist about the tangent for either residue.
        ca = torch.tensor([[0.0, 0.0, 0.0], [1.0, 2.0, 0.5]])
        rot, twist_undefined = equivariant_ca_frame_rotmat(ca)
        self.assertTrue(torch.equal(twist_undefined, torch.tensor([True, True])))
        # The frame must still be a valid (numerically stable) orthonormal basis.
        identity = torch.eye(3).unsqueeze(0).expand(2, 3, 3)
        self.assertTrue(torch.allclose(rot @ rot.transpose(-1, -2), identity, atol=1e-5))

    def test_straight_chain_flags_only_collinear_residues(self):
        # A perfectly straight three-residue chain is collinear everywhere, but
        # a kinked one should only flag the undefined residue(s).
        straight = torch.tensor([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [2.0, 0.0, 0.0]])
        _, straight_undefined = equivariant_ca_frame_rotmat(straight)
        self.assertTrue(straight_undefined.all())

        kinked = torch.tensor([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [1.0, 1.0, 0.0], [2.0, 1.0, 0.0]])
        _, kinked_undefined = equivariant_ca_frame_rotmat(kinked)
        self.assertFalse(kinked_undefined[1])

    def test_ca_step_loss_requires_both_endpoints_confident(self):
        # Residues 0..3; only residue 2 is low-confidence.
        true_ca = torch.tensor([
            [0.0, 0.0, 0.0],
            [3.8, 0.0, 0.0],
            [7.6, 0.0, 0.0],
            [11.4, 0.0, 0.0],
        ])
        pred_steps = torch.zeros_like(true_ca)
        pred_steps[1:] = true_ca[1:] - true_ca[:-1]
        plddt = torch.tensor([1.0, 1.0, 0.0, 1.0])

        # Steps landing at 1 (0->1) and arriving via 2 (1->2, 2->3) all touch
        # residue 2 as an endpoint except step 0->1; only that step should count.
        loss = ca_step_loss(pred_steps, true_ca, plddt=plddt, plddt_thresh=0.5)
        self.assertTrue(torch.isclose(loss, torch.tensor(0.0), atol=1e-5))

        # Perturb only the step that should be excluded (landing at residue 2);
        # the masked loss must stay zero even though the raw steps disagree there.
        bad_steps = pred_steps.clone()
        bad_steps[2] += 5.0
        masked_loss = ca_step_loss(bad_steps, true_ca, plddt=plddt, plddt_thresh=0.5)
        self.assertTrue(torch.isclose(masked_loss, torch.tensor(0.0), atol=1e-5))
        unmasked_loss = ca_step_loss(bad_steps, true_ca)
        self.assertGreater(float(unmasked_loss), 0.1)

    def test_ca_bond_and_pairwise_losses_require_both_endpoints_confident(self):
        true_ca = torch.tensor([
            [0.0, 0.0, 0.0],
            [3.8, 0.0, 0.0],
            [7.6, 0.0, 0.0],
            [11.4, 0.0, 0.0],
        ])
        pred_steps = torch.zeros_like(true_ca)
        pred_steps[1:] = true_ca[1:] - true_ca[:-1]
        pred_steps[2] = torch.tensor([100.0, 0.0, 0.0])  # only touches residue 2
        plddt = torch.tensor([1.0, 1.0, 0.0, 1.0])

        bond_masked = ca_bond_length_loss(pred_steps, plddt=plddt, plddt_thresh=0.5)
        self.assertTrue(torch.isclose(bond_masked, torch.tensor(0.0), atol=1e-5))
        bond_unmasked = ca_bond_length_loss(pred_steps)
        self.assertGreater(float(bond_unmasked), 1.0)

        pred_ca = true_ca.clone()
        pred_ca[2] += 100.0
        pairwise_masked = ca_pairwise_distance_loss(pred_ca, true_ca, min_seq_sep=1, plddt=plddt, plddt_thresh=0.5)
        self.assertTrue(torch.isclose(pairwise_masked, torch.tensor(0.0), atol=1e-5))
        pairwise_unmasked = ca_pairwise_distance_loss(pred_ca, true_ca, min_seq_sep=1)
        self.assertGreater(float(pairwise_unmasked), 1.0)

    def test_shift_prev_valid_marks_chain_starts_false(self):
        valid = torch.tensor([True, True, False, True])
        batch = torch.tensor([0, 0, 1, 1])
        prev_valid = shift_prev_valid(valid, batch_idx=batch)
        # Chain starts (residues 0 and 2) have no previous residue.
        self.assertEqual(prev_valid.tolist(), [False, True, False, False])

    def _rot_z(self, angle):
        c = torch.cos(torch.tensor(angle))
        s = torch.sin(torch.tensor(angle))
        return torch.tensor(
            [
                [c, -s, 0.0],
                [s, c, 0.0],
                [0.0, 0.0, 1.0],
            ]
        )

    def test_integrate_ca_steps_single_chain(self):
        steps = torch.zeros(5, 3)
        steps[1:, 0] = 3.8

        coords = integrate_ca_steps(steps)

        expected = torch.tensor(
            [
                [0.0, 0.0, 0.0],
                [3.8, 0.0, 0.0],
                [7.6, 0.0, 0.0],
                [11.4, 0.0, 0.0],
                [15.2, 0.0, 0.0],
            ]
        )
        self.assertTrue(torch.allclose(coords, expected, atol=1e-5))

    def test_integrate_ca_steps_resets_per_batch(self):
        steps = torch.zeros(5, 3)
        steps[[1, 2, 4], 0] = 3.8
        batch = torch.tensor([0, 0, 0, 1, 1])

        coords = integrate_ca_steps(steps, batch_idx=batch)

        expected = torch.tensor(
            [
                [0.0, 0.0, 0.0],
                [3.8, 0.0, 0.0],
                [7.6, 0.0, 0.0],
                [0.0, 0.0, 0.0],
                [3.8, 0.0, 0.0],
            ]
        )
        self.assertTrue(torch.allclose(coords, expected, atol=1e-5))

    def test_coarse_ca_loss_is_zero_for_matching_trace(self):
        steps = torch.zeros(5, 3)
        steps[1:, 0] = 3.8
        coords = integrate_ca_steps(steps)

        loss, components = coarse_ca_loss(
            steps,
            coords,
            pred_ca=coords,
            return_components=True,
        )

        self.assertLess(float(loss), 1e-6)
        self.assertLess(float(components["step"]), 1e-6)
        self.assertLess(float(components["bond"]), 1e-6)
        self.assertLess(float(components["pairwise"]), 1e-6)

    def test_local_ca_steps_round_trip_with_previous_frames(self):
        frames = torch.stack(
            [
                torch.eye(3),
                self._rot_z(0.3),
                self._rot_z(-0.2),
                self._rot_z(0.7),
            ]
        )
        local_steps = torch.tensor(
            [
                [0.0, 0.0, 0.0],
                [3.8, 0.2, 0.0],
                [3.7, -0.4, 0.1],
                [3.6, 0.3, -0.2],
            ]
        )

        coords = integrate_local_ca_steps(local_steps, frames, frame_offset="prev")
        target_steps, mask = ca_local_step_targets(coords, frames, frame_offset="prev")

        self.assertTrue(torch.equal(mask, torch.tensor([False, True, True, True])))
        self.assertTrue(torch.allclose(target_steps, local_steps, atol=1e-5))

    def test_local_ca_steps_round_trip_resets_per_batch(self):
        frames = torch.stack(
            [
                torch.eye(3),
                self._rot_z(0.5),
                self._rot_z(-0.5),
                torch.eye(3),
                self._rot_z(1.0),
            ]
        )
        local_steps = torch.tensor(
            [
                [0.0, 0.0, 0.0],
                [3.8, 0.0, 0.0],
                [3.7, 0.5, 0.0],
                [0.0, 0.0, 0.0],
                [3.6, -0.2, 0.1],
            ]
        )
        batch = torch.tensor([0, 0, 0, 1, 1])

        coords = integrate_local_ca_steps(local_steps, frames, batch_idx=batch, frame_offset="prev")
        target_steps, mask = ca_local_step_targets(coords, frames, batch_idx=batch, frame_offset="prev")

        self.assertTrue(torch.equal(mask, torch.tensor([False, True, True, False, True])))
        self.assertTrue(torch.allclose(target_steps, local_steps, atol=1e-5))

    def test_coarse_ca_loss_is_zero_for_matching_local_trace(self):
        frames = torch.stack([torch.eye(3), self._rot_z(0.4), self._rot_z(-0.2), self._rot_z(0.9)])
        local_steps = torch.tensor(
            [
                [0.0, 0.0, 0.0],
                [3.8, 0.0, 0.0],
                [3.8, 0.1, 0.0],
                [3.7, -0.2, 0.2],
            ]
        )
        coords = integrate_local_ca_steps(local_steps, frames, frame_offset="prev")

        loss, components = coarse_ca_loss(
            local_steps,
            coords,
            frames=frames,
            frame_offset="prev",
            bond_weight=0.0,
            return_components=True,
        )

        self.assertLess(float(loss), 1e-5)
        self.assertLess(float(components["step"]), 1e-6)
        self.assertLess(float(components["pairwise"]), 1e-6)

    def test_coarse_backbone_atoms_follow_ca_and_frames(self):
        ca = torch.tensor([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])
        frames = torch.stack([torch.eye(3), self._rot_z(0.5)])

        atoms = coarse_backbone_atoms_from_ca_frames(ca, frames)

        self.assertEqual(tuple(atoms.shape), (2, 3, 3))
        self.assertTrue(torch.allclose(atoms[:, 0], ca))
        self.assertTrue(torch.isfinite(atoms).all())
        self.assertGreater(float((atoms[:, 1] - ca).norm(dim=-1).mean()), 1.0)
        self.assertGreater(float((atoms[:, 2] - ca).norm(dim=-1).mean()), 1.0)

    def test_coarse_backbone_fape_is_zero_for_identical_atoms(self):
        ca = torch.tensor(
            [
                [0.0, 0.0, 0.0],
                [3.8, 0.0, 0.0],
                [7.6, 0.5, 0.0],
            ]
        )
        frames = torch.stack([torch.eye(3), self._rot_z(0.2), self._rot_z(-0.1)])
        atoms = coarse_backbone_atoms_from_ca_frames(ca, frames)

        loss = coarse_backbone_fape_loss(atoms, atoms, frames, frames, ca, ca)

        self.assertTrue(torch.isclose(loss, torch.tensor(0.0), atol=1e-6))

    def test_backbone_dihedrals_from_n_ca_c_masks_chain_ends(self):
        n = torch.tensor(
            [
                [-0.5, 1.0, 0.0],
                [3.3, 1.1, 0.2],
                [7.1, 1.0, -0.2],
            ]
        )
        ca = torch.tensor(
            [
                [0.0, 0.0, 0.0],
                [3.8, 0.0, 0.0],
                [7.6, 0.2, 0.0],
            ]
        )
        c = torch.tensor(
            [
                [1.5, 0.0, 0.1],
                [5.3, 0.2, -0.1],
                [9.1, 0.3, 0.2],
            ]
        )

        angles, mask = backbone_dihedrals_from_n_ca_c(n, ca, c)

        self.assertEqual(tuple(angles.shape), (3, 3))
        self.assertEqual(tuple(mask.shape), (3, 3))
        self.assertTrue(torch.isfinite(angles).all())
        self.assertTrue(torch.equal(mask[:, 0], torch.tensor([False, True, True])))
        self.assertTrue(torch.equal(mask[:, 1], torch.tensor([True, True, False])))
        self.assertTrue(torch.equal(mask[:, 2], torch.tensor([True, True, False])))

    def test_coarse_backbone_dihedrals_from_frames_are_finite(self):
        ca = torch.tensor(
            [
                [0.0, 0.0, 0.0],
                [3.8, 0.0, 0.0],
                [7.6, 0.5, 0.0],
                [11.2, 0.8, 0.2],
            ]
        )
        frames = torch.stack([torch.eye(3), self._rot_z(0.2), self._rot_z(-0.1), self._rot_z(0.4)])

        angles, mask = coarse_backbone_dihedrals_from_ca_frames(ca, frames)

        self.assertEqual(tuple(angles.shape), (4, 3))
        self.assertTrue(torch.isfinite(angles).all())
        self.assertEqual(int(mask.sum()), 9)

    def test_multi_decoder_coarse_ca_outputs_are_finite(self):
        data = HeteroData()
        data["res"].x = torch.randn(7, 12)
        data["positions"].x = torch.randn(7, 256)
        data["coords"].x = torch.stack(
            [
                torch.arange(7, dtype=torch.float32) * 3.8,
                torch.zeros(7),
                torch.zeros(7),
            ],
            dim=-1,
        )

        model = MultiMonoDecoder(
            {
                "coarse_ca": {
                    "in_channels": {"res": 12},
                    "hidden_dim": 16,
                    "layers": 1,
                    "nheads": 4,
                    "dropout": 0.0,
                }
            }
        )

        out = model(data)
        self.assertEqual(tuple(out["ca_steps_pred"].shape), (7, 3))
        self.assertEqual(tuple(out["ca_coords_pred"].shape), (7, 3))
        self.assertTrue(torch.isfinite(out["ca_steps_pred"]).all())
        self.assertTrue(torch.isfinite(out["ca_coords_pred"]).all())

        loss = coarse_ca_loss(
            out["ca_steps_pred"],
            data["coords"].x,
            pred_ca=out["ca_coords_pred"],
        )
        self.assertTrue(torch.isfinite(loss))

    def test_transformer_geometry_decoder_has_separate_geometry_heads(self):
        data = HeteroData()
        data["res"].x = torch.randn(6, 8)
        data["positions"].x = torch.randn(6, 256)

        model = Transformer_Geometry_Decoder(
            in_channels={"res": 8},
            hidden_channels={("res", "backbone", "res"): [16, 16, 16]},
            concat_positions=True,
            nheads=4,
            layers=1,
            RTdecoder_hidden=[16, 12, 8],
            rotationdecoder_hidden=[16, 12, 8],
            castepdecoder_hidden=[16, 12, 8],
            ssdecoder_hidden=[16, 12, 8],
            anglesdecoder_hidden=[16, 12, 8],
            dropout=0.0,
            residual=False,
            output_rt=True,
            output_ca_steps=True,
            output_ss=True,
            output_angles=True,
        )

        out = model(data)

        self.assertIn("quat_head", model.head)
        self.assertIn("trans_head", model.head)
        self.assertIn("ca_step_head", model.head)
        self.assertIsNot(model.head["quat_head"], model.head["trans_head"])
        self.assertEqual(tuple(out["rt_pred"].shape), (6, 7))
        self.assertEqual(tuple(out["ca_step_pred"].shape), (6, 3))
        self.assertTrue(torch.isfinite(out["rt_pred"]).all())
        self.assertTrue(torch.isfinite(out["quat_pred"]).all())
        self.assertTrue(torch.isfinite(out["trans_pred"]).all())
        self.assertTrue(torch.isfinite(out["ca_step_pred"]).all())
        self.assertIsNot(out["quat_pred"], out["rt_pred"][..., :4])
        self.assertIsNot(out["trans_pred"], out["rt_pred"][..., 4:])
        self.assertIsNot(out["ca_step_pred"], out["rt_pred"][..., 4:])


class _StubEncoder(nn.Module):
    """Minimal encoder stand-in for geometry-module loss tests."""

    def forward(self, data):
        return torch.randn(data["res"].x.shape[0], 10), None


class TestTransformerDistogram(unittest.TestCase):
    def _make_data(self, n_res: int = 6) -> HeteroData:
        data = HeteroData()
        data["res"].x = torch.randn(n_res, 10)
        data["res"].batch = torch.zeros(n_res, dtype=torch.long)
        data["positions"].x = torch.randn(n_res, 256)
        data["coords"].x = torch.randn(n_res, 3) * 6.0
        data["R_true"].x = torch.eye(3).expand(n_res, 3, 3).clone()
        data["t_true"].x = torch.randn(n_res, 3)
        return data

    def _make_decoder(self, **extra) -> Transformer_Geometry_Decoder:
        kwargs = dict(
            in_channels={"res": 10},
            hidden_channels={("res", "backbone", "res"): [16, 16, 16]},
            concat_positions=True,
            nheads=4,
            layers=1,
            RTdecoder_hidden=[16, 12, 8],
            rotationdecoder_hidden=[16, 12, 8],
            castepdecoder_hidden=[16, 12, 8],
            ssdecoder_hidden=[16, 12, 8],
            anglesdecoder_hidden=[16, 12, 8],
            dropout=0.0,
            residual=False,
        )
        kwargs.update(extra)
        return Transformer_Geometry_Decoder(**kwargs)

    def _make_module(self, decoder, **extra) -> GeometryFocusedModule:
        kwargs = dict(
            encoder=_StubEncoder(),
            transformer_geom_decoder=decoder,
            learning_rate=1e-4,
            weight_decay=0.0,
            lr_scheduler_name="none",
            lr_scheduler_interval="epoch",
            lr_scheduler_frequency=1,
            lr_scheduler_monitor="train/loss_epoch",
            lr_warmup_epochs=0,
            lr_min=1e-6,
            lr_step_size=10,
            lr_gamma=0.1,
            max_epochs=1,
            clip_grad_norm=1.0,
            cache_flush_interval=0,
            gc_collect_interval=0,
            use_cuda_ipc_collect=False,
            use_uncertainty_weighting=False,
            use_se3=False,
            use_frame_fape_loss=False,
            use_quat_geodesic_loss=False,
            use_decoder_angle_loss=False,
            use_coarse_ca_loss=False,
            use_coarse_backbone_loss=False,
        )
        kwargs.update(extra)
        return GeometryFocusedModule(**kwargs)

    def test_distogram_head_is_flag_gated(self):
        model = self._make_decoder(output_edge_logits=True, distogram_bins=8)
        self.assertIn("edge_logits_mlp", model.head)

        plain = self._make_decoder()
        self.assertNotIn("edge_logits_mlp", plain.head)
        with self.assertRaises(RuntimeError):
            plain.pair_edge_logits(torch.randn(6, 16), torch.tensor([[0, 1], [2, 3]]))

    def test_pair_edge_logits_shape_symmetry_and_finiteness(self):
        torch.manual_seed(0)
        model = self._make_decoder(output_edge_logits=True, distogram_bins=8)
        data = self._make_data()
        z = model(data)["z"]
        pairs = torch.tensor([[0, 1, 2, 5], [3, 4, 5, 0]])

        logits = model.pair_edge_logits(z, pairs)
        self.assertEqual(tuple(logits.shape), (4, 8))
        self.assertTrue(torch.isfinite(logits).all())
        # Distogram supervision is order-agnostic: both orientations agree.
        self.assertTrue(torch.allclose(logits, model.pair_edge_logits(z, pairs.flip(0)), atol=1e-5))

        out = model(data, contact_pred_index=pairs)
        self.assertIsNotNone(out["edge_logits"])
        self.assertEqual(tuple(out["edge_logits"].shape), (4, 8))
        self.assertIsNone(model(data)["edge_logits"])

    def test_distogram_loss_is_finite_and_trains_head(self):
        torch.manual_seed(0)
        model = self._make_decoder(output_edge_logits=True, distogram_bins=8)
        data = self._make_data()
        out = model(data)
        z = out["z"]
        pairs = sample_random_pairs_by_batch(
            batch=data["res"].batch,
            n_nodes=z.shape[0],
            pairs_per_graph=32,
            min_seq_sep=1,
        )
        logits = model.pair_edge_logits(z, pairs)
        loss = distogram_loss(
            logits,
            data["coords"].x,
            pairs,
            no_bins=8,
            min_bin=2.0,
            max_bin=21.0,
        )
        self.assertEqual(tuple(loss.shape), (pairs.shape[1],))
        self.assertTrue(torch.isfinite(loss).all())
        loss.mean().backward()
        grad = model.head["edge_logits_mlp"][0].weight.grad
        self.assertIsNotNone(grad)
        self.assertTrue(torch.isfinite(grad).all())
        self.assertGreater(float(grad.abs().sum()), 0.0)

    def test_distogram_loss_term_flag_gating(self):
        torch.manual_seed(0)
        data = self._make_data()
        decoder = self._make_decoder(output_edge_logits=True, distogram_bins=8)

        # Flag off (default): no distogram term even with the head built.
        module_off = self._make_module(decoder, use_quat_geodesic_loss=True)
        _, raw_off, _, _, _ = module_off._compute_total_loss(data.clone())
        self.assertNotIn("distogram", raw_off)

        # Flag on: term appears, weight folds in, gradient reaches the head.
        module_on = self._make_module(
            decoder,
            use_distogram_loss=True,
            distogram_weight=0.5,
            distogram_bins=8,
            distogram_pairs_per_graph=64,
        )
        total, raw_on, weighted_on, _, _ = module_on._compute_total_loss(data.clone())
        self.assertIn("distogram", raw_on)
        self.assertTrue(torch.isfinite(raw_on["distogram"]))
        self.assertTrue(torch.allclose(weighted_on["distogram"], raw_on["distogram"]))
        ce = float(raw_on["distogram"]) / 0.5
        # A freshly initialized head should sit near uniform CE over 8 bins.
        self.assertGreater(ce, 1.0)
        total.backward()
        grad = decoder.head["edge_logits_mlp"][0].weight.grad
        self.assertIsNotNone(grad)
        self.assertGreater(float(grad.abs().sum()), 0.0)

    def test_distogram_loss_requires_head_and_matching_bins(self):
        torch.manual_seed(0)
        data = self._make_data()

        # Loss enabled but decoder built without the head: clear error.
        plain_decoder = self._make_decoder()
        module = self._make_module(plain_decoder, use_distogram_loss=True, distogram_bins=8)
        with self.assertRaises(RuntimeError):
            module._compute_total_loss(data.clone())

        # Head bin count must match the loss bin count.
        decoder = self._make_decoder(output_edge_logits=True, distogram_bins=8)
        module = self._make_module(decoder, use_distogram_loss=True, distogram_bins=16)
        with self.assertRaises(RuntimeError):
            module._compute_total_loss(data.clone())

    def test_frame_dependent_losses_guard_when_outputs_disabled(self):
        torch.manual_seed(0)
        data = self._make_data()

        # --no-output-rt: frame losses are skipped, distogram still works.
        decoder = self._make_decoder(output_rt=False, output_edge_logits=True, distogram_bins=8)
        module = self._make_module(
            decoder,
            use_distogram_loss=True,
            distogram_bins=8,
            distogram_pairs_per_graph=64,
            use_quat_geodesic_loss=True,
        )
        _, raw, _, _, _ = module._compute_total_loss(data.clone())
        self.assertIn("distogram", raw)
        self.assertNotIn("quat_geodesic", raw)

        # Coarse-backbone loss without frames raises a clear error.
        module = self._make_module(
            decoder,
            use_coarse_backbone_loss=True,
            distogram_bins=8,
            distogram_pairs_per_graph=64,
        )
        with self.assertRaises(RuntimeError):
            module._compute_total_loss(data.clone())


class TestBurialTorsionHeads(unittest.TestCase):
    def _make_data(self, n_res: int = 8) -> HeteroData:
        data = HeteroData()
        data["res"].x = torch.randn(n_res, 10)
        data["res"].batch = torch.zeros(n_res, dtype=torch.long)
        data["positions"].x = torch.randn(n_res, 256)
        data["coords"].x = torch.randn(n_res, 3) * 6.0
        data["R_true"].x = torch.eye(3).expand(n_res, 3, 3).clone()
        data["t_true"].x = torch.randn(n_res, 3)
        data["burial_bin"].x = torch.tensor([[float(i % 3)] for i in range(n_res)])
        data["torsion_bin"].x = torch.tensor([[float(i % 12)] for i in range(n_res)])
        return data

    def _make_decoder(self, **extra) -> Transformer_Geometry_Decoder:
        kwargs = dict(
            in_channels={"res": 10},
            hidden_channels={("res", "backbone", "res"): [16, 16, 16]},
            concat_positions=True,
            nheads=4,
            layers=1,
            anglesdecoder_hidden=[16, 12, 8],
            dropout=0.0,
            residual=False,
        )
        kwargs.update(extra)
        return Transformer_Geometry_Decoder(**kwargs)

    def _make_module(self, decoder, **extra) -> GeometryFocusedModule:
        kwargs = dict(
            encoder=_StubEncoder(),
            transformer_geom_decoder=decoder,
            learning_rate=1e-4,
            weight_decay=0.0,
            lr_scheduler_name="none",
            lr_scheduler_interval="epoch",
            lr_scheduler_frequency=1,
            lr_scheduler_monitor="train/loss_epoch",
            lr_warmup_epochs=0,
            lr_min=1e-6,
            lr_step_size=10,
            lr_gamma=0.1,
            max_epochs=1,
            clip_grad_norm=1.0,
            cache_flush_interval=0,
            gc_collect_interval=0,
            use_cuda_ipc_collect=False,
            use_uncertainty_weighting=False,
            use_se3=False,
            use_frame_fape_loss=False,
            use_quat_geodesic_loss=False,
            use_decoder_angle_loss=False,
            use_coarse_ca_loss=False,
            use_coarse_backbone_loss=False,
        )
        kwargs.update(extra)
        return GeometryFocusedModule(**kwargs)

    def test_heads_are_flag_gated(self):
        data = self._make_data()
        model = self._make_decoder(
            output_burial=True,
            burial_bins=3,
            output_torsion_bins=True,
            torsion_bins=12,
            output_torsion_angle=True,
        )
        self.assertIn("burial_head", model.head)
        self.assertIn("torsion_bin_head", model.head)
        self.assertIn("torsion_angle_head", model.head)

        out = model(data)
        self.assertEqual(tuple(out["burial_logits"].shape), (8, 3))
        self.assertEqual(tuple(out["torsion_bin_logits"].shape), (8, 12))
        self.assertEqual(tuple(out["torsion_angle_pred"].shape), (8,))
        for key in ("burial_logits", "torsion_bin_logits", "torsion_angle_pred"):
            self.assertTrue(torch.isfinite(out[key]).all())

        plain = self._make_decoder()
        self.assertNotIn("burial_head", plain.head)
        self.assertNotIn("torsion_bin_head", plain.head)
        self.assertNotIn("torsion_angle_head", plain.head)
        out_plain = plain(data)
        self.assertIsNone(out_plain["burial_logits"])
        self.assertIsNone(out_plain["torsion_bin_logits"])
        self.assertIsNone(out_plain["torsion_angle_pred"])

    def test_ca_torsion_targets_match_dataset_bins(self):
        import numpy as np

        rng = np.random.default_rng(3)
        ca = rng.uniform(-20, 20, size=(9, 3)).astype(np.float32)
        np_bins = _make_torsion_bins(ca, n_bins=12)
        targets = ca_torsion_targets(torch.from_numpy(ca))

        # Binning the regression targets must reproduce the dataset's track.
        wrapped = (targets.numpy() + np.pi) % (2.0 * np.pi)
        edges = np.linspace(0.0, 2.0 * np.pi, 13, dtype=np.float32)[1:-1].tolist()
        torch_bins = np.digitize(wrapped, bins=np.asarray(edges, dtype=np.float32), right=False)
        self.assertTrue(np.array_equal(torch_bins, np_bins))

        # Interior residues match the scalar numpy dihedral convention.
        for j in range(1, 9 - 3):
            ref = _dihedral_rad(ca[j - 1], ca[j], ca[j + 1], ca[j + 2])
            self.assertAlmostEqual(float(targets[j]), ref, places=5)

        # Chains shorter than 4 residues are zeros; per-chain batching resets.
        short = torch.randn(3, 3)
        self.assertTrue(torch.allclose(ca_torsion_targets(short), torch.zeros(3)))
        batched = torch.tensor([0, 0, 0, 0, 0, 1, 1, 1])
        mixed = torch.randn(8, 3)
        single = ca_torsion_targets(mixed, batched)
        per_chain0 = ca_torsion_targets(mixed[:5])
        per_chain1 = ca_torsion_targets(mixed[5:])
        self.assertTrue(torch.allclose(single[:5], per_chain0))
        self.assertTrue(torch.allclose(single[5:], per_chain1))

    def test_burial_torsion_losses_flag_gating(self):
        torch.manual_seed(0)
        data = self._make_data()
        decoder = self._make_decoder(
            output_burial=True,
            output_torsion_bins=True,
            output_torsion_angle=True,
        )

        # Flags off: no terms (baseline term keeps the batch valid).
        module_off = self._make_module(decoder, use_quat_geodesic_loss=True)
        _, raw_off, _, _, _ = module_off._compute_total_loss(data.clone())
        for key in ("burial", "torsion_bin", "torsion_angle"):
            self.assertNotIn(key, raw_off)

        # Flags on: terms appear, finite, gradients reach every head.
        module_on = self._make_module(
            decoder,
            use_burial_loss=True,
            use_torsion_bin_loss=True,
            use_torsion_angle_loss=True,
            use_quat_geodesic_loss=True,
        )
        total, raw_on, _, _, _ = module_on._compute_total_loss(data.clone())
        for key in ("burial", "torsion_bin", "torsion_angle"):
            self.assertIn(key, raw_on)
            self.assertTrue(torch.isfinite(raw_on[key]))
        total.backward()
        for name in ("burial_head", "torsion_bin_head", "torsion_angle_head"):
            grad = decoder.head[name][0].weight.grad
            self.assertIsNotNone(grad)
            self.assertGreater(float(grad.abs().sum()), 0.0)

    def test_burial_torsion_error_paths(self):
        torch.manual_seed(0)
        data = self._make_data()
        decoder = self._make_decoder(
            output_burial=True,
            output_torsion_bins=True,
            output_torsion_angle=True,
        )

        # Missing dataset tracks raise clear errors.
        data_no_burial = data.clone()
        del data_no_burial["burial_bin"]
        module = self._make_module(decoder, use_burial_loss=True)
        with self.assertRaises(RuntimeError):
            module._compute_total_loss(data_no_burial.clone())

        data_no_torsion = data.clone()
        del data_no_torsion["torsion_bin"]
        module = self._make_module(decoder, use_torsion_bin_loss=True)
        with self.assertRaises(RuntimeError):
            module._compute_total_loss(data_no_torsion.clone())

        # Decoder without the requested head raises a clear error.
        plain = self._make_decoder()
        module = self._make_module(plain, use_torsion_angle_loss=True)
        with self.assertRaises(RuntimeError):
            module._compute_total_loss(data.clone())

        # Bin-count mismatches raise clear errors.
        module = self._make_module(decoder, use_burial_loss=True, burial_bins=4)
        with self.assertRaises(RuntimeError):
            module._compute_total_loss(data.clone())
        module = self._make_module(decoder, use_torsion_bin_loss=True, torsion_bins=6)
        with self.assertRaises(RuntimeError):
            module._compute_total_loss(data.clone())


class TestCnnAaHead(unittest.TestCase):
    def _make_data(self, n_res: int = 8, batch=None) -> HeteroData:
        data = HeteroData()
        data["res"].x = torch.randn(n_res, 10)
        data["res"].batch = torch.zeros(n_res, dtype=torch.long) if batch is None else batch
        data["positions"].x = torch.randn(n_res, 256)
        data["coords"].x = torch.randn(n_res, 3) * 6.0
        data["AA"].x = torch.nn.functional.one_hot(torch.arange(n_res) % 20, 20).float()
        data["R_true"].x = torch.eye(3).expand(n_res, 3, 3).clone()
        data["t_true"].x = torch.randn(n_res, 3)
        return data

    def _make_decoder(self, **extra) -> Transformer_Geometry_Decoder:
        kwargs = dict(
            in_channels={"res": 10},
            hidden_channels={("res", "backbone", "res"): [16, 16, 16]},
            concat_positions=True,
            nheads=4,
            layers=1,
            anglesdecoder_hidden=[16, 12, 8],
            dropout=0.0,
            residual=False,
        )
        kwargs.update(extra)
        return Transformer_Geometry_Decoder(**kwargs)

    def _make_module(self, decoder, **extra) -> GeometryFocusedModule:
        kwargs = dict(
            encoder=_StubEncoder(),
            transformer_geom_decoder=decoder,
            learning_rate=1e-4,
            weight_decay=0.0,
            lr_scheduler_name="none",
            lr_scheduler_interval="epoch",
            lr_scheduler_frequency=1,
            lr_scheduler_monitor="train/loss_epoch",
            lr_warmup_epochs=0,
            lr_min=1e-6,
            lr_step_size=10,
            lr_gamma=0.1,
            max_epochs=1,
            clip_grad_norm=1.0,
            cache_flush_interval=0,
            gc_collect_interval=0,
            use_cuda_ipc_collect=False,
            use_uncertainty_weighting=False,
            use_se3=False,
            use_frame_fape_loss=False,
            use_quat_geodesic_loss=True,
            use_decoder_angle_loss=False,
            use_coarse_ca_loss=False,
            use_coarse_backbone_loss=False,
        )
        kwargs.update(extra)
        return GeometryFocusedModule(**kwargs)

    def test_aa_head_is_flag_gated_and_chain_local(self):
        plain = self._make_decoder()
        self.assertNotIn("aa_cnn", plain.head)
        self.assertIsNone(plain(self._make_data())["aa"])

        model = self._make_decoder(output_aa=True)
        self.assertIn("aa_cnn", model.head)
        self.assertIn("aa_prenorm", model.head)
        out = model(self._make_data())
        self.assertEqual(tuple(out["aa"].shape), (8, 20))
        self.assertTrue(torch.isfinite(out["aa"]).all())

        # Conv1d must not leak across chain boundaries.
        batched = self._make_data(n_res=9, batch=torch.tensor([0, 0, 0, 0, 0, 1, 1, 1, 1]))
        out_b = model(batched)
        z = out_b["z"]
        per_chain = torch.cat(
            [model.aa_logits_from_z(z[:5]), model.aa_logits_from_z(z[5:])], dim=0
        )
        self.assertTrue(torch.allclose(out_b["aa"], per_chain, atol=1e-5))

    def test_aa_loss_flag_gating(self):
        torch.manual_seed(0)
        data = self._make_data()
        decoder = self._make_decoder(output_aa=True)

        module_off = self._make_module(decoder)
        _, raw_off, _, _, _ = module_off._compute_total_loss(data.clone())
        self.assertNotIn("aa", raw_off)

        module_on = self._make_module(decoder, use_aa_loss=True)
        total, raw_on, _, _, _ = module_on._compute_total_loss(data.clone())
        self.assertIn("aa", raw_on)
        self.assertTrue(torch.isfinite(raw_on["aa"]))
        total.backward()
        grad = decoder.head["aa_cnn"][0].weight.grad
        self.assertIsNotNone(grad)
        self.assertGreater(float(grad.abs().sum()), 0.0)

    def test_aa_loss_uses_se3_identity_conditioning_key(self):
        # The head emits 'aa', the key _get_aa_identity_ids consumes for the
        # SE3 AA-identity conditioning path.
        logits = torch.randn(8, 20)
        ids = GeometryFocusedModule._get_aa_identity_ids({"aa": logits})
        self.assertEqual(tuple(ids.shape), (8,))
        self.assertEqual(ids.dtype, torch.long)
        self.assertTrue(torch.equal(ids, logits.argmax(dim=-1)))

    def test_aa_loss_error_paths(self):
        torch.manual_seed(0)
        data = self._make_data()
        decoder = self._make_decoder(output_aa=True)

        data_no_aa = data.clone()
        del data_no_aa["AA"]
        module = self._make_module(decoder, use_aa_loss=True)
        with self.assertRaises(RuntimeError):
            module._compute_total_loss(data_no_aa.clone())

        plain = self._make_decoder()
        module = self._make_module(plain, use_aa_loss=True)
        with self.assertRaises(RuntimeError):
            module._compute_total_loss(data.clone())

        module = self._make_module(decoder, use_aa_loss=True, aa_num_classes=25)
        with self.assertRaises(RuntimeError):
            module._compute_total_loss(data.clone())


if __name__ == "__main__":
    unittest.main()
