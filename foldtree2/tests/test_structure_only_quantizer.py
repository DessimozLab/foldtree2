"""P2-4: structure-only quantizer flag tests.

The encoder concatenates AA identity before the VQ quantizer
(encoder.py head['out_dense'] call). ``structure_only_quantizer=True`` zeros
those channels so the quantizer sees only structure-derived features. These
tests verify:

1. forward shapes/outputs are unchanged by the flag (checkpoint compatibility),
2. with the flag OFF, AA features reach the quantizer (AA-consumed),
3. with the flag ON, the quantizer input is invariant to AA changes,
4. no parameters are added/removed by the flag,
5. the default (no kwarg) is flag OFF (backward compatible).

Quantizer-input capture uses a forward-pre hook on ``vector_quantizer`` so the
AA-consumption assertions are exact (no dependence on codebook argmin flips).
"""

import os
import shutil
import tempfile
import unittest
from copy import deepcopy

import torch

from foldtree2.src.models.encoder import mk1_Encoder

try:
    from foldtree2.src.pdbgraphmkII import PDB2PyG
except ModuleNotFoundError:
    from foldtree2.src.graphs.pdbgraphmk2 import PDB2PyG

PDB_A = """ATOM      1  N   ALA A   1       0.000   0.000   0.000  1.00  0.00           N
ATOM      2  CA  ALA A   1       1.458   0.000   0.000  1.00  0.00           C
ATOM      3  C   ALA A   1       2.009   1.420   0.000  1.00  0.00           C
ATOM      4  O   ALA A   1       1.246   2.390   0.000  1.00  0.00           O
ATOM      5  CB  ALA A   1       1.986  -0.761  -1.217  1.00  0.00           C
ATOM      6  N   GLY A   2       3.315   1.563   0.745  1.00  0.00           N
ATOM      7  CA  GLY A   2       3.911   2.887   0.760  1.00  0.00           C
ATOM      8  C   GLY A   2       5.371   2.820   0.330  1.00  0.00           C
ATOM      9  O   GLY A   2       6.106   3.768   0.476  1.00  0.00           O
TER
END
"""

PDB_B = """ATOM      1  N   SER A   1       0.000   0.000   0.000  1.00  0.00           N
ATOM      2  CA  SER A   1       1.450   0.000   0.000  1.00  0.00           C
ATOM      3  C   SER A   1       2.000   1.420   0.000  1.00  0.00           C
ATOM      4  O   SER A   1       1.230   2.390   0.000  1.00  0.00           O
ATOM      5  CB  SER A   1       1.980  -2.030  -1.210  1.00  0.00           C
ATOM      6  OG  SER A   1       1.400  -2.030  -1.280  1.00  0.00           O
ATOM      7  N   GLY A   2       3.300   1.560   0.740  1.00  0.00           N
ATOM      8  CA  GLY A   2       3.900   2.880   0.760  1.00  0.00           C
ATOM      9  C   GLY A   2       5.360   2.820   0.330  1.00  0.00           C
ATOM     10  O   GLY A   2       6.100   3.760   0.470  1.00  0.00           O
TER
END
"""


def _encoder_kwargs(in_channels):
    return dict(
        in_channels=in_channels,
        hidden_channels=[32, 32],
        out_channels=16,
        num_embeddings=32,
        commitment_cost=0.25,
        metadata={
            "edge_types": [
                ("res", "backbone", "res"),
                ("res", "backbonerev", "res"),
                ("res", "contactPoints", "res"),
                ("res", "window", "res"),
                ("res", "windowrev", "res"),
            ]
        },
        flavor="transformer",
        edge_dim=12,
        EMA=True,
        concat_positions=False,
        learn_positions=False,
    )


def _build_encoder(in_channels, **extra):
    kwargs = _encoder_kwargs(in_channels)
    kwargs.update(extra)
    torch.manual_seed(0)
    model = mk1_Encoder(**kwargs)
    model.device = torch.device("cpu")
    model.to(model.device)
    model.eval()
    return model


class TestStructureOnlyQuantizer(unittest.TestCase):
    def setUp(self):
        self.test_dir = tempfile.mkdtemp()
        self.converter = PDB2PyG()
        for name, content in (("prot_a.pdb", PDB_A), ("prot_b.pdb", PDB_B)):
            with open(os.path.join(self.test_dir, name), "w") as fh:
                fh.write(content)
        self.graph = self.converter.struct2pyg(os.path.join(self.test_dir, "prot_a.pdb"))
        self.assertIsNotNone(self.graph)
        self.in_channels = self.graph["res"].x.shape[1]

    def tearDown(self):
        shutil.rmtree(self.test_dir)

    def _capture_quantizer_input(self, model, graph):
        """Run a forward pass and return the tensor fed into the quantizer."""
        captured = {}

        def hook(_module, inputs):
            captured["x"] = inputs[0].detach().clone()

        handle = model.vector_quantizer.register_forward_pre_hook(hook)
        try:
            with torch.no_grad():
                z, vq_loss = model(graph)
        finally:
            handle.remove()
        return z, vq_loss, captured["x"]

    def _alt_aa_graph(self):
        """Deep copy of the graph with AA one-hot columns rolled (different identity)."""
        g2 = deepcopy(self.graph)
        g2["AA"].x = torch.roll(g2["AA"].x, 1, dims=1).contiguous()
        return g2

    def test_forward_shapes_unchanged_by_flag(self):
        model = _build_encoder(self.in_channels, structure_only_quantizer=False)
        z_off, vq_off, _ = self._capture_quantizer_input(model, self.graph)
        model.structure_only_quantizer = True
        z_on, vq_on, _ = self._capture_quantizer_input(model, self.graph)
        n_res = self.graph["res"].x.shape[0]
        self.assertEqual(z_off.shape, z_on.shape)
        self.assertEqual(z_off.shape[0], n_res)
        self.assertEqual(z_off.shape[1], 16)
        self.assertIsNotNone(vq_off)
        self.assertIsNotNone(vq_on)

    def test_aa_reaches_quantizer_when_flag_off(self):
        model = _build_encoder(self.in_channels, structure_only_quantizer=False)
        _, _, x_base = self._capture_quantizer_input(model, self.graph)
        _, _, x_alt = self._capture_quantizer_input(model, self._alt_aa_graph())
        self.assertFalse(torch.equal(x_base, x_alt),
                         "flag OFF: AA identity must reach the quantizer input")

    def test_quantizer_ignores_aa_when_flag_on(self):
        model = _build_encoder(self.in_channels, structure_only_quantizer=True)
        _, _, x_base = self._capture_quantizer_input(model, self.graph)
        _, _, x_alt = self._capture_quantizer_input(model, self._alt_aa_graph())
        self.assertTrue(torch.equal(x_base, x_alt),
                        "flag ON: quantizer input must be invariant to AA changes")

    def test_no_parameter_change(self):
        torch.manual_seed(0)
        m_off = _build_encoder(self.in_channels, structure_only_quantizer=False)
        torch.manual_seed(0)
        m_on = _build_encoder(self.in_channels, structure_only_quantizer=True)
        keys_off = {k: tuple(v.shape) for k, v in m_off.state_dict().items()}
        keys_on = {k: tuple(v.shape) for k, v in m_on.state_dict().items()}
        self.assertEqual(keys_off, keys_on,
                         "flag must not add/remove/reshape parameters (checkpoint compatible)")

    def test_default_is_flag_off(self):
        # Identical construction kwargs as _build_encoder, minus the flag.
        torch.manual_seed(0)
        m_default = mk1_Encoder(**_encoder_kwargs(self.in_channels))
        self.assertFalse(getattr(m_default, "structure_only_quantizer", False),
                         "default must be flag OFF (backward compatible)")
        m_default.device = torch.device("cpu")
        m_default.to(m_default.device)
        m_default.eval()
        torch.manual_seed(0)
        m_explicit = _build_encoder(self.in_channels, structure_only_quantizer=False)
        z_def, _, x_def = self._capture_quantizer_input(m_default, self.graph)
        z_exp, _, x_exp = self._capture_quantizer_input(m_explicit, self.graph)
        self.assertTrue(torch.equal(x_def, x_exp))
        self.assertTrue(torch.equal(z_def, z_exp))


if __name__ == "__main__":
    unittest.main()