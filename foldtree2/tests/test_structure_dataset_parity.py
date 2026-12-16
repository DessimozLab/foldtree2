"""mk2 StructureDataset must return hetero graphs identical to the legacy reader.

The readers are generic h5 -> HeteroData assemblers, so a synthetic h5 fixture
exercises the full contract (node stores, edge stores, identifier, string and
integer indexing) without needing the multi-GB production dataset.

Real-data byte-equality (all 15 node types, all 10 edge types, x/edge_index/
edge_attr tensors) was additionally verified ad hoc on ft2_train_half.h5 on
2026-12-16, prior to the fork-safety port below.
"""

import h5py
import numpy as np
import torch

from foldtree2.src.graphs.pdbgraph import StructureDataset as LegacyStructureDataset
from foldtree2.src.graphs.pdbgraphmk2 import StructureDataset as Mk2StructureDataset


def _build_synth_h5(path):
    with h5py.File(str(path), 'w') as f:
        for acc, n_res in (('AAA001', 4), ('BBB002', 3)):
            g = f.create_group('structs/' + acc)
            node = g.create_group('node')
            for ntype, dim in (('res', 6), ('AA', 2), ('godnode', 3)):
                seed = sum(ord(c) for c in ntype) + dim
                rows = 1 if ntype == 'godnode' else n_res
                rng = np.random.default_rng(seed)
                node.create_group(ntype).create_dataset(
                    'x', data=rng.random((rows, dim)).astype(np.float32))
            edge = g.create_group('edge')
            eg = edge.create_group('res_backbone_res')
            eg.create_dataset('edge_index', data=np.array([[0, 1, 2], [1, 2, 3]], dtype=np.int64))
            eg.create_dataset('edge_attr',
                              data=np.random.default_rng(11).random((3, 2)).astype(np.float32))
            eg2 = edge.create_group('res_contactPoints_res')
            eg2.create_dataset('edge_index', data=np.array([[0, 2], [2, 0]], dtype=np.int64))
            eg2.create_dataset('edge_attr', data=np.array([[1.0], [0.5]], dtype=np.float32))


def test_mk2_and_legacy_readers_agree(tmp_path):
    h5path = tmp_path / 'synth.h5'
    _build_synth_h5(h5path)
    legacy = LegacyStructureDataset(str(h5path))
    mk2 = Mk2StructureDataset(str(h5path))
    assert len(legacy) == len(mk2) == 2
    for i in (0, 1):
        l, m = legacy[i], mk2[i]
        assert sorted(map(str, l.node_types)) == sorted(map(str, m.node_types))
        assert sorted(map(str, l.edge_types)) == sorted(map(str, m.edge_types))
        assert l.identifier == m.identifier
        for nt in l.node_types:
            assert torch.equal(l[nt].x, m[nt].x)
        for et in l.edge_types:
            assert torch.equal(l[et].edge_index, m[et].edge_index)
            assert torch.equal(l[et].edge_attr, m[et].edge_attr)
    # string-index path agrees too
    assert torch.equal(legacy['AAA001']['res'].x, mk2['AAA001']['res'].x)


def test_mk2_reader_returns_hetero_graph(tmp_path):
    h5path = tmp_path / 'synth.h5'
    _build_synth_h5(h5path)
    ds = Mk2StructureDataset(str(h5path))
    g = ds[0]
    assert 'res' in g.node_types and 'AA' in g.node_types
    assert ('res', 'backbone', 'res') in g.edge_types
    assert g['res'].x.shape[0] > 0
    assert g[('res', 'backbone', 'res')].edge_index.shape[0] == 2


def test_mk2_reader_is_fork_safe(tmp_path):
    h5path = tmp_path / 'synth.h5'
    _build_synth_h5(h5path)
    ds = Mk2StructureDataset(str(h5path))
    before = ds[0]['res'].x.clone()
    # simulate a forked DataLoader worker: recorded pid no longer matches,
    # so the handle must be reopened transparently on the next read.
    ds._handle_pid = -1
    old_handle = ds.h5dataset
    after = ds[0]['res'].x
    assert ds.h5dataset is not old_handle
    assert torch.equal(before, after)