"""Schema embedding: mk2 builds declare their data schema in the h5 root attrs;
StructureDataset.schema returns it (declared) or infers structure for legacy
files. Data schema only — node/edge types, feature dims, converter identity,
AA column order. No network-architecture information."""

import json

import h5py
import numpy as np
import torch
from torch_geometric.data import HeteroData

from foldtree2.src.graphs.pdbgraphmk2 import (
    PDB2PyG,
    StructureDataset,
    _accumulate_schema,
    _seed_schema_union,
)


def _fake_graph(identifier, n_res=4, with_hbond=True):
    g = HeteroData()
    g.identifier = identifier
    g['res'].x = torch.arange(n_res * 6, dtype=torch.float32).reshape(n_res, 6)
    g['AA'].x = torch.zeros(n_res, 2)
    g[('res', 'backbone', 'res')].edge_index = torch.tensor([[0, 1], [1, 2]])
    g[('res', 'backbone', 'res')].edge_attr = torch.ones(2, 1)
    if with_hbond:
        g[('res', 'hbond', 'res')].edge_index = torch.tensor([[0], [2]])
        g[('res', 'hbond', 'res')].edge_attr = torch.zeros(1, 3)
    return g


def _node_only_graph(identifier):
    g = HeteroData()
    g.identifier = identifier
    g['res'].x = torch.zeros(2, 6)
    g['AA'].x = torch.zeros(2, 2)
    return g


def _build_file_with_schema(path):
    conv = PDB2PyG()
    graphs = {'a.pdb': _fake_graph('AAA001'), 'b.pdb': _fake_graph('BBB002', with_hbond=False)}
    # 'a' contributes hbond, 'b' does not: the union must still declare it.
    conv.struct2pyg = lambda pdb_file, **kw: graphs[pdb_file]
    failed = conv.store_pyg(['a.pdb', 'b.pdb'], str(path), verbose=False)
    assert failed == []
    return conv


def test_store_pyg_embeds_union_schema(tmp_path):
    out = tmp_path / 'graphs.h5'
    conv = _build_file_with_schema(out)
    with h5py.File(str(out), 'r') as f:
        schema = json.loads(f.attrs['schema'])
    assert schema['schema_version'] == 1
    assert schema['converter'] == 'pdbgraphmk2'
    assert schema['pe_base'] == 10.0
    assert schema['node_types']['res']['dim'] == 6
    assert schema['node_types']['AA']['dim'] == 2
    assert schema['edge_types']['res_backbone_res'] == {'edge_index_rank': 2, 'edge_attr_dim': 1}
    assert 'res_hbond_res' in schema['edge_types']  # union across structs
    assert schema['edge_types']['res_hbond_res']['edge_attr_dim'] == 3
    assert schema['aaindex']['A'] == conv.aaindex['A']


def test_resume_append_preserves_declared_schema(tmp_path):
    out = tmp_path / 'graphs.h5'
    conv = PDB2PyG()
    conv.struct2pyg = lambda pdb_file, **kw: _fake_graph('AAA001')
    assert conv.store_pyg(['a.pdb'], str(out), verbose=False) == []
    # Append a struct contributing NO edge types: the declared schema must
    # survive the append via seeding from existing attrs.
    conv.struct2pyg = lambda pdb_file, **kw: _node_only_graph('CCC003')
    assert conv.store_pyg(['c.pdb'], str(out), verbose=False, output_mode='a') == []
    with h5py.File(str(out), 'r') as f:
        schema = json.loads(f.attrs['schema'])
        assert len(f['structs']) == 2
    assert 'res_hbond_res' in schema['edge_types']
    assert 'res_backbone_res' in schema['edge_types']
    assert schema['node_types']['res']['dim'] == 6


def test_reader_returns_declared_schema(tmp_path):
    out = tmp_path / 'graphs.h5'
    _build_file_with_schema(out)
    ds = StructureDataset(str(out))
    schema = ds.schema
    assert schema['converter'] == 'pdbgraphmk2'
    assert schema['node_types']['AA']['dim'] == 2
    assert ds.schema is schema  # cached


def test_reader_infers_schema_for_legacy_files(tmp_path):
    h5path = tmp_path / 'legacy_synth.h5'
    with h5py.File(str(h5path), 'w') as f:
        g = f.create_group('structs/ZZZ999')
        node = g.create_group('node')
        node.create_group('res').create_dataset('x', data=np.zeros((3, 5), dtype=np.float32))
        edge = g.create_group('edge')
        eg = edge.create_group('res_contactPoints_res')
        eg.create_dataset('edge_index', data=np.array([[0, 1], [1, 2]]))
        eg.create_dataset('edge_attr', data=np.ones((2, 1), dtype=np.float32))
    ds = StructureDataset(str(h5path))
    schema = ds.schema
    assert schema['schema_version'] == 0
    assert 'inferred' in schema['converter']
    assert schema['node_types']['res']['dim'] == 5
    assert schema['edge_types']['res_contactPoints_res'] == {'edge_index_rank': 2, 'edge_attr_dim': 1}
    assert 'aaindex' not in schema


def test_static_schema_and_accumulate_helpers():
    conv = PDB2PyG()
    static = conv.static_schema()
    assert static['converter'] == 'pdbgraphmk2'
    assert static['pe_base'] == 10.0
    assert len(static['aaindex']) == len(conv.aaindex)
    union = _accumulate_schema({}, _fake_graph('X'))
    assert union['node_types']['res'] == 6
    assert union['edge_types']['res_hbond_res']['edge_attr_dim'] == 3
    # seeding an empty-file handle yields an empty union
    import tempfile, os
    with tempfile.TemporaryDirectory() as td:
        p = os.path.join(td, 'empty.h5')
        with h5py.File(p, 'w'):
            pass
        with h5py.File(p, 'r') as f:
            assert _seed_schema_union(f) == {}