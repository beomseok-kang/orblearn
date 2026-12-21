"""
PBE/def2-SVP: edge blocks with d shells (layout 3x0e + 2x1o + 1x2e). The matrices in test/data were computed
with PySCF 2.15.1 (RKS PBE/def2-SVP) for the graph-loader test molecule as a cation, and a rotated copy.
"""
from test_input_norm import check_equivariance  # first: it imports tblite before torch (libgomp)

from pathlib import Path

import numpy as np
import pytest
import torch
from torch_geometric.data import Batch, Data

from orblearn.models.wrappers import OrbLearnModel, build_backbone
from orblearn.modules.graph_loader import OrbitalGraphBuilder, edge_shells
from orblearn.modules.input_norm import InputNormalizer

torch.set_default_dtype(torch.float64)
DATA = np.load(Path(__file__).parent / "data/pbe_def2svp_rotated.npz")
MATS = ["F", "P", "S", "H"]
# S and H are exact integrals; F and P carry the DFT grid's rotation noise (their eigenvalues differ by
# ~3e-5 between the two orientations), so exact checks use S and H only.
EXACT = ["S", "H"]
BASIS = "pbe_def2-svp"


def build(tag, matrices=MATS):
    builder = OrbitalGraphBuilder(basis=BASIS)
    mats = torch.tensor(np.stack([DATA[f"{tag}/{m}"] for m in matrices]))
    nodes, edge_index, blocks = builder(torch.tensor(DATA["z"]), mats)
    pos = torch.tensor(DATA["pos"] if tag == "orig" else DATA["pos"] @ DATA["R"].T)
    return Data(z=torch.tensor(DATA["z"]), pos=pos, node_orb=nodes, edge_index=edge_index, edge_orb=blocks)


@pytest.mark.parametrize("matrices, rtol", [(EXACT, 1e-12), (MATS, 1e-4)])
def test_features_are_equivariant(matrices, rtol):
    original, rotated = build("orig", matrices), build("rot", matrices)
    assert original.edge_orb.shape[-2:] == (14, 14)
    assert torch.equal(original.edge_index, rotated.edge_index)
    builder = OrbitalGraphBuilder(basis=BASIS)
    check_equivariance(original, rotated, torch.tensor(DATA["R"]), len(matrices), rtol=rtol,
                       slot_irreps=builder.slot_irreps)


@pytest.mark.parametrize("backbone, kwargs", [
    ("unite", dict(n_conv=2, n_decoding=1)),
    ("esen", dict(num_layers=2, sphere_channels=32, hidden_channels=32, edge_channels=32, lmax=2, mmax=2,
                  num_distance_basis=10, act_type="gate", mlp_type="spectral")),
    ("equiformer_v3", dict(num_layers=2, num_channels=32, lmax=2, mmax=2, ffn_hidden_channels=64, edge_channels=32,
                           num_radial_basis=32)),
])
def test_model_output_is_invariant(backbone, kwargs):
    original, rotated = build("orig", EXACT), build("rot", EXACT)
    normalizer = InputNormalizer.fit([original], len(EXACT))
    torch.manual_seed(0)
    model = OrbLearnModel(build_backbone(backbone, n_matrices=len(EXACT), orbital=True,
                                         edge_shells=edge_shells(BASIS), **kwargs), head="sum")
    model.eval()
    outputs = [model(Batch.from_data_list([normalizer(data)])) for data in (original, rotated)]
    assert torch.allclose(outputs[0], outputs[1], rtol=1e-5, atol=1e-8)
