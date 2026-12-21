"""
PM6 and g-xTB bases: node and edge features rotate correctly. The matrices in test/data were computed with
MOPAC 23.2.6 (PM6) and the g-xTB build of xtb 6.7.1 for the graph-loader test molecule as a cation, and a
rotated copy.
"""
from test_input_norm import check_equivariance  # first: it imports tblite before torch (libgomp)

from pathlib import Path

import numpy as np
import pytest
import torch
from torch_geometric.data import Data

from orblearn.modules.graph_loader import OrbitalGraphBuilder

torch.set_default_dtype(torch.float64)
DATA = Path(__file__).parent / "data"


def build(builder, data, tag, matrices):
    mats = torch.tensor(np.stack([data[f"{tag}/{m}"] for m in matrices]))
    coeffs = data[f"{tag}/coeff"] if builder.per_atom else None
    nodes, edge_index, blocks = builder(torch.tensor(data["z"]), mats, coeffs=coeffs)
    return Data(node_orb=nodes, edge_index=edge_index, edge_orb=blocks)


@pytest.mark.parametrize("basis, path", [("pm6", "pm6_rotated.npz"), ("gxtb", "gxtb_rotated.npz")])
def test_basis_is_equivariant(basis, path):
    data = np.load(DATA / path)
    builder = OrbitalGraphBuilder(basis=basis)
    matrices = ["F", "P", "S", "H"]
    original = build(builder, data, "orig", matrices)
    rotated = build(builder, data, "rot", matrices)
    assert torch.equal(original.edge_index, rotated.edge_index)
    check_equivariance(original, rotated, torch.tensor(data["R"]), len(matrices))


def test_gxtb_requires_coefficients():
    data = np.load(DATA / "gxtb_rotated.npz")
    mats = torch.tensor(data["orig/S"])[None]
    with pytest.raises(ValueError):
        OrbitalGraphBuilder(basis="gxtb")(torch.tensor(data["z"]), mats)
    with pytest.raises(ValueError):
        OrbitalGraphBuilder(basis="pm6")(torch.tensor(data["z"]), mats, coeffs=data["orig/coeff"])
