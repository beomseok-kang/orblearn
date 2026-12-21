"""
Equivariance of the orbital graph inputs: features of a rotated (or inverted)
molecule must equal e3nn's Wigner D applied to the original features.
"""
from orblearn.features.xtb import run_gfn1  # import before torch: torch's bundled libgomp is too old for tblite

import numpy as np
import pytest
import torch
from e3nn import o3

from orblearn.modules.graph_loader import (
    EDGE_SLOT_IRREPS,
    EdgeBlockToIrreps,
    OrbitalGraphBuilder,
    edge_irreps_1d,
    node_irreps,
)

torch.set_default_dtype(torch.float64)

# Methyl formate-like CHONF test molecule (bohr); geometry need not be optimised.
Z = np.array([6, 8, 6, 8, 7, 9, 1, 1, 1, 1, 1])
POS = np.array([
    [0.00, 0.00, 0.00], [2.50, 0.30, 0.10], [3.90, -1.70, 0.40], [-1.20, 2.00, -0.30],
    [-1.40, -2.30, 0.20], [5.90, -1.20, 0.90], [-0.50, -3.90, 0.60], [-3.20, -2.20, -0.40],
    [3.60, -3.50, -0.60], [-2.90, 2.10, 0.70], [0.40, 0.20, -2.00],
])
MATS = ["F", "P", "S", "H"]


def graph(pos):
    out = run_gfn1(Z, pos)
    mats = torch.tensor(np.stack([out[m] for m in MATS]))
    return OrbitalGraphBuilder()(torch.tensor(Z), mats)


@pytest.mark.parametrize("improper", [False, True])
def test_equivariance(improper):
    torch.manual_seed(0)
    R = o3.rand_matrix()
    if improper:
        R = -R
    nodes, edge_index, blocks = graph(POS)
    nodes_r, edge_index_r, blocks_r = graph(POS @ R.numpy().T)
    assert torch.equal(edge_index, edge_index_r)

    D_node = node_irreps(len(MATS)).D_from_matrix(R)
    assert torch.allclose(nodes_r, nodes @ D_node.T, atol=1e-6)

    D_slot = EDGE_SLOT_IRREPS.D_from_matrix(R)
    assert torch.allclose(blocks_r, D_slot @ blocks @ D_slot.T, atol=1e-6)

    to_irreps = EdgeBlockToIrreps(len(MATS))
    D_edge = edge_irreps_1d(len(MATS)).D_from_matrix(R)
    assert torch.allclose(to_irreps(blocks_r), to_irreps(blocks) @ D_edge.T, atol=1e-6)


def test_edge_reduction_is_orthogonal():
    basis = EdgeBlockToIrreps(1).basis
    assert torch.allclose(basis @ basis.T, torch.eye(25), atol=1e-6)
