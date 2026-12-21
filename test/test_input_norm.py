"""
Per-matrix input scaling and the PBE/STO-3G basis: features stay equivariant, and the fitted
statistics do what they claim on the data they were fitted on.
"""
from orblearn.features.xtb import run_gfn1  # import before torch: torch's bundled libgomp is too old for tblite

from pathlib import Path

import numpy as np
import pytest
import torch
from e3nn import o3
from torch_geometric.data import Data

from orblearn.modules.graph_loader import EDGE_SLOT_IRREPS, OrbitalGraphBuilder, node_irreps
from orblearn.modules.input_norm import InputNormalizer, _layout

torch.set_default_dtype(torch.float64)

PBE_DATA = Path(__file__).parent / "data/pbe_sto3g_rotated.npz"  # PySCF PBE/STO-3G, test molecule as a cation
Z = np.array([6, 8, 6, 8, 7, 9, 1, 1, 1, 1, 1])
POS = np.array([
    [0.00, 0.00, 0.00], [2.50, 0.30, 0.10], [3.90, -1.70, 0.40], [-1.20, 2.00, -0.30],
    [-1.40, -2.30, 0.20], [5.90, -1.20, 0.90], [-0.50, -3.90, 0.60], [-3.20, -2.20, -0.40],
    [3.60, -3.50, -0.60], [-2.90, 2.10, 0.70], [0.40, 0.20, -2.00],
])
MATS = ["F", "P", "S", "H"]


def as_data(builder, mats):
    nodes, edge_index, blocks = builder(torch.tensor(Z), torch.tensor(np.stack(mats)))
    return Data(node_orb=nodes, edge_index=edge_index, edge_orb=blocks)


def gfn1_items(n_rotations=6):
    builder = OrbitalGraphBuilder()
    items = []
    for seed in range(n_rotations):
        torch.manual_seed(seed)
        out = run_gfn1(Z, POS @ o3.rand_matrix().numpy().T)
        items.append(as_data(builder, [out[m] for m in MATS]))
    return items


def check_equivariance(original, rotated, R, n_mat, rtol=1e-6, slot_irreps=EDGE_SLOT_IRREPS):
    """Errors relative to the largest feature: PBE matrices carry DFT-grid noise of ~1e-7 relative."""
    D_node = node_irreps(n_mat).D_from_matrix(R)
    node_error = (rotated.node_orb - original.node_orb @ D_node.T).abs().max()
    assert node_error <= rtol * original.node_orb.abs().max()
    D_slot = slot_irreps.D_from_matrix(R)
    edge_error = (rotated.edge_orb - D_slot @ original.edge_orb @ D_slot.T).abs().max()
    assert edge_error <= rtol * original.edge_orb.abs().max()


def test_fitted_statistics():
    items = gfn1_items()
    normalizer = InputNormalizer.fit(items, len(MATS))
    scaled = [normalizer(Data(**{k: v.clone() for k, v in d.items()})) for d in items]
    nodes = torch.cat([d.node_orb for d in scaled])
    layout = _layout(len(MATS))
    s = nodes[:, layout[0]]
    assert torch.allclose(s.mean(0), torch.zeros(s.shape[1]), atol=1e-8)
    constant = normalizer.node_scale[layout[0]] == 1  # channels that are zero in the data stay unscaled
    assert torch.allclose(s.std(0, unbiased=False)[~constant], torch.ones(int((~constant).sum())), atol=1e-6)
    for l in (1, 2):
        part = nodes[:, layout[l]].reshape(len(nodes), -1, 2 * l + 1)
        rms = part.pow(2).sum(-1).mean(0).sqrt()
        scaled_channels = normalizer.node_scale[layout[l]][:: 2 * l + 1] != 1
        assert scaled_channels.any()
        assert torch.allclose(rms[scaled_channels], torch.ones(int(scaled_channels.sum())), atol=1e-6)
    edges = torch.cat([d.edge_orb for d in scaled])
    assert torch.allclose(edges.pow(2).sum((0, 2, 3)) / len(edges), torch.ones(len(MATS)), atol=1e-6)


def test_scaled_features_are_equivariant():
    normalizer = InputNormalizer.fit(gfn1_items(3), len(MATS))
    builder = OrbitalGraphBuilder()
    torch.manual_seed(10)
    R = o3.rand_matrix()
    original = normalizer(as_data(builder, [run_gfn1(Z, POS)[m] for m in MATS]))
    rotated = normalizer(as_data(builder, [run_gfn1(Z, POS @ R.numpy().T)[m] for m in MATS]))
    check_equivariance(original, rotated, R, len(MATS))


@pytest.mark.parametrize("matrices", [["F", "P", "S", "H"], ["H", "J", "Vxc", "P", "S"]])
def test_pbe_sto3g_basis_is_equivariant(matrices):
    data = np.load(PBE_DATA)
    R = torch.tensor(data["R"])
    builder = OrbitalGraphBuilder(basis="pbe_sto-3g")
    original = as_data(builder, [data[f"orig/{m}"] for m in matrices])
    rotated = as_data(builder, [data[f"rot/{m}"] for m in matrices])
    assert torch.equal(original.edge_index, rotated.edge_index)
    check_equivariance(original, rotated, R, len(matrices))
    # Scaling must commute with rotation. Checked on exactly rotated features: the PBE inputs carry
    # DFT-grid noise, which scaling amplifies in channels with a small spread.
    normalizer = InputNormalizer.fit([original], len(matrices))
    D_node = node_irreps(len(matrices)).D_from_matrix(R)
    D_slot = EDGE_SLOT_IRREPS.D_from_matrix(R)
    exact = Data(node_orb=original.node_orb @ D_node.T, edge_orb=D_slot @ original.edge_orb @ D_slot.T)
    scaled = normalizer(Data(node_orb=original.node_orb.clone(), edge_orb=original.edge_orb.clone()))
    check_equivariance(scaled, normalizer(exact), R, len(matrices), rtol=1e-10)
