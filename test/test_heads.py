"""
End-to-end symmetry of UNiTE + readout heads on a molecule and its rotated copy
(xTB recomputed): scalar heads must be invariant, the dipole vector equivariant.
"""
from orblearn.features.xtb import run_gfn1  # import before torch: torch's bundled libgomp is too old for tblite

import numpy as np
import pytest
import torch
from e3nn import o3
from torch_geometric.data import Batch, Data

from orblearn.models.unite import UNiTE
from orblearn.models.wrappers import OrbLearnModel
from orblearn.modules.graph_loader import OrbitalGraphBuilder
from orblearn.util.dataset import BOHR_TO_ANGSTROM
from test_graph_loader import MATS, POS, Z

torch.set_default_dtype(torch.float64)


def molecule(pos_bohr):
    out = run_gfn1(Z, pos_bohr)
    mats = torch.tensor(np.stack([out[m] for m in MATS]))
    nodes, edge_index, blocks = OrbitalGraphBuilder()(torch.tensor(Z), mats)
    return Data(z=torch.tensor(Z), pos=torch.tensor(pos_bohr) * BOHR_TO_ANGSTROM, node_orb=nodes,
                edge_index=edge_index, edge_orb=blocks, y_base=torch.zeros(1, 3))


@pytest.mark.parametrize("head", ["sum", "attention", "dipole"])
def test_head_symmetry(head):
    torch.manual_seed(0)
    R = o3.rand_matrix()
    batch = Batch.from_data_list([molecule(POS), molecule(POS @ R.numpy().T)])
    model = OrbLearnModel(UNiTE(n_matrices=4, n_conv=2, n_decoding=1), head=head).eval()
    with torch.no_grad():
        node = model.backbone(batch)
        out = model.head(node, batch)
    if head == "dipole":
        assert torch.allclose(out[1], R @ out[0], atol=1e-6)
    else:
        assert torch.allclose(out[0], out[1], atol=1e-6)



BACKBONE_SMALL = {
    "nequip": dict(num_layers=2, num_features=16, l_max=2),
    "equiformer_v3": dict(num_layers=2, num_channels=32, lmax=2, mmax=2, ffn_hidden_channels=64, edge_channels=32,
                          num_radial_basis=32),
    # S2-grid activations are only approximately equivariant at upstream's default grid
    # (relative dipole error ~1e-4); a finer grid makes the check exact.
    "esen": dict(sphere_channels=32, hidden_channels=32, edge_channels=32, num_distance_basis=32, num_layers=2,
                 grid_resolution=18),
}
VARIANTS = [
    dict(orbital=False),
    dict(orbital=True, placement="interleave"),
    dict(orbital=True, placement="embedding"),
    dict(orbital=True, placement="replace", envelope=True),
]


@pytest.mark.parametrize("name", list(BACKBONE_SMALL))
@pytest.mark.parametrize("variant", VARIANTS, ids=["aml", "oml-interleave", "oml-embedding", "oml-replace-env"])
def test_backbone_symmetry(name, variant):
    from orblearn.models.wrappers import build_backbone
    if name == "nequip":
        pytest.importorskip("nequip")
    torch.manual_seed(0)
    R = o3.rand_matrix()
    batch = Batch.from_data_list([molecule(POS), molecule(POS @ R.numpy().T)])
    kwargs = {k: v for k, v in variant.items() if k != "orbital"}
    backbone = build_backbone(name, 4, variant["orbital"], **kwargs, **BACKBONE_SMALL[name]).eval()
    model = OrbLearnModel(backbone, head="dipole").eval()
    with torch.no_grad():
        out = model.head(model.backbone(batch), batch)
    assert torch.allclose(out[1], R @ out[0], atol=1e-5)
