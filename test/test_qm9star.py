"""
QM9star additions: the loader against the raw HDF5, the joint element + charge shift fit,
and the UMA-style charge/spin embedding (changes AML outputs, keeps them invariant).
The loader tests need the QM9star HDF5 file (path in QM9STAR_H5) and are skipped otherwise.
"""
from orblearn.features.xtb import run_gfn1  # import before torch: torch's bundled libgomp is too old for tblite

import os

import h5py
import numpy as np
import pytest
import torch
from e3nn import o3
from torch_geometric.data import Batch, Data

from orblearn.models.wrappers import OrbLearnModel, build_backbone
from orblearn.modules.graph_loader import OrbitalGraphBuilder
from orblearn.util.dataset import BOHR_TO_ANGSTROM
from orblearn.util.qm9star import QM9StarOrbital
from orblearn.util.trainer import fit_element_and_charge_shifts
from test_graph_loader import POS, Z
from test_heads import BACKBONE_SMALL

H5 = os.environ.get("QM9STAR_H5", "")


@pytest.mark.skipif(not os.path.exists(H5), reason="QM9star HDF5 not available")
def test_loader_round_trip():
    dataset = QM9StarOrbital(H5, "val", unit="hartree", size=8, subset_seed=0, repeat=2)
    assert len(dataset) == 16 and dataset.keys[:8] == dataset.keys[8:]
    for i in range(8):
        item = dataset[i]
        with h5py.File(H5, "r") as f:
            entry = f[dataset.keys[i]]
            z = entry["atomic_numbers"][()]
            assert np.isclose(item.y.item(), entry["B3LYP_Etot_Ha"][()], rtol=1e-7)
            assert np.isclose(item.y_base.item(), entry["XTB1_energy_Ha"][()], rtol=1e-7)
            assert item.charge.item() == entry["charge"][()]
            assert item.spin.item() == entry["net_spin"][()] + 1
            mats = np.stack([entry[f"2body/{m}"][()] for m in ("F_a", "F_b", "P_a", "P_b", "S", "H")])
        np.testing.assert_array_equal(item.z.numpy(), z)
        nodes, edge_index, blocks = OrbitalGraphBuilder()(torch.tensor(z), torch.from_numpy(mats))
        assert torch.equal(item.edge_index, edge_index)
        assert torch.allclose(item.node_orb, nodes.float()) and torch.allclose(item.edge_orb, blocks.float())


def test_charge_shift_fit():
    class Fake:
        pass
    rng = np.random.default_rng(0)
    data = Fake()
    data.element_counts = rng.integers(0, 10, size=(200, 5))
    data.charges = rng.integers(-1, 2, size=200)
    element_shift = np.array([-500.0, -38000.0, -54000.0, -75000.0, -99000.0])
    charge_shift = {-1: 3.0, 0: 0.0, 1: -250.0}
    targets = data.element_counts @ element_shift + np.array([charge_shift[c] for c in data.charges])

    model = OrbLearnModel(build_backbone("unite", 6, True, n_conv=1, n_decoding=1), charge_offset=True)
    residual = fit_element_and_charge_shifts(model.head, data, targets)
    assert np.abs(residual).max() < 1e-6
    predicted = model.head.shift.shift.weight[[1, 6, 7, 8, 9], 0].double() @ torch.as_tensor(data.element_counts.T, dtype=torch.float64) \
        + model.head.charge_shift(torch.as_tensor(data.charges)).double()
    assert np.allclose(predicted.detach().numpy(), targets, atol=1e-2)


def molecule(pos_bohr, charge, spin):
    out = run_gfn1(Z, pos_bohr)
    # closed-shell stand-in for the six spGFN1 matrices: alpha = beta
    mats = torch.tensor(np.stack([out["F"], out["F"], out["P"] / 2, out["P"] / 2, out["S"], out["H"]]))
    nodes, edge_index, blocks = OrbitalGraphBuilder()(torch.tensor(Z), mats)
    return Data(z=torch.tensor(Z), pos=torch.tensor(pos_bohr) * BOHR_TO_ANGSTROM, node_orb=nodes,
                edge_index=edge_index, edge_orb=blocks, charge=torch.tensor([charge]), spin=torch.tensor([spin]),
                y_base=torch.zeros(1, 1))


@pytest.mark.parametrize("name", ["unite", "equiformer_v3", "esen"])
@pytest.mark.parametrize("orbital", [False, True], ids=["aml", "oml"])
def test_six_matrix_and_charge_spin(name, orbital):
    torch.set_default_dtype(torch.float64)
    if name == "unite" and not orbital:
        pytest.skip("UNiTE is OML only")
    torch.manual_seed(0)
    R = o3.rand_matrix()
    rotated = POS @ R.numpy().T
    batch = Batch.from_data_list([molecule(POS, 0, 1), molecule(rotated, 0, 1), molecule(POS, 1, 2)])
    if name == "unite":
        backbone = build_backbone(name, 6, True, n_conv=2, n_decoding=1)
    else:
        backbone = build_backbone(name, 6, orbital, charge_spin=not orbital, **BACKBONE_SMALL[name])
    model = OrbLearnModel(backbone, head="sum", charge_offset=True).eval()
    with torch.no_grad():
        model.head.charge_shift.shift.weight.normal_()
    with torch.no_grad():
        out = model(batch).squeeze(-1)
    assert torch.allclose(out[0], out[1], atol=1e-5)
    assert not torch.allclose(out[0], out[2], atol=1e-5)  # charge shift (and embedding for AML) see the charge
    if not orbital:
        model.head.charge_shift = None
        with torch.no_grad():
            out = model(batch).squeeze(-1)
        assert not torch.allclose(out[0], out[2], atol=1e-5)  # the embedding alone changes the output
