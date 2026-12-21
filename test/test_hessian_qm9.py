"""
Hessian QM9 in the QM9star layout: the environment is the conformer key.
Needs the Hessian QM9 HDF5 file in that layout (path in HESSIAN_QM9_H5); skipped otherwise.
"""
import os

import h5py
import numpy as np
import pytest

from orblearn.util.qm9star import QM9StarOrbital

H5 = os.environ.get("HESSIAN_QM9_H5", "")


@pytest.mark.skipif(not os.path.exists(H5), reason="Hessian QM9 HDF5 not available")
def test_environment_filter():
    joint = QM9StarOrbital(H5, "val", unit="hartree", orbital=False)
    water = QM9StarOrbital(H5, "val", unit="hartree", orbital=False, conformers=["water"])
    assert len(joint) == 4 * len(water) == 4000
    assert all(key.endswith("/water") for key in water.keys)
    item = water[3]
    with h5py.File(H5, "r") as f:
        entry = f[water.keys[3]]
        assert np.isclose(item.y.item(), entry["wB97X_Etot_Ha"][()], rtol=1e-7)
        assert np.isclose(item.y_base.item(), entry["XTB1_energy_Ha"][()], rtol=1e-7)
