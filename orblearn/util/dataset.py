"""
QM9 with GFN1-xTB features, read lazily from one HDF5 feature file (layout in the README of
the main branch).
"""
import h5py
import numpy as np
import torch
from torch_geometric.data import Data

from ..modules.graph_loader import OrbitalGraphBuilder

BOHR_TO_ANGSTROM = 0.529177210903
# Multiply a quantity in atomic units (hartree, e*bohr) to express it in these units (CODATA 2018).
UNITS = {
    "hartree": 1.0,
    "mhartree": 1e3,
    "ev": 27.211386245988,
    "mev": 27211.386245988,
    "debye": 2.541746473,
    "mdebye": 2541.746473,
}

# target -> (QM9 label column, xTB baseline dataset, factor from file units to atomic units)
TARGETS = {
    "U0": ("U0", "xtb/energy", 1.0),
    "homo": ("homo", "xtb/homo", 1.0),
    "lumo": ("lumo", "xtb/lumo", 1.0),
    "mu": ("mu", "xtb/dipole", 1 / 2.541746473),  # QM9 mu is in Debye; converted to e*bohr like xTB
}


class QM9Orbital(torch.utils.data.Dataset):
    """
    One item per molecule: a PyG Data with z, pos (angstrom), y (label) and
    y_base (xTB baseline; a 3-vector for mu), both in `unit` (see UNITS). With orbital=True it also
    carries node_orb, edge_index and edge_orb from OrbitalGraphBuilder.
    """

    def __init__(self, h5_path, gdb_indices, target, unit="hartree", orbital=True,
                 matrices=("F", "P", "S", "H"), edge_log_cutoff=12.0, name=None):
        self.h5_path = h5_path
        self.target = target
        unit_scale = UNITS[unit]
        self.orbital = orbital
        self.matrices = list(matrices)
        self.name = name or target
        self.builder = OrbitalGraphBuilder(edge_log_cutoff) if orbital else None
        self.file = None  # opened lazily so each DataLoader worker gets its own handle

        label_col, base_key, to_au = TARGETS[target]
        with h5py.File(h5_path, "r") as f:
            all_indices = f["index"][()]
            self.rows = np.searchsorted(all_indices, gdb_indices)
            assert np.array_equal(all_indices[self.rows], gdb_indices), "molecule missing from feature file"
            col = list(f.attrs["qm9_props"]).index(label_col)
            self.labels = f["qm9_labels"][:, col][self.rows] * to_au * unit_scale
            self.baselines = f[base_key][()][self.rows] * unit_scale
            self.atom_offset = f["atom_offset"][()]
            self.mat_offset = f["mat_offset"][()]
            self.nao = f["nao"][()]
            z_all = f["z"][()]
        self.element_counts = np.stack([
            np.bincount(z_all[self.atom_offset[r]:self.atom_offset[r + 1]], minlength=10)[[1, 6, 7, 8, 9]]
            for r in self.rows
        ])

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        if self.file is None:
            self.file = h5py.File(self.h5_path, "r")
        f, row = self.file, self.rows[i]
        a0, a1 = self.atom_offset[row], self.atom_offset[row + 1]
        z = torch.from_numpy(f["z"][a0:a1])
        data = Data(
            z=z,
            pos=torch.from_numpy(f["pos_bohr"][a0:a1]).float() * BOHR_TO_ANGSTROM,
            y=torch.tensor([[self.labels[i]]], dtype=torch.float32),
            y_base=torch.tensor(np.atleast_1d(self.baselines[i])[None], dtype=torch.float32),
            idx=torch.tensor([i]),
        )
        if not self.orbital:
            return data

        m0, m1, n = self.mat_offset[row], self.mat_offset[row + 1], self.nao[row]
        mats = np.stack([f[f"matrices/{m}"][m0:m1].reshape(n, n) for m in self.matrices])
        node_orb, edge_index, edge_orb = self.builder(z, torch.from_numpy(mats))
        data.node_orb = node_orb.float()
        data.edge_index = edge_index
        data.edge_orb = edge_orb.float()
        return data


def load_split(path, part):
    return np.load(path)[part]
