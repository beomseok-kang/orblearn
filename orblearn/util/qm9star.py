"""
QM9star and the polypeptide extrapolation set, read lazily from the HDF5 files provided
with OrbitAll: <split>/<molecule>/<conformer>/ holding atomic_numbers, geometry_bohr,
charge, net_spin, the total energy (B3LYP-D3(BJ)/6-311+G(d,p)), XTB1_energy_Ha and the
spGFN1-xTB matrices in 2body/ (F_a, F_b, P_a, P_b, S, H), already in the qcore AO order
that OrbitalGraphBuilder expects.
"""
import h5py
import numpy as np
import torch
from torch_geometric.data import Data

from ..modules.graph_loader import OrbitalGraphBuilder
from .dataset import BOHR_TO_ANGSTROM, UNITS

ENERGY_KEYS = ("B3LYP_Etot_Ha", "E_b3lyp-d3bj2b_6-311+G(d,p)_Ha", "wB97X_Etot_Ha")  # QM9star, polypeptides, Hessian QM9
BASELINE_KEY = "XTB1_energy_Ha"


class QM9StarOrbital(torch.utils.data.Dataset):
    """
    One item per conformer of `split`: a PyG Data with z, pos (angstrom), charge, spin
    (multiplicity 2S+1, as UMA uses), y (total energy) and y_base (xTB energy) in `unit`.
    `conformers` keeps only those conformer keys (in Hessian QM9 the conformer key is the environment).
    With orbital=True it also carries node_orb, edge_index and edge_orb.
    """

    def __init__(self, h5_path, split, unit="mhartree", orbital=True,
                 matrices=("F_a", "F_b", "P_a", "P_b", "S", "H"), edge_log_cutoff=12.0, size=None,
                 subset_seed=None, repeat=1, name=None, conformers=None):
        self.h5_path = h5_path
        self.orbital = orbital
        self.matrices = list(matrices)
        self.name = name or split
        self.builder = OrbitalGraphBuilder(edge_log_cutoff) if orbital else None
        self.file = None  # opened lazily so each DataLoader worker gets its own handle

        keys, labels, baselines, charges, spins, counts = [], [], [], [], [], []
        with h5py.File(h5_path, "r") as f:
            group = f[split]
            for molecule in sorted(group):
                for conformer in sorted(group[molecule]):
                    if conformers is not None and conformer not in conformers:
                        continue
                    entry = group[molecule][conformer]
                    energy_key = next(k for k in ENERGY_KEYS if k in entry)
                    z = entry["atomic_numbers"][()]
                    keys.append(f"{split}/{molecule}/{conformer}")
                    labels.append(entry[energy_key][()])
                    baselines.append(entry[BASELINE_KEY][()])
                    charges.append(int(entry["charge"][()]))
                    spins.append(int(entry["net_spin"][()]) + 1)
                    counts.append(np.bincount(z, minlength=10)[[1, 6, 7, 8, 9]])
        order = np.arange(len(keys))
        if subset_seed is not None:
            order = np.random.default_rng(subset_seed).permutation(order)
        if size is not None:
            order = order[:size]
        order = np.tile(order, repeat)
        self.keys = [keys[i] for i in order]
        self.labels = np.array(labels)[order] * UNITS[unit]
        self.baselines = np.array(baselines)[order] * UNITS[unit]
        self.charges = np.array(charges)[order]
        self.spins = np.array(spins)[order]
        self.element_counts = np.stack(counts)[order]

    def __len__(self):
        return len(self.keys)

    def __getitem__(self, i):
        if self.file is None:
            self.file = h5py.File(self.h5_path, "r")
        entry = self.file[self.keys[i]]
        z = torch.from_numpy(entry["atomic_numbers"][()])
        data = Data(
            z=z,
            pos=torch.from_numpy(entry["geometry_bohr"][()]).float() * BOHR_TO_ANGSTROM,
            charge=torch.tensor([self.charges[i]]),
            spin=torch.tensor([self.spins[i]]),
            y=torch.tensor([[self.labels[i]]], dtype=torch.float32),
            y_base=torch.tensor([[self.baselines[i]]], dtype=torch.float32),
            idx=torch.tensor([i]),
        )
        if not self.orbital:
            return data
        mats = np.stack([entry[f"2body/{m}"][()] for m in self.matrices])
        node_orb, edge_index, edge_orb = self.builder(z, torch.from_numpy(mats))
        data.node_orb = node_orb.float()
        data.edge_index = edge_index
        data.edge_orb = edge_orb.float()
        return data
