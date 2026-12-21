"""
GFN1-xTB quantum chemical matrices from tblite, ported from the OrbitAll code
(examples/01_create_orbital_features/xtb.py; see NOTICE).
"""
import contextlib
import io

import numpy as np
from tblite.interface import Calculator

ANGSTROM_TO_BOHR = 1.8897259886
KELVIN_TO_HARTREE = 3.166808578545117e-6


def _atom_perm(z):
    # tblite orders p functions differently from the qcore convention used by
    # the orbital interface; these maps reorder each atom's AOs.
    if z == 1:
        return [0, 1]
    if z == 2:
        return [0]
    if 3 <= z <= 9 or z in (11, 19, 37, 55, 12, 30, 48) or 80 <= z <= 83:
        return [0, 3, 2, 1]
    if 21 <= z <= 29 or 39 <= z <= 47 or 57 <= z <= 79:
        return [5, 8, 7, 6, 4, 3, 2, 1, 0]
    return [0, 3, 2, 1, 8, 7, 6, 5, 4]


def ao_permutation(atomic_numbers):
    perm = []
    head = 0
    for z in atomic_numbers:
        atom_perm = _atom_perm(int(z))
        perm += [head + i for i in atom_perm]
        head += len(atom_perm)
    return np.array(perm)


def run_gfn1(atomic_numbers, coords_bohr, charge=0, uhf=0, electronic_temperature=None, cutoff=1e-12):
    """
    Restricted GFN1-xTB single point. Returns the matrices F, P, S, H and the MO
    coefficients C (AO rows reordered to the qcore convention), MO energies and
    occupations, and the xTB energy, dipole, HOMO and LUMO (atomic units).
    """
    calc = Calculator(
        method="GFN1-xTB",
        numbers=np.asarray(atomic_numbers),
        positions=np.asarray(coords_bohr),
        charge=charge,
        uhf=uhf,
    )
    calc.set("verbosity", 0)
    calc.set("save-integrals", 1)
    if electronic_temperature is not None:
        calc.set("temperature", electronic_temperature * KELVIN_TO_HARTREE)
    res = calc.singlepoint()

    S = res.get("overlap-matrix")
    C = res.get("orbital-coefficients")
    mo_energy = res.get("orbital-energies")
    mo_occ = res.get("orbital-occupations")
    out = {
        "F": S @ C @ np.diag(mo_energy) @ np.linalg.inv(C),
        "P": res.get("density-matrix"),
        "S": S,
        "H": res.get("hamiltonian-matrix"),
    }

    perm = ao_permutation(atomic_numbers)
    for key in out:
        mat = np.where(np.abs(out[key]) <= cutoff, 0.0, out[key])
        out[key] = mat[perm][:, perm]
    out["C"] = C[perm]
    out["mo_energy"] = mo_energy
    out["mo_occ"] = mo_occ

    n_occ = int(round(mo_occ.sum() / 2))
    out["homo"] = mo_energy[n_occ - 1]
    out["lumo"] = mo_energy[n_occ]
    out["energy"] = res.get("energy")
    # tblite 0.4.0 prints the whole post-processing dict when the dipole is read
    with contextlib.redirect_stdout(io.StringIO()):
        out["dipole"] = res.get("dipole")
    return out
