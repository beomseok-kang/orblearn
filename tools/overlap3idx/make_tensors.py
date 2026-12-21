"""
Write the 3-index overlap files for each level of theory (elements H C N O F P S Cl).

Every file is a dict symbol -> float64 tensor (60, nao, nao) on the auxiliary set of
overlap3idx.py (the "legacy" p exponents of the existing orblearn file), AOs in
per-shell descending m. g-xTB contractions depend on the molecule, so its file holds
per-element primitive tensors and the contraction is done per atom (gxtb_contract).

Usage: python make_tensors.py OUT_DIR   (after run.sh has run MOPAC and g-xTB into outputs/)
"""
import sys
from pathlib import Path

import numpy as np
import torch
from pyscf.data.elements import ELEMENTS

import gxtb_molden
import mopac_aux
import numerical
import overlap3idx
from basis_gfn1 import load_tables, shells_and_transform

ELEMENTS_OUT = [1, 6, 7, 8, 9, 15, 16, 17]
LEGACY_P_EXPONENTS = np.array([32, 8, 4, 2, 1, 0.5, 0.125, 0.03125])
PYSCF_BASES = ["sto-3g", "def2-svp"]
RUNS = Path("outputs")


def use_legacy_aux():
    overlap3idx.AUX_EXPONENTS[1] = LEGACY_P_EXPONENTS


def gfn1(h_1s_primitives=None):
    tables = load_tables()
    if h_1s_primitives is not None:
        tables["nprim"][0, 0] = h_1s_primitives
        tables["nprim"][1, 0] = h_1s_primitives
    out = {}
    for z in ELEMENTS_OUT:
        shells, transform = shells_and_transform(z, tables)
        out[ELEMENTS[z]] = overlap3idx.three_index(shells, transform)
    return out


def gxtb_exponents():
    """Per element, list of (l, alphas) read from the g-xTB molden files of the test runs."""
    found = {}
    for path in sorted((RUNS / "gxtb_runs").glob("*/molden.input")):
        atoms, shells, _ = gxtb_molden.parse(path)
        for ia, (symbol, _, _) in enumerate(atoms):
            found.setdefault(symbol, [(l, alphas) for l, alphas, _ in shells[ia]])
    return found


def gxtb_primitive():
    out = {}
    for symbol, shells in gxtb_exponents().items():
        primitive_shells = [(l, np.array([a]), np.array([1.0])) for l, alphas in shells for a in alphas]
        out[symbol] = {"q": overlap3idx.three_index(primitive_shells), "shells": shells}
    return out


def gxtb_contract(primitive_entry, raw_coeffs):
    """
    Per-atom (60, nao, nao) from the element's primitive tensor and the molden
    coefficients of this atom (list per shell, raw-primitive convention).
    """
    shells = primitive_entry["shells"]
    n_prim_functions = sum(len(alphas) * (2 * l + 1) for l, alphas in shells)
    n_ao = sum(2 * l + 1 for l, _ in shells)
    contraction = np.zeros((n_prim_functions, n_ao))
    prim_offset = ao_offset = 0
    for (l, alphas), coeffs in zip(shells, raw_coeffs):
        # coefficient of the unit-norm primitive = raw coefficient / 3D norm of x^l exp(-a r^2)
        unit_coeffs = coeffs / (gxtb_molden.radial_norm(alphas, l) * np.sqrt((2 * l + 1) / (4 * np.pi)))
        prim_overlap = (2 * np.sqrt(np.outer(alphas, alphas)) / np.add.outer(alphas, alphas)) ** (l + 1.5)
        unit_coeffs = unit_coeffs / np.sqrt(unit_coeffs @ prim_overlap @ unit_coeffs)
        for coeff in unit_coeffs:
            for m in range(2 * l + 1):
                contraction[prim_offset + m, ao_offset + m] = coeff
            prim_offset += 2 * l + 1
        ao_offset += 2 * l + 1
    return np.einsum("kpq,pi,qj->kij", primitive_entry["q"], contraction, contraction)


def pm6_shells():
    """Per element, list of (l, n, zeta) from the MOPAC runs."""
    found = {}
    for path in sorted((RUNS / "mopac_runs").glob("*/mol.aux")):
        aux = mopac_aux.read(path)
        symbols = path.parent.joinpath("mol.mop").read_text().splitlines()[3:]
        symbols = [line.split()[0] for line in symbols if line.strip()]
        for atom, symbol in enumerate(symbols):
            if symbol in found:
                continue
            shells = []
            for mu in np.flatnonzero(aux["ao_atom"] == atom):
                kind = aux["ao_type"][mu]
                l = {"S": 0, "PX": 1, "X2": 2}.get(kind)
                if l is not None:
                    shells.append((l, int(aux["pqn"][mu]), float(aux["zeta"][mu])))
            found[symbol] = shells
    return found


def pm6():
    out = {}
    for symbol, shells in pm6_shells().items():
        radial = [(l, numerical.sto_radial(n, zeta)) for l, n, zeta in shells]
        out[symbol] = numerical.three_index(radial)
    return out


def pyscf_basis(basis):
    return {ELEMENTS[z]: overlap3idx.three_index_pyscf(ELEMENTS[z], basis) for z in ELEMENTS_OUT}


def save(tensors, path):
    torch.save({k: torch.from_numpy(np.ascontiguousarray(v)) for k, v in tensors.items()}, path)


if __name__ == "__main__":
    out_dir = Path(sys.argv[1])
    out_dir.mkdir(parents=True, exist_ok=True)
    use_legacy_aux()
    save(gfn1(), out_dir / "overlap3idx_gfn1_tblite.pt")
    save(pm6(), out_dir / "overlap3idx_pm6.pt")
    for basis in PYSCF_BASES:
        save(pyscf_basis(basis), out_dir / f"overlap3idx_pbe_{basis}.pt")
    primitive = gxtb_primitive()
    torch.save(
        {k: {"q": torch.from_numpy(v["q"]), "shells": [(l, torch.from_numpy(a)) for l, a in v["shells"]]} for k, v in primitive.items()},
        out_dir / "overlap3idx_gxtb_primitive.pt",
    )
