"""
Run MOPAC (PM6) and read its .aux file: Slater exponents and principal quantum
numbers per AO, the real STO overlap, density, eigenvectors and eigenvalues.
MOPAC AO order per atom is s, px, py, pz, then d as (x2-y2, xz, z2, yz, xy).
Energies are in eV.
"""
import re
import subprocess
from pathlib import Path

import numpy as np

KEYWORDS = "PM6 1SCF SCFCRT=1.D-12 AUX(PRECISION=9,MOS=9999) VECTORS ALLVEC HCORE"


def run(symbols, xyz_angstrom, workdir, charge=0, mopac="mopac"):
    workdir = Path(workdir)
    workdir.mkdir(parents=True, exist_ok=True)
    lines = [f"{KEYWORDS} CHARGE={charge}", "test", ""]
    lines += [f"{s} {x:.10f} 1 {y:.10f} 1 {z:.10f} 1" for s, (x, y, z) in zip(symbols, xyz_angstrom)]
    (workdir / "mol.mop").write_text("\n".join(lines) + "\n")
    subprocess.run([mopac, "mol.mop"], cwd=workdir, check=True, capture_output=True)
    return read(workdir / "mol.aux")


def _blocks(text):
    blocks = {}
    for match in re.finditer(r"^\s*([A-Z_.]+)(?:\[(\d+)\])?[=:]\s*\n?(.*?)(?=^\s*[A-Z_.]+(?:\[\d+\])?[=:]|\Z)", text, re.S | re.M):
        blocks.setdefault(match.group(1), match.group(3))
    return blocks


def _numbers(block):
    block = "\n".join(line for line in block.splitlines() if not line.strip().startswith("#"))
    return np.array([float(v) for v in block.split()])


def _lower_triangle(values, n):
    out = np.zeros((n, n))
    out[np.tril_indices(n)] = values
    return out + np.tril(out, -1).T


def read(path):
    blocks = _blocks(Path(path).read_text())
    zeta = _numbers(blocks["AO_ZETA"])
    n = len(zeta)
    vectors = _numbers(blocks["EIGENVECTORS"]).reshape(-1, n).T  # columns are MOs
    return {
        "ao_atom": _numbers(blocks["AO_ATOMINDEX"]).astype(int) - 1,
        "ao_type": blocks["ATOM_SYMTYPE"].split(),
        "zeta": zeta,
        "pqn": _numbers(blocks["ATOM_PQN"]).astype(int),
        "S": _lower_triangle(_numbers(blocks["OVERLAP_MATRIX"]), n),
        "P": _lower_triangle(_numbers(blocks["TOTAL_DENSITY_MATRIX"]), n),
        "C": vectors,
        "mo_energy": _numbers(blocks["EIGENVALUES"]),
        "mo_occ": _numbers(blocks["MOLECULAR_ORBITAL_OCCUPANCIES"]),
    }
