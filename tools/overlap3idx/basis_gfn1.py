"""
GFN1-xTB basis exactly as tblite builds it (src/tblite/xtb/gfn1.f90, add_basis):
STO-nG expansions of Slater shells (src/tblite/basis/slater.f90), coefficients for
normalized primitives, no contraction renormalization; a second shell of the same
l (H 2s, and some heavier elements) is Gram-Schmidt orthogonalized to the first
(src/tblite/basis/ortho.f90). Parameters are parsed from the tblite source (v0.4.0, path in the
environment variable TBLITE_SRC, e.g. tblite/src/tblite) so nothing is retyped.
"""
import os
import re
from pathlib import Path

import numpy as np

TBLITE_SRC = Path(os.environ.get("TBLITE_SRC", "tblite/src/tblite"))


def fortran_array(text, name):
    match = re.search(rf"::\s*{name}\b[^=]*=\s*(?:reshape\()?\[(.*?)\]", text, re.S)
    body = re.sub(r"!.*", "", match.group(1)).replace("&", " ").replace("_wp", "")
    body = body.replace("d", "e").replace("D", "e")
    return np.array([float(v) for v in body.replace(",", " ").split()])


def load_tables():
    gfn1 = (TBLITE_SRC / "xtb/gfn1.f90").read_text()
    slater = (TBLITE_SRC / "basis/slater.f90").read_text()
    max_shell, nf = 3, 15
    tables = {
        "nshell": fortran_array(gfn1, "nshell").astype(int),
        "ang": fortran_array(gfn1, "ang_shell").astype(int).reshape(-1, max_shell),
        "n": fortran_array(gfn1, "principal_quantum_number").astype(int).reshape(-1, max_shell),
        "nprim": fortran_array(gfn1, "number_of_primitives").astype(int).reshape(-1, max_shell),
        "zeta": fortran_array(gfn1, "slater_exponent").reshape(-1, max_shell),
        "alpha": {1: fortran_array(slater, "pAlpha1").reshape(nf, 1)},
        "coeff": {1: np.ones((nf, 1))},
    }
    for ng in range(2, 7):
        tables["alpha"][ng] = fortran_array(slater, f"pAlpha{ng}").reshape(nf, ng)
        tables["coeff"][ng] = fortran_array(slater, f"pCoeff{ng}").reshape(nf, ng)
    tables["alpha6s"] = fortran_array(slater, "pAlpha6s")
    tables["coeff6s"] = fortran_array(slater, "pCoeff6s")
    tables["alpha6p"] = fortran_array(slater, "pAlpha6p")
    tables["coeff6p"] = fortran_array(slater, "pCoeff6p")
    return tables


def slater_to_gauss(tables, ng, n, l, zeta):
    if n == 6:
        key = "6s" if l == 0 else "6p"
        return tables["alpha" + key] * zeta**2, tables["coeff" + key]
    ityp = {0: n, 1: 4 + n, 2: 7 + n, 3: 9 + n, 4: 10 + n}[l] - 1
    return tables["alpha"][ng][ityp] * zeta**2, tables["coeff"][ng][ityp]


def primitive_overlap(alpha_a, alpha_b, l):
    """Overlap of two normalized one-center primitives with the same l."""
    return (2 * np.sqrt(alpha_a * alpha_b) / (alpha_a + alpha_b)) ** (l + 1.5)


def shells_and_transform(z, tables=None):
    """Shells (l, alphas, coeffs) and the AO transform implementing tblite's orthogonalization."""
    tables = tables or load_tables()
    nsh = tables["nshell"][z - 1]
    shells = []
    for ish in range(nsh):
        l = tables["ang"][z - 1, ish]
        alphas, coeffs = slater_to_gauss(
            tables, tables["nprim"][z - 1, ish], tables["n"][z - 1, ish], l, tables["zeta"][z - 1, ish]
        )
        shells.append((int(l), alphas, coeffs))

    offsets = np.cumsum([0] + [2 * l + 1 for l, _, _ in shells])
    transform = np.eye(offsets[-1])
    first_of_l = {}
    for ish, (l, alphas, coeffs) in enumerate(shells):
        if l not in first_of_l:
            first_of_l[l] = ish
            continue
        # j' = (j - <i|j> i) / norm, as in tblite's orthogonalize (only s shells occur in GFN1)
        _, alphas_i, coeffs_i = shells[first_of_l[l]]
        sij = coeffs_i @ primitive_overlap(alphas_i[:, None], alphas[None, :], l) @ coeffs
        sii = coeffs_i @ primitive_overlap(alphas_i[:, None], alphas_i[None, :], l) @ coeffs_i
        sjj = coeffs @ primitive_overlap(alphas[:, None], alphas[None, :], l) @ coeffs
        norm = np.sqrt(sjj - 2 * sij**2 + sij**2 * sii)
        for m in range(2 * l + 1):
            i, j = offsets[first_of_l[l]] + m, offsets[ish] + m
            transform[:, j] = 0
            transform[j, j] = 1 / norm
            transform[i, j] = -sij / norm
    return shells, transform
