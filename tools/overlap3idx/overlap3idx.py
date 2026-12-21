"""
On-atom 3-index overlaps Q[k, mu, nu] = <phi_mu phi_nu chi_k> for OrbNet-Equi's
diagonal reduction, computed with PySCF from primitive Gaussians.

Conventions (those of the existing orblearn/constants/overlap3idx.pt):
- auxiliary set: normalized primitive Gaussians, 16 s (128 * 0.5**i),
  8 p (32 * 0.25**i), 4 d (4 * 0.25**i); rows ordered s, then p as
  (exponent, m), then d as (exponent, m)
- AO and auxiliary components within a shell are in descending m:
  p = (x, z, y), d = (x2-y2, xz, z2, yz, xy) (PySCF real harmonics reversed)
- units: bohr

An AO basis is given as a list of shells (l, alphas, coeffs) whose coeffs
multiply normalized primitives; contractions are not renormalized here (tblite
doesn't either). An optional matrix `transform` (n_shell_functions_in, nao)
then mixes contracted functions, e.g. for tblite's orthogonalized H 2s.
"""
import numpy as np
from pyscf import gto

AUX_EXPONENTS = {
    0: 128.0 * 0.5 ** np.arange(16),
    1: 32.0 * 0.25 ** np.arange(8),
    2: 4.0 * 0.25 ** np.arange(4),
}


def descending_m(l):
    """Indices that reorder PySCF real harmonics of angular momentum l to descending m."""
    if l == 1:
        return [0, 2, 1]  # PySCF p is (x, y, z) = m (+1, -1, 0)
    return list(range(2 * l, -1, -1))  # PySCF l != 1 is m = -l..l


def primitive_mol(shells):
    """One-atom Mole (ghost at origin) with every primitive as its own normalized shell."""
    basis = []
    for l, alphas, _ in shells:
        for alpha in alphas:
            basis.append([l, [alpha, 1.0]])
    return gto.M(atom="X 0 0 0", basis={"X": basis}, verbose=0, unit="bohr")


def contraction_matrix(shells):
    """(n_primitive_functions, n_contracted_functions), contracted functions in descending m."""
    n_prim = sum(len(alphas) * (2 * l + 1) for l, alphas, _ in shells)
    n_ao = sum(2 * l + 1 for l, _, _ in shells)
    matrix = np.zeros((n_prim, n_ao))
    prim_offset = ao_offset = 0
    for l, alphas, coeffs in shells:
        order = descending_m(l)
        for coeff in coeffs:
            for out_m, pyscf_m in enumerate(order):
                matrix[prim_offset + pyscf_m, ao_offset + out_m] = coeff
            prim_offset += 2 * l + 1
        ao_offset += 2 * l + 1
    return matrix


def aux_mol():
    basis = []
    for l, exponents in AUX_EXPONENTS.items():
        for alpha in exponents:
            basis.append([l, [alpha, 1.0]])
    return gto.M(atom="X 0 0 0", basis={"X": basis}, verbose=0, unit="bohr")


def aux_order():
    """Permutation of PySCF aux functions into the s / p(exp, m) / d(exp, m) layout with descending m."""
    order = []
    offset = 0
    for l, exponents in AUX_EXPONENTS.items():
        for _ in exponents:
            order += [offset + i for i in descending_m(l)]
            offset += 2 * l + 1
    return order


def three_index(shells, transform=None):
    """(60, nao, nao) on-atom 3-index overlap for one element."""
    ao = primitive_mol(shells)
    aux = aux_mol()
    joint = ao + aux
    ints = joint.intor("int3c1e_sph", shls_slice=(0, ao.nbas, 0, ao.nbas, ao.nbas, joint.nbas))
    ints = ints[:, :, aux_order()]
    contraction = contraction_matrix(shells)
    if transform is not None:
        contraction = contraction @ transform
    q = np.einsum("pqk,pi,qj->kij", ints, contraction, contraction)
    return q


def two_index(shells, transform=None):
    """AO overlap of the same basis, in the same order, for checks."""
    ao = primitive_mol(shells)
    contraction = contraction_matrix(shells)
    if transform is not None:
        contraction = contraction @ transform
    return contraction.T @ ao.intor("int1e_ovlp_sph") @ contraction


def pyscf_ao_order(mol):
    """Permutation of a PySCF (spherical) AO list into per-shell descending m, keeping shell order."""
    order = []
    offset = 0
    for shell in range(mol.nbas):
        l = mol.bas_angular(shell)
        for _ in range(mol.bas_nctr(shell)):
            order += [offset + i for i in descending_m(l)]
            offset += 2 * l + 1
    return order


def three_index_pyscf(symbol, basis):
    """(60, nao, nao) for a named PySCF basis, AOs normalized as PySCF does, in pyscf_ao_order."""
    ao = gto.M(atom=f"{symbol} 0 0 0", basis=basis, spin=None, verbose=0, unit="bohr")
    aux = aux_mol()
    joint = ao + aux
    ints = joint.intor("int3c1e_sph", shls_slice=(0, ao.nbas, 0, ao.nbas, ao.nbas, joint.nbas))
    order = pyscf_ao_order(ao)
    return ints[order][:, order][:, :, aux_order()].transpose(2, 0, 1)
