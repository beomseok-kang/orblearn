"""
On-atom 3-index overlaps for arbitrary radial functions (used for Slater-type
orbitals): Q = (radial integral) x (real Gaunt coefficient). The radial integral
is done with scipy quad, the angular one on a Lebedev grid with real spherical
harmonics taken from PySCF, so components follow the same convention and
descending-m order as overlap3idx.py.
"""
import numpy as np
from pyscf import dft, gto
from scipy.integrate import quad
from scipy.special import factorial, gamma

from overlap3idx import AUX_EXPONENTS, descending_m


def real_harmonics(l, directions):
    """PySCF real spherical harmonics of degree l at unit vectors, (n_points, 2l+1), descending m, unit norm on the sphere."""
    mol = gto.M(atom="X 0 0 0", basis={"X": [[l, [1.0, 1.0]]]}, verbose=0, unit="bohr")
    sphere, weights = _lebedev(29)
    norm = np.sqrt(weights @ mol.eval_gto("GTOval_sph", sphere) ** 2)
    return (mol.eval_gto("GTOval_sph", directions) / norm)[:, descending_m(l)]


def angular_table(l_max_ao, l_max_aux=2, lebedev_order=29):
    directions, weights = _lebedev(lebedev_order)
    ylm = {l: real_harmonics(l, directions) for l in range(max(l_max_ao, l_max_aux) + 1)}
    table = {}
    for l1 in range(l_max_ao + 1):
        for l2 in range(l_max_ao + 1):
            for l3 in range(l_max_aux + 1):
                table[l1, l2, l3] = np.einsum("p,pa,pb,pc->abc", weights, ylm[l1], ylm[l2], ylm[l3])
    return table


def _lebedev(order):
    n_points = {29: 302, 41: 590}[order]
    grid = dft.LebedevGrid.MakeAngularGrid(n_points)
    return grid[:, :3], grid[:, 3] / grid[:, 3].sum() * 4 * np.pi


def sto_radial(n, zeta):
    norm = (2 * zeta) ** n * np.sqrt(2 * zeta / factorial(2 * n))
    return lambda r: norm * r ** (n - 1) * np.exp(-zeta * r)


def gto_radial(l, alphas, coeffs):
    """Contraction of primitives normalized as in PySCF (radial part integrates to 1 with r^2)."""
    norms = np.array([np.sqrt(2 * (2 * a) ** (l + 1.5) / gamma(l + 1.5)) for a in alphas])
    return lambda r: np.sum(coeffs * norms * np.exp(-np.multiply.outer(r**2, alphas)), axis=-1) * r**l


def three_index(radial_shells, l_max_aux=2):
    """radial_shells: list of (l, radial function). Returns (60, nao, nao) in the overlap3idx.py layout."""
    table = angular_table(max(l for l, _ in radial_shells), l_max_aux)
    aux = [(l, a) for l in range(l_max_aux + 1) for a in AUX_EXPONENTS[l]]
    offsets = np.cumsum([0] + [2 * l + 1 for l, _ in radial_shells])
    n_aux = sum(2 * l + 1 for l, _ in aux)
    q = np.zeros((n_aux, offsets[-1], offsets[-1]))
    row = 0
    for l3, alpha in aux:
        aux_radial = gto_radial(l3, [alpha], np.array([1.0]))
        for i, (l1, f1) in enumerate(radial_shells):
            for j, (l2, f2) in enumerate(radial_shells):
                # break points at the auxiliary's width and on the scale of valence orbitals (bohr)
                edges = sorted({0.0, 1.0, 5.0, 20.0, 60.0, min(1.0 / np.sqrt(alpha), 60.0)}) + [np.inf]
                radial = sum(
                    quad(lambda r: f1(r) * f2(r) * aux_radial(r) * r**2, a, b, epsabs=0, epsrel=1e-13, limit=200)[0]
                    for a, b in zip(edges[:-1], edges[1:])
                )
                block = radial * table[l1, l2, l3]  # (2l1+1, 2l2+1, 2l3+1)
                q[row : row + 2 * l3 + 1, offsets[i] : offsets[i + 1], offsets[j] : offsets[j + 1]] = block.transpose(2, 0, 1)
        row += 2 * l3 + 1
    return q
