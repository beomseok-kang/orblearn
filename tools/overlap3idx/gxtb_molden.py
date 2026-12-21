"""
Read the molden file written by the g-xTB build of xtb (tblite molden writer).

Two things differ from what pyscf.tools.molden.load assumes:
- contraction coefficients multiply raw Cartesian primitives x^a y^b z^c exp(-alpha r^2)
  (each contracted function is then normalized in 3D), not normalized primitives;
- d shells are Cartesian (6 per shell, molden order xx yy zz xy xz yz) while the MOs
  span the spherical space; relative to PySCF's Cartesian d functions the
  coefficients carry an extra factor sqrt(5 / 4 pi).
Both were found by requiring C^T S C = 1 for the MOs.
"""
import numpy as np
from pyscf import gto
from scipy.special import gamma

ANGULAR = {"s": 0, "p": 1, "d": 2, "f": 3}
# Molden Cartesian order -> PySCF Cartesian order (xx xy xz yy yz zz)
MOLDEN_TO_PYSCF_CART = {0: [0], 1: [0, 1, 2], 2: [0, 3, 5, 1, 2, 4]}
D_SCALE = np.sqrt(5 / (4 * np.pi))


def radial_norm(alpha, l):
    return np.sqrt(2 * (2 * alpha) ** (l + 1.5) / gamma(l + 1.5))


def parse(path):
    lines = open(path).read().splitlines()
    atoms, shells, mos = [], {}, []
    section = None
    i = 0
    while i < len(lines):
        line = lines[i].strip()
        if line.startswith("["):
            section = line.split("]")[0][1:].upper()
            i += 1
            continue
        parts = line.split()
        if section == "ATOMS" and parts:
            atoms.append((parts[0], int(parts[2]), [float(v) for v in parts[3:6]]))
        elif section == "GTO" and parts:
            if parts[0].isdigit():
                current = shells.setdefault(int(parts[0]) - 1, [])
            elif parts[0].lower() in ANGULAR:
                n = int(parts[1])
                prims = np.array([[float(v.replace("D", "E")) for v in lines[i + 1 + k].split()] for k in range(n)])
                current.append((ANGULAR[parts[0].lower()], prims[:, 0], prims[:, 1]))
                i += n
        elif section == "MO" and parts:
            if parts[0].startswith("Sym="):
                mo = {"coeff": {}}
                mos.append(mo)
            elif parts[0].startswith("Ene="):
                mo["energy"] = float(parts[1])
            elif parts[0].startswith("Spin="):
                mo["spin"] = parts[1].lower()
            elif parts[0].startswith("Occup="):
                mo["occ"] = float(parts[1])
            elif parts[0].isdigit():
                mo["coeff"][int(parts[0]) - 1] = float(parts[1])
        i += 1
    return atoms, shells, mos


def build(path):
    """PySCF Mole (spherical, normalized AOs), MO energies/occupations/coefficients per spin, and the shells."""
    atoms, shells, mos = parse(path)
    basis = {}
    atom_list = []
    for ia, (symbol, z, xyz) in enumerate(atoms):
        label = f"{symbol}{ia + 1}"
        atom_list.append((label, xyz))
        basis[label] = [[l, *[[a, c / radial_norm(a, l)] for a, c in zip(alphas, coeffs)]] for l, alphas, coeffs in shells[ia]]
    n_electrons = sum(z for _, z, _ in atoms)
    kwargs = dict(atom=atom_list, basis=basis, unit="bohr", spin=n_electrons % 2, verbose=0)
    mol = gto.M(cart=False, **kwargs)
    mol_cart = gto.M(cart=True, **kwargs)

    order, scale = [], []
    offset = 0
    for ia in range(len(atoms)):
        for l, _, _ in shells[ia]:
            n_cart = (l + 1) * (l + 2) // 2
            order += [offset + k for k in np.argsort(MOLDEN_TO_PYSCF_CART[l])]
            scale += [D_SCALE if l == 2 else 1.0] * n_cart
            offset += n_cart
    scale = np.array(scale)

    s_sph = mol.intor("int1e_ovlp_sph")
    s_cart = mol_cart.intor("int1e_ovlp_cart")
    c2s = mol.cart2sph_coeff()
    result = {}
    for spin in ("alpha", "beta"):
        selected = [mo for mo in mos if mo.get("spin", "alpha") == spin]
        if not selected:
            continue
        coeff = np.zeros((offset, len(selected)))
        for j, mo in enumerate(selected):
            for k, v in mo["coeff"].items():
                coeff[k, j] = v
        coeff_cart = coeff[order] * scale[:, None]
        coeff_sph = np.linalg.solve(s_sph, c2s.T @ s_cart @ coeff_cart)
        result[spin] = {
            "energy": np.array([mo["energy"] for mo in selected]),
            "occ": np.array([mo["occ"] for mo in selected]),
            "coeff": coeff_sph,
        }
    return mol, result, shells
