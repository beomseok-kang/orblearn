# Three-index overlap tensors

On-atom three-index overlaps Q[k, mu, nu] = <phi_mu phi_nu | chi_k> between pairs of atomic orbitals
phi of one element and the auxiliary Gaussians chi_k of OrbNet-Equi's diagonal reduction
(Qiao et al., PNAS 119, e2205221119 (2022), Appendix B.3). `orblearn.modules.graph_loader` uses them to
turn the on-atom blocks of each matrix into 16x0e + 8x1o + 4x2e node features.

Common format: a `torch.save`d dict from element symbol to a float64 tensor of shape (60, nao, nao), in
bohr. The 60 auxiliary functions are normalized primitive Gaussians: 16 s (exponents 128 * 0.5^i),
8 p (exponents 32, 8, 4, 2, 1, 0.5, 0.125, 0.03125) x 3 components, 4 d (exponents 4 * 0.25^i) x 5
components. Components within a shell, for auxiliaries and AOs alike, are in descending m:
p = (x, z, y), d = (x2-y2, xz, z2, yz, xy).

| File | `basis` in the config | AO basis | Elements |
|---|---|---|---|
| `overlap3idx.pt` | `gfn1` (default) | GFN1-xTB, H and He 1s as STO-6G | H to Bi (1-83) |
| `overlap3idx_gfn1_tblite.pt` | `gfn1_tblite` | GFN1-xTB as built by tblite 0.4.0 (H 1s STO-4G) | H C N O F P S Cl |
| `overlap3idx_pbe_sto-3g.pt` | `pbe_sto-3g` | STO-3G as in PySCF 2.15.1 | H C N O F P S Cl |
| `overlap3idx_pbe_def2-svp.pt` | `pbe_def2-svp` | def2-SVP as in PySCF 2.15.1 | H C N O F P S Cl |
| `overlap3idx_pm6.pt` | `pm6` | MOPAC 23.2.6 PM6 Slater orbitals | H C N O F P S Cl |
| `overlap3idx_gxtb_primitive.pt` | `gxtb` | g-xTB primitives (see below) | H C N O F P S Cl |

## overlap3idx.pt

This file was not generated in this work. It is the file distributed with the OrbitAll code
(https://doi.org/10.5281/zenodo.24522144), unchanged, and is the one used for all GFN1-xTB models in
the paper. How it was originally generated is not documented. Two details differ from the OrbNet-Equi
paper and from tblite:

- its p auxiliary exponents are the set listed above, not 32 * 0.25^i as stated in the OrbNet-Equi
  paper (found by fitting; the s and d exponents match the paper);
- H and He 1s are STO-6G expansions, whereas tblite 0.4.0, which produced our GFN1-xTB matrices, uses
  STO-4G for H 1s. C N O F P S Cl are unaffected.

With these two choices, `tools/overlap3idx/make_tensors.py` (`gfn1(h_1s_primitives=6)`) reproduces the
H C N O F P S Cl entries of this file to 3e-11. Other elements were not checked.

## The other files

Generated with the scripts in `tools/overlap3idx/` (`run.sh`), which reproduce the files here exactly:

- Gaussian bases (GFN1-xTB, STO-3G, def2-SVP, g-xTB): PySCF `int3c1e` integrals over normalized
  primitives, then contraction. The GFN1-xTB basis is read from the tblite 0.4.0 source, including its
  orthogonalization of H 2s against 1s.
- PM6: Slater exponents and principal quantum numbers from MOPAC's `.aux` output; radial integrals by
  quadrature, angular part as real Gaunt coefficients on a Lebedev grid.
- g-xTB: the contraction coefficients depend on the molecule, so this file holds per-element tensors
  over primitives (`{"q": (60, n, n), "shells": [(l, exponents), ...]}`). They are contracted per atom
  at load time (`graph_loader.contract_primitive`) with the raw contraction coefficients from g-xTB's
  Molden output, stored in the feature file under `basis/coeff`. These coefficients refer to raw
  Cartesian primitives r^l exp(-a r^2), not to normalized primitives (see `tools/overlap3idx/gxtb_molden.py`).

Checks done when the files were made, on small test molecules and their rotated copies: the
s-auxiliary limit recovers the on-atom AO overlap (to 1e-8); our GFN1-xTB basis reproduces tblite's
overlap matrix (5e-11) and our PM6 orbitals MOPAC's (2e-7); node features built from each program's
matrices rotate correctly (1e-14 to 4e-7, depending on the program's numerical accuracy).
