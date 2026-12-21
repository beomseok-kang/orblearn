# OrbLearn: `qm9star` branch

This branch holds the OrbLearn code used for the QM9star experiments of the OrbLearn paper (training
on QM9star and evaluation on the polypeptide extrapolation set). It starts from an earlier state of
`main` and is kept as the code that produced those results; it is not merged into `main`. Since
then, unused files were removed and comments, tests and licensing notes were updated; model and
training code are unchanged, except that the CGPCoupler and EvNorm layers were rewritten with
bit-identical outputs (see NOTICE).

For installation, the QM9 feature file layout and general usage, see the README on the `main`
branch. Install with `pip install -r requirements.txt` and `pip install .` as described there.

## What this branch adds

- `orblearn/util/qm9star.py`: `QM9StarOrbital` reads the QM9star and polypeptide HDF5 files
  distributed with the OrbitAll code (https://doi.org/10.5281/zenodo.24522144). Each split holds
  `<molecule>/<conformer>/` groups with atomic numbers, geometry (bohr), total charge, net spin, the
  reference total energy, the xTB baseline energy and the spGFN1-xTB matrices
  F_a, F_b, P_a, P_b, S and H.
- Charge and spin: `ChargeSpinEmbedding` (`orblearn/modules/embedding.py`), a UMA-style embedding
  of total charge and spin multiplicity added to the l = 0 atom features of the EquiformerV3 and
  eSEN atomistic (AML) inputs (backbone keyword `charge_spin`).
- Per-charge shift: `ChargeShift` in the sum head (`model.charge_offset: true` in the config), a
  bias per total charge fitted together with the per-element shifts by least squares on the
  training set and excluded from weight decay.
- Config: `data.dataset: "qm9star"` selects the loader; the HDF5 file holds the train, val and test
  groups, so `data.split_path` is not used.

## Tests

`pytest test`. The loader tests in `test/test_qm9star.py` need the QM9star HDF5 file; set
`QM9STAR_H5` to its path, otherwise they are skipped.
