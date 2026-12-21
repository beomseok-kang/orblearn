# OrbLearn: `hessian-qm9` branch

This branch holds the OrbLearn code used for the Hessian QM9 experiments of the OrbLearn paper
(per-environment and joint models). It builds on the `qm9star` branch and is kept as the code that
produced those results; it is not merged into `main`. Since then, unused files were removed and
comments, tests and licensing notes were updated; model and training code are unchanged, except
that the CGPCoupler and EvNorm layers were rewritten with bit-identical outputs (see NOTICE).

For installation, the QM9 feature file layout and general usage, see the README on the `main`
branch. Install with `pip install -r requirements.txt` and `pip install .` as described there.

## What this branch adds

On top of the `qm9star` branch (QM9star loader, charge/spin embedding and per-charge shift; see the
README of that branch):

- `orblearn/util/qm9star.py`: the loader also reads the ωB97X total energy (`wB97X_Etot_Ha`) of
  Hessian QM9 files written in the QM9star layout.
- Environment filter: `data.conformers` (a list of conformer keys) keeps only those conformers. In
  the Hessian QM9 files the conformer key is the solvent environment, so a per-environment model
  sets e.g. `data.conformers: ["water"]`; leaving it unset trains one model on all environments.

## Tests

`pytest test`. `test/test_qm9star.py` needs the QM9star HDF5 file (`QM9STAR_H5`) and
`test/test_hessian_qm9.py` the Hessian QM9 HDF5 file in the QM9star layout (`HESSIAN_QM9_H5`); each is
skipped if its variable is not set.
