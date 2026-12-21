# OrbLearn

OrbLearn feeds orbital features from a quantum chemical calculation into equivariant graph neural
networks built on [e3nn](https://github.com/e3nn/e3nn) spherical harmonics. The matrices of a cheap
calculation (by default GFN1-xTB Fock F, density P, overlap S and core Hamiltonian H) are turned into
e3nn node and edge features following OrbNet-Equi, and an orbital interaction layer passes the
off-diagonal blocks to the backbone. The backbone itself is unchanged, so the same backbone can be
trained with atomistic inputs or with orbital inputs.

- Backbones: UNiTE (the OrbNet-Equi backbone), EquiformerV3 and eSEN. A NequIP adapter is included
  but was not used in the paper.
- Inputs: atomistic machine learning (AML: atomic numbers and positions) or orbital machine learning
  (OML: orbital features).
- Objectives: direct learning of the target, or Delta-learning of the difference between the target
  and the baseline value from the same calculation that produced the features.
- Targets on QM9: U0, HOMO and LUMO energies, and the dipole moment.

## Installation

Tested with Python 3.11. The models in the paper were trained with the versions in `requirements.txt`
(PyTorch 2.6.0 with CUDA 12.6). On Linux x86_64:

```bash
conda create -n orblearn python=3.11 -y
conda activate orblearn
pip install torch==2.6.0 --index-url https://download.pytorch.org/whl/cu126
pip install torch-scatter==2.1.2 torch-cluster==1.6.3 -f https://data.pyg.org/whl/torch-2.6.0+cu126.html
pip install -r requirements.txt
pip install .
```

Optional:

- `pip install tblite==0.4.0` (or `pip install .[xtb]`) to compute GFN1-xTB features with
  `orblearn.features.xtb`. The test suite also needs it.
- `pip install nequip==0.19.2` for the NequIP backbone.

In a process that uses both tblite and torch, import `orblearn.features.xtb` before torch: the libgomp
bundled with torch is too old for tblite.

## Data

### Feature file

`orblearn.util.dataset.QM9Orbital` reads one HDF5 file in which the per-molecule arrays of all
molecules are concatenated and located by offsets:

| Dataset | Shape, type | Content |
|---|---|---|
| `index` | (n_mol,) int | molecule id (QM9 gdb index), sorted in ascending order |
| `atom_offset` | (n_mol + 1,) int | start of each molecule in `z` and `pos_bohr` |
| `z` | (n_atoms,) int | atomic numbers (H, C, N, O, F) |
| `pos_bohr` | (n_atoms, 3) float | positions in bohr |
| `nao` | (n_mol,) int | number of atomic orbitals |
| `mat_offset` | (n_mol + 1,) int | start of each molecule in `matrices/*` |
| `matrices/<name>` | (sum of nao^2,) float32 | each matrix flattened row-major; names as in `data.matrices` (default F, P, S, H) |
| `qm9_labels` | (n_mol, n_props) float | labels in QM9 units (hartree; dipole in debye); column names in the attribute `qm9_props`, which must include `U0`, `homo`, `lumo` and `mu` as needed |
| `<baseline_group>/energy`, `homo`, `lumo` | (n_mol,) float | baseline values in hartree from the feature calculation (group `xtb` by default, `data.baseline_group`) |
| `<baseline_group>/dipole` | (n_mol, 3) float | baseline dipole vector in e bohr |
| `basis/coeff`, `basis/coeff_offset` | | g-xTB only: raw Molden contraction coefficients of each atom, see `orblearn/constants/README.md` |

All matrices are in atomic units. Within each atom the AOs must be in the order of the chosen basis
(`data.basis`, see `orblearn/modules/graph_loader.py`): for `gfn1`, H = [1s, 2s] and C, N, O, F =
[2s, 2px, 2pz, 2py], which is what `orblearn.features.xtb.run_gfn1` returns; for the other bases,
shells in their usual order with components in descending m (p = x, z, y).

The split file is an `.npz` with arrays `train`, `val` and `test` holding molecule ids from `index`.

### Computing features

- GFN1-xTB: `orblearn.features.xtb.run_gfn1(z, pos_bohr)` runs a restricted single point with
  [tblite](https://github.com/tblite/tblite) (0.4.0 was used for the paper) and returns F, P, S, H in the
  `gfn1` AO order, together with the xTB energy, HOMO, LUMO and dipole used as Delta-learning baselines.
- g-xTB: we used the g-xTB build of xtb 6.7.1 and do not redistribute it. Please obtain g-xTB from the
  original repository, https://github.com/grimme-lab/g-xtb, and follow its instructions (its README
  says the implementation will move into tblite). If you read the AOs from its Molden output, note
  that the contraction coefficients refer to raw Cartesian primitives
  (`tools/overlap3idx/gxtb_molden.py` reads them this way).
- PM6 with MOPAC 23.2.6 and PBE/STO-3G with PySCF 2.15.1 were also used in the paper.

Scripts that write complete feature files for these programs are not part of this repository. The
three-index overlap files that the node features need for each basis are in `orblearn/constants/`;
their provenance and the scripts that generate them are described in `orblearn/constants/README.md`
and `tools/overlap3idx/`.

## Training

`train.py` trains one model from a JSON config (fields in `orblearn/util/config.py`), keeps the
checkpoint with the best validation MAE and evaluates it on the test split:

```bash
python train.py --config CONFIG.json [--set optim.max_epochs=5 model.delta=true ...]
```

Results go to `save_dir` (`train.log`, `history.json`, `results.json`). A run resumes from
`save_dir/checkpoint.pt` if one exists.

`examples/qm9_equiformer_v3_oml_delta_U0.json` is the configuration of one model from the paper:
EquiformerV3 with GFN1-xTB orbital inputs, trained with Delta-learning on QM9 U0. Put the feature file
at `data/qm9_gfn1.h5` and the split at `data/qm9_split.npz` (or edit the paths), then run

```bash
bash examples/train_example.sh
```

The main settings:

- `data.orbital`: `true` for OML, `false` for AML.
- `model.delta`: `true` for Delta-learning, `false` for direct learning.
- `model.backbone`: `unite`, `equiformer_v3`, `esen` or `nequip`; `model.kwargs` go to the backbone.
- `model.head`: `sum` (U0), `attention` (HOMO, LUMO) or `dipole` (dipole moment).
- `data.matrices`: which matrices are used as inputs; `data.basis`: the AO basis of the matrices.

## Branches

The code for two experiments in the paper is kept on separate branches:

- `qm9star`: QM9star, with charged and open-shell molecules (spin-polarized matrices, a charge and spin
  embedding for the atomistic models, a per-charge energy offset).
- `hessian-qm9`: Hessian QM9 in vacuum and implicit solvent, built on `qm9star`.

## Layout

```
orblearn/
  features/xtb.py       GFN1-xTB matrices from tblite
  modules/              orbital graph construction, embedding, orbital interaction, readout heads
  models/               OrbLearn backbone interface and adapters (UNiTE, EquiformerV3, eSEN, NequIP)
  models/equiformer_v3, models/esen   vendored upstream code (see NOTICE)
  nn/, o3/, interface/  equivariant layers and e3nn helpers
  util/                 config, dataset, trainer
  constants/            three-index overlap tensors
train.py                training entry point
examples/               example config and training script
tools/overlap3idx/      generator of the three-index overlap tensors
test/                   tests (pytest)
```

## Tests

```bash
pip install .[xtb,test]
pytest test
```

`test/test_unite_faithful.py` compares UNiTE with the torch-gauge (GPL-3.0) based UNiTE in the
OrbitAll code and is skipped unless both are installed separately; neither is distributed here.

## Citation

If you use OrbLearn, please cite:

```bibtex
@unpublished{kang_orblearn,
  author = {Kang, Beom Seok and Goddard, William A., III},
  title  = {{OrbLearn}: Backbone-Agnostic Orbital Learning for Equivariant Molecular Property Prediction},
  note   = {In preparation}
}
```

Please also cite the backbones and the electronic structure methods you use.

## License

MIT, see `LICENSE`. Code from EquiformerV3, fairchem (eSEN) and OrbitAll is included under their MIT
licenses; see `NOTICE`.
