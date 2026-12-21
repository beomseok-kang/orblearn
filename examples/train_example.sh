#!/bin/bash
# EquiformerV3 with GFN1-xTB orbital inputs and Delta-learning on QM9 U0, with the settings used in the paper.
# Run from the repository root once the feature file and split are in place (see README.md):
#   bash examples/train_example.sh
# Extra arguments are passed to train.py, e.g. a quick check on a few molecules:
#   bash examples/train_example.sh --set optim.max_epochs=1 data.train_size=32 data.eval_size=16 save_dir=runs/smoke
set -e
python train.py --config examples/qm9_equiformer_v3_oml_delta_U0.json "$@"
