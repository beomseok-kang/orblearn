#!/bin/bash
# Regenerate the 3-index overlap files of orblearn/constants (all but overlap3idx.pt, see README.md).
# Run from this folder:  TBLITE_SRC=... MOPAC=... XTB=... bash run.sh OUT_DIR
#   TBLITE_SRC  src/tblite of a tblite v0.4.0 checkout (GFN1-xTB basis parameters)
#   MOPAC       MOPAC executable (23.2.6 was used)
#   XTB         xtb executable of the g-xTB build (https://github.com/grimme-lab/g-xtb; xtb 6.7.1 was used)
set -e
OUT=$1
XTB=$(realpath "$XTB")
mkdir -p outputs/gxtb_runs
python write_xyz.py outputs/gxtb_runs
for dir in outputs/gxtb_runs/*/; do
    (cd "$dir" && "$XTB" mol.xyz --gxtb --molden > xtb.out 2>&1)
done
python run_mopac.py "$MOPAC"
python make_tensors.py "$OUT"
