"""Write the test molecules as .xyz files (angstrom) into the given directory."""
import sys
from pathlib import Path

import numpy as np
from pyscf.data.elements import ELEMENTS

from test_molecules import molecules_bohr, ANGSTROM_TO_BOHR

out = Path(sys.argv[1])
for name, (z, xyz) in molecules_bohr().items():
    lines = [str(len(z)), name] + [f"{ELEMENTS[zz]} {x:.10f} {y:.10f} {w:.10f}" for zz, (x, y, w) in zip(z, xyz / ANGSTROM_TO_BOHR)]
    (out / name).mkdir(exist_ok=True)
    (out / name / "mol.xyz").write_text("\n".join(lines) + "\n")
