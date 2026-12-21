"""Run MOPAC PM6 on the test molecules into outputs/mopac_runs/<name>/."""
import sys

from pyscf.data.elements import ELEMENTS

import mopac_aux
from test_molecules import ANGSTROM_TO_BOHR, molecules_bohr

for name, (z, xyz) in molecules_bohr().items():
    mopac_aux.run([ELEMENTS[i] for i in z], xyz / ANGSTROM_TO_BOHR, f"outputs/mopac_runs/{name}", mopac=sys.argv[1])
