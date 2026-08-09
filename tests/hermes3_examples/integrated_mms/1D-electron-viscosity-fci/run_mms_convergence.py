"""Runs hermes-3's real ``tests/integrated/1D-electron-viscosity-fci`` MMS
convergence check through bsting_lite. Electron species + ``collisions`` +
``electron_viscosity``, N/P frozen via disable_ddt=true, NVe free with
isMMS=true -- exercises ``physics/electron_viscosity.py`` for the first
time under MMS.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))
from _mms_harness import check_convergence  # noqa: E402

BOUT_INP = Path(__file__).parent / "BOUT.inp"
GRID_DIR = Path("/tmp/mms_slab_extract")
NYLIST = [16, 32, 64, 128]
NOUT = 5
TIMESTEP = 1e2 / NOUT

if __name__ == "__main__":
    grid_files = {ny: GRID_DIR / f"MMS_straight_slab_6_{ny}_4.fci.grid.nc" for ny in NYLIST}
    for ny, path in grid_files.items():
        if not path.exists():
            raise FileNotFoundError(f"missing MMS grid {path} (extract mms_slab_fci.tar.xz first)")
    order, passed = check_convergence(BOUT_INP, grid_files, NOUT, TIMESTEP, species_name="e", field="momentum")
    sys.exit(0 if passed else 1)
