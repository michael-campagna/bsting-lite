"""Runs hermes-3's real ``tests/integrated/1D-conduction-fci`` MMS
convergence check through bsting_lite. Single electron species (no ions),
``[e] thermal_conduction=true`` + ``[collisions] electron_electron=true`` --
exercises the Spitzer-Harm-style parallel heat conduction term driven by
electron-electron self-collisions (``physics/collisions.py::
electron_electron_collision_frequency``, no ion/neutral pairing needed).
Tested field is ``Pe`` (density frozen via disable_ddt=true).
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))
from _mms_harness import check_convergence  # noqa: E402

BOUT_INP = Path(__file__).parent / "BOUT.inp"
GRID_DIR = Path("/tmp/mms_slab_extract")
NYLIST = [16, 32, 64, 128]
NOUT = 20
TIMESTEP = 1e3 / NOUT

if __name__ == "__main__":
    grid_files = {ny: GRID_DIR / f"MMS_straight_slab_6_{ny}_4.fci.grid.nc" for ny in NYLIST}
    for ny, path in grid_files.items():
        if not path.exists():
            raise FileNotFoundError(f"missing MMS grid {path} (extract mms_slab_fci.tar.xz first)")
    order, passed = check_convergence(BOUT_INP, grid_files, NOUT, TIMESTEP, species_name="e", field="pressure")
    sys.exit(0 if passed else 1)
