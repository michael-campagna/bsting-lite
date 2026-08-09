"""Runs hermes-3's real ``tests/integrated/1D-momentum-fci`` MMS convergence
check through bsting_lite. Unlike ``1D-density-fci``/``1D-pressure-fci``, the
tested field is ``NVh+`` with ``isMMS=true`` set -- exercises
``physics/evolve_momentum.py``'s discretization swap (plain analytic
``Div_par(NV*V)`` instead of the flux-limited ``FV::Div_par_fvv``, see
``SpeciesConfig.momentum_mms``'s docstring) for the first time end-to-end.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))
from _mms_harness import check_convergence  # noqa: E402

BOUT_INP = Path(__file__).parent / "BOUT.inp"
GRID_DIR = Path("/tmp/mms_slab_extract")
NYLIST = [16, 32, 64, 128]
NOUT = 20
TIMESTEP = 1e4 / NOUT

if __name__ == "__main__":
    grid_files = {ny: GRID_DIR / f"MMS_straight_slab_6_{ny}_4.fci.grid.nc" for ny in NYLIST}
    for ny, path in grid_files.items():
        if not path.exists():
            raise FileNotFoundError(f"missing MMS grid {path} (extract mms_slab_fci.tar.xz first)")
    order, passed = check_convergence(BOUT_INP, grid_files, NOUT, TIMESTEP, species_name="h+", field="momentum")
    sys.exit(0 if passed else 1)
