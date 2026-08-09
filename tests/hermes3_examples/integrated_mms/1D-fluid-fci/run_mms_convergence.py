"""Runs hermes-3's real ``tests/integrated/1D-fluid-fci`` MMS convergence
check through bsting_lite. Unlike ``1D-{density,pressure,momentum}-fci``
(exactly one field free, the other two frozen via disable_ddt=true), all
three of Nh+/Ph+/NVh+ evolve simultaneously here with real manufactured
sources -- checks all three fields' convergence orders from a single set
of resolution runs (see ``_mms_harness.check_convergence_multi``).
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))
from _mms_harness import check_convergence_multi  # noqa: E402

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
    checks = [("h+", "density"), ("h+", "pressure"), ("h+", "momentum")]
    results = check_convergence_multi(BOUT_INP, grid_files, NOUT, TIMESTEP, checks)
    sys.exit(0 if all(passed for _, passed in results.values()) else 1)
