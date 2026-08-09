"""Runs hermes-3's real ``tests/integrated/2D-density-anomalous-fci`` MMS
convergence check through bsting_lite -- same BOUT.inp (copied verbatim, see
this directory's own ``BOUT.inp``/``runtest``), same nout/timestep override,
same grid resolutions and pass/fail threshold as the real ``runtest``
script.

Exercises ``anomalous_diffusion_3d.py``'s ``use_finite_difference=True``
branch (``Div_a_Grad_perp_curv``, task #151/#152, 2026-07-17) -- this
BOUT.inp's own ``[h+] use_finite_difference = true`` is what every real
2D-*-anomalous-fci test sets, unlike the finite-volume default this
project's other anomalous-diffusion validation runs exercise.

Resolution axis is ``nx`` (this family's grids vary in x, not y -- see
``_mms_harness.py``'s ``field_error`` ``axis="x"`` docs), reusing the same
``MMS_straight_slab_{nx}_4_{nx-4}.fci.grid.nc`` grid family already
extracted for ``2D-vorticity-inversion-fci`` at ``/tmp/mms_xz_extract``
(same ``mms_slab_fci_xz`` grid archive both real runtests pull from).
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))
from _mms_harness import check_convergence  # noqa: E402

BOUT_INP = Path(__file__).parent / "BOUT.inp"
GRID_DIR = Path("/tmp/mms_xz_extract")
NXLIST = [36, 68, 132]
NOUT = 20
TIMESTEP = 1e7 / NOUT

if __name__ == "__main__":
    grid_files = {nx: GRID_DIR / f"MMS_straight_slab_{nx}_4_{nx - 4}.fci.grid.nc" for nx in NXLIST}
    for nx, path in grid_files.items():
        if not path.exists():
            raise FileNotFoundError(f"missing MMS grid {path} (extract mms_slab_fci_xz.tar.xz first)")
    order, passed = check_convergence(
        BOUT_INP, grid_files, NOUT, TIMESTEP, species_name="h+", field="density", axis="x",
    )
    sys.exit(0 if passed else 1)
