"""Runs hermes-3's real ``tests/integrated/2D-fluid-anomalous-fci`` MMS
convergence check through bsting_lite -- same BOUT.inp (copied verbatim, see
this directory's own ``BOUT.inp``/``runtest``), same nout/timestep override,
same grid resolutions and pass/fail threshold as the real ``runtest``
script.

Like ``2D-density-anomalous-fci``, exercises ``anomalous_diffusion_3d.py``'s
``use_finite_difference=True`` branch (task #151/#152, 2026-07-17), but with
both density AND pressure evolving simultaneously (``type = evolve_density,
evolve_pressure, anomalous_diffusion_3d``, real ``anomalous_chi`` also set,
not just ``anomalous_D``) -- uses ``check_convergence_multi`` so both
fields' convergence is checked from a single shared trajectory, matching
the real runtest's own ``varnames = ["Nh+", "Ph+"]``.

Resolution axis is ``nx``; the real runtest itself only uses 2 resolutions
(``nxlist = [36, 68]``), not 3 -- kept as-is here rather than padded with a
third for tidiness, since ``check_convergence_multi`` only needs the two
finest points anyway.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))
from _mms_harness import check_convergence_multi  # noqa: E402

BOUT_INP = Path(__file__).parent / "BOUT.inp"
GRID_DIR = Path("/tmp/mms_xz_extract")
NXLIST = [36, 68]
NOUT = 10
TIMESTEP = 1e7 / NOUT

if __name__ == "__main__":
    grid_files = {nx: GRID_DIR / f"MMS_straight_slab_{nx}_4_{nx - 4}.fci.grid.nc" for nx in NXLIST}
    for nx, path in grid_files.items():
        if not path.exists():
            raise FileNotFoundError(f"missing MMS grid {path} (extract mms_slab_fci_xz.tar.xz first)")
    results = check_convergence_multi(
        BOUT_INP, grid_files, NOUT, TIMESTEP,
        checks=[("h+", "density"), ("h+", "pressure")], axis="x",
    )
    sys.exit(0 if all(passed for _, passed in results.values()) else 1)
