"""Runs hermes-3's real ``tests/integrated/2D-neutral-perpdiffusion-fci``
MMS convergence check through bsting_lite -- same BOUT.inp (copied verbatim,
see this directory's own ``BOUT.inp``/``runtest``), same nout/timestep
override, same grid resolutions and pass/fail threshold as the real
``runtest`` script.

``[h] evolve_momentum = false`` -- the parallel-advection-driven parts of
``ddt(Nh)``/``ddt(Ph)`` vanish entirely (real C++'s own `if (evolve_
momentum) {...} else {ddt=0.0}` gate), leaving pure perpendicular diffusion
+ sources -- exercises ``physics/neutral_mixed.py``'s new ``evolve_momentum``
gate (task #151/#152, 2026-07-17) together with ``use_finite_difference=
true`` (``Div_a_Grad_perp_curv``, same flag/operator as
``anomalous_diffusion_3d``'s own). ``isMMS=true`` is also set in the
BOUT.inp but is a structural no-op here since ``evolve_momentum=false``
already zeroes out everything it would otherwise gate.

Resolution axis is ``nx`` (same ``mms_slab_fci_xz`` grid family as the
2D-*-anomalous-fci tests, already extracted at ``/tmp/mms_xz_extract``).
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))
from _mms_harness import check_convergence_multi  # noqa: E402

BOUT_INP = Path(__file__).parent / "BOUT.inp"
GRID_DIR = Path("/tmp/mms_xz_extract")
NXLIST = [36, 68]
NOUT = 10
TIMESTEP = 1e3 / NOUT

if __name__ == "__main__":
    grid_files = {nx: GRID_DIR / f"MMS_straight_slab_{nx}_4_{nx - 4}.fci.grid.nc" for nx in NXLIST}
    for nx, path in grid_files.items():
        if not path.exists():
            raise FileNotFoundError(f"missing MMS grid {path} (extract mms_slab_fci_xz.tar.xz first)")
    results = check_convergence_multi(
        BOUT_INP, grid_files, NOUT, TIMESTEP,
        checks=[("h", "density"), ("h", "pressure")], axis="x",
    )
    sys.exit(0 if all(passed for _, passed in results.values()) else 1)
