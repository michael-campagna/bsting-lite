"""Runs hermes-3's real ``tests/integrated/2D-vorticity-inversion-fci``
convergence check through bsting_lite. Unlike every other MMS test here, this
one does no time integration at all (real ``runtest`` overrides
``nout=1 timestep=1e-12`` -- effectively zero elapsed time) -- it's a pure
static Laplacian-invert accuracy check: solve for ``phi`` once from the
prescribed initial N/NV/P/Vort, and compare against ``NVh+``'s own
``function=`` value (the real test's own trick: `[Vort] function=` was
constructed offline so the exact phi solution equals `[NVh+] function=`,
used as a convenient "known answer" placeholder instead of a separate
``solution=`` field). Resolution axis is ``nx`` (matching this test's own
``mesh:file=`` grid family), same as the 2D-*-anomalous-fci tests.
"""

import sys
from pathlib import Path

import jax.numpy as jnp
import numpy as np

sys.path.insert(0, str(Path(__file__).parent.parent))

from bsting_lite.config.loader import load_initial_state, load_run_config  # noqa: E402
from bsting_lite.fci.transform import build_fci_transform  # noqa: E402
from bsting_lite.grid.geometry import build_geometry, normalize_geometry  # noqa: E402
from bsting_lite.grid.gridfile import load_raw_grid  # noqa: E402
from bsting_lite.physics.rhs import compute_phi_trajectory  # noqa: E402

BOUT_INP = Path(__file__).parent / "BOUT.inp"
GRID_DIR = Path("/tmp/mms_xz_extract")
NXLIST = [36, 68, 132]
ORDER_THRESHOLD = 1.8


def gridname(nx: int) -> Path:
    return GRID_DIR / f"MMS_straight_slab_{nx}_4_{nx - 4}.fci.grid.nc"


def run_case(nx: int) -> tuple[float, float]:
    raw_grid = load_raw_grid(gridname(nx))
    run_config = load_run_config(BOUT_INP, raw_grid)
    geometry = normalize_geometry(build_geometry(raw_grid, toroidal_y=True), run_config.normalization)
    build_fci_transform(raw_grid)  # not needed downstream, matches other harness calls' side effects
    state0 = load_initial_state(BOUT_INP, raw_grid, run_config, geometry)

    trajectory = {
        "fields": {"vorticity": jnp.asarray(state0["fields"]["vorticity"])[None]},
        "species": {
            name: {"pressure": jnp.asarray(s["pressure"])[None]}
            for name, s in state0["species"].items()
        },
    }
    phi = compute_phi_trajectory(geometry, run_config, trajectory)[0]
    solution = state0["species"]["h+"]["momentum"]  # NVh+'s own function= value

    mxg = run_config.mxg
    interior_x = slice(mxg, raw_grid.nx - mxg)
    E = np.asarray(phi - solution)[interior_x, 0, :]
    l2 = float(np.sqrt(np.mean(E ** 2)))
    linf = float(np.max(np.abs(E)))
    return l2, linf


if __name__ == "__main__":
    for nx in NXLIST:
        if not gridname(nx).exists():
            raise FileNotFoundError(f"missing grid {gridname(nx)}")
    l2s = []
    for nx in NXLIST:
        l2, linf = run_case(nx)
        l2s.append(l2)
        print(f"nx={nx:5d}  l2={l2:.6e}  linf={linf:.6e}", flush=True)

    dx = 1.0 / np.array(NXLIST, dtype=float)
    order = float(np.log(l2s[-1] / l2s[-2]) / np.log(dx[-1] / dx[-2]))
    passed = order >= ORDER_THRESHOLD
    print(f"Convergence order (phi) = {order:.3f} (threshold {ORDER_THRESHOLD}) -- "
          f"{'PASS' if passed else 'FAIL'}", flush=True)
    sys.exit(0 if passed else 1)
