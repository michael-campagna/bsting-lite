"""Task #75: profiles the full rhs() call cost across the vorticity/
potential methods (dense, banded, chebyshev, relax) on the same curved
W7-X grid -- the fair comparison for "relax", since it has no inner solve
step at all (a single matvec via dagp instead), so comparing just a
"solve" cost against the other methods' solve costs isn't apples-to-apples
the way it was for dense-vs-banded-vs-chebyshev. The full rhs() call is
the right unit: what does one Newton/GMRES/Kvaerno-stage-worth of RHS
evaluation actually cost with each method.

Updated (task #109, 2026-07-12) to the consolidated 5-method production
set -- "variational" (superseded by "banded") and its own
`vorticity_chebyshev_degree` kwarg (already unused by "chebyshev" itself)
dropped, since RunConfig no longer accepts either.
"""

import time
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

from bsting_lite.config.normalization import Normalization
from bsting_lite.config.schema import DriftConfig, RunConfig, SolverConfig, SpeciesConfig
from bsting_lite.fci.transform import build_fci_transform
from bsting_lite.grid.geometry import build_geometry, normalize_geometry
from bsting_lite.grid.gridfile import load_dagp_fv_fields, load_raw_grid
from bsting_lite.operators.finite_volume import build_fv_geometry
from bsting_lite.operators.perpendicular import resolve_dagp_fv_factors
from bsting_lite.physics.rhs import build_rhs
from bsting_lite.physics.state import add_phi1, add_vorticity

RUN_DIR = Path("tests/validation_runs/vorticity_curved")
GRID_FILE = RUN_DIR / "W7X_smooth_fci_example_1.fci.grid.nc"
NORMALIZATION = Normalization.from_reference_quantities(Tnorm=20.0, Nnorm=5e18, Bnorm=2.5)
N_REPEAT = 20


def log(msg):
    print(msg, flush=True)


def _synthetic_profile(nx, ny, nz, base, amp):
    x = np.linspace(0.0, 1.0, nx)[:, None, None]
    y = np.linspace(0.0, 2 * np.pi, ny, endpoint=False)[None, :, None]
    z = np.linspace(0.0, 2 * np.pi, nz, endpoint=False)[None, None, :]
    return jnp.asarray(base + amp * (0.5 * np.sin(2 * x) + 0.3 * np.cos(y) + 0.2 * np.sin(z)))


log(f"JAX devices: {jax.devices()}")

raw_grid = load_raw_grid(GRID_FILE)
geometry = normalize_geometry(build_geometry(raw_grid, toroidal_y=True), NORMALIZATION)
transform = build_fci_transform(raw_grid)
fv_geometry = build_fv_geometry(geometry, transform)
grid_dagp_fv = load_dagp_fv_fields(GRID_FILE)
dagp_fv_factors = resolve_dagp_fv_factors(geometry, NORMALIZATION, grid_dagp_fv=grid_dagp_fv)

nx, ny, nz = raw_grid.nx, raw_grid.ny, raw_grid.nz
shape = (nx, ny, nz)

state0 = {
    "species": {
        "h+": {
            "density": _synthetic_profile(*shape, 1.0, 0.05),
            "momentum": _synthetic_profile(*shape, 0.0, 0.02),
            "pressure": _synthetic_profile(*shape, 1.0, 0.05),
        },
        "e": {
            "density": _synthetic_profile(*shape, 1.0, 0.02),
            "momentum": _synthetic_profile(*shape, 0.0, 0.01),
            "pressure": _synthetic_profile(*shape, 1.0, 0.03),
        },
    },
    "fields": {},
}
state0 = add_vorticity(state0, shape)
state0["fields"]["vorticity"] = _synthetic_profile(*shape, 0.0, 0.01)

methods = [
    ("dense", {}),
    ("banded", {}),
    ("chebyshev", {}),
    ("relax", {}),
]

results = {}
for method, kwargs in methods:
    log(f"\n=== method={method} ===")
    state_m = state0
    if method == "relax":
        state_m = add_phi1(state0, shape)
        state_m["fields"]["phi1"] = jnp.zeros(shape)

    config = RunConfig(
        grid_file=Path("unused"), normalization=NORMALIZATION, solver=SolverConfig(),
        drift=DriftConfig(enable_diamagnetic_drift=True),
        species_config=(
            SpeciesConfig(name="h+", charge=1.0, AA=1.0),
            SpeciesConfig(name="e", charge=-1.0, AA=1.0 / 1836.0, is_electron=True),
        ),
        include_vorticity=True, vorticity_average_atomic_mass=1.0,
        vorticity_laplacian_method=method, **kwargs,
    )

    t0 = time.time()
    rhs = build_rhs(geometry, transform, fv_geometry, config, dagp_fv_factors=dagp_fv_factors)
    build_time = time.time() - t0
    log(f"  build_rhs (one-time setup): {build_time:.2f}s")

    rhs_jit = jax.jit(lambda y, r=rhs: r(0.0, y, None))

    t0 = time.time()
    dstate = rhs_jit(state_m)
    jax.block_until_ready(dstate)
    first_call = time.time() - t0
    log(f"  first rhs() call (compile+exec): {first_call:.3f}s")

    t0 = time.time()
    for _ in range(N_REPEAT):
        dstate = rhs_jit(state_m)
    jax.block_until_ready(dstate)
    steady_state = (time.time() - t0) / N_REPEAT
    log(f"  steady-state rhs() call: {steady_state*1000:.4f}ms")

    results[method] = (build_time, steady_state)

log("\n=== summary ===")
log(f"{'method':<15}{'build_rhs (s)':<18}{'per-call rhs() (ms)':<20}")
for method, (build_time, steady_state) in results.items():
    log(f"{method:<15}{build_time:<18.2f}{steady_state*1000:<20.4f}")

log("\nDONE")
