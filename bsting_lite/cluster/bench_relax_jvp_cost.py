"""Task #75 follow-up: measures jax.jvp cost (what lineax.GMRES actually
pays per Krylov iteration inside diffrax's Newton solve -- see
integrate/diffrax_backend.py's own docstring, and task #69's finding that
this, not plain forward rhs() cost, is the metric that determines whether
a large-grid diffrax integration is tractable) for "relax" vs "banded" vs
"chebyshev" on the curved W7-X grid -- the same grid used throughout this
session's other benchmarks, for direct comparability.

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


def random_like(state, key):
    leaves, treedef = jax.tree_util.tree_flatten(state)
    keys = jax.random.split(key, len(leaves))
    new_leaves = [jax.random.normal(k, leaf.shape, dtype=leaf.dtype) for k, leaf in zip(keys, leaves)]
    return jax.tree_util.tree_unflatten(treedef, new_leaves)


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

key = jax.random.PRNGKey(0)

methods = [
    ("banded", {}),
    ("chebyshev", {}),
    ("relax", {}),
]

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
    rhs = build_rhs(geometry, transform, fv_geometry, config, dagp_fv_factors=dagp_fv_factors)
    rhs_fn = lambda y, r=rhs: r(0.0, y, None)

    tangent = random_like(state_m, key)

    t0 = time.time()
    dstate = rhs_fn(state_m)
    jax.block_until_ready(dstate)
    log(f"  primal rhs() first call (compile+exec): {time.time() - t0:.2f}s")

    t0 = time.time()
    for _ in range(N_REPEAT):
        dstate = rhs_fn(state_m)
    jax.block_until_ready(dstate)
    primal_time = (time.time() - t0) / N_REPEAT
    log(f"  primal rhs() steady-state: {primal_time*1000:.4f}ms")

    jvp_fn = jax.jit(lambda y, t, r=rhs_fn: jax.jvp(r, (y,), (t,)))
    out, tang_out = jvp_fn(state_m, tangent)
    jax.block_until_ready((out, tang_out))
    t0 = time.time()
    for _ in range(N_REPEAT):
        out, tang_out = jvp_fn(state_m, tangent)
    jax.block_until_ready((out, tang_out))
    jvp_time = (time.time() - t0) / N_REPEAT
    log(f"  jax.jvp steady-state: {jvp_time*1000:.4f}ms")
    log(f"  jvp/primal ratio: {jvp_time / primal_time:.2f}x")

log("\nDONE")
