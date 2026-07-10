"""One-off benchmark script for task #58: dense (factorized) vs
variational (matrix-free CG) Laplacian-invert timing at two grid
resolutions, on real GPU hardware (matching this project's own
convention that performance numbers come from real SLURM GPU runs, not
CPU). Not a permanent module -- run via bsting_rf/cluster/run_gpu.sbatch
or srun, see PARITY.md's task #55/#58 entry for the recorded results.
"""

import sys
import time

import jax

from bsting_rf.config.normalization import Normalization
from bsting_rf.grid.geometry import build_geometry, normalize_geometry
from bsting_rf.grid.gridfile import load_raw_grid
from bsting_rf.io.hermes3_dump import get_field
from bsting_rf.operators.laplacian import build_laplacian_coeffs, factorize_laplacian_per_plane
from bsting_rf.physics.vorticity import pi_hat, solve_phi
from pathlib import Path

AA_H, Z_H = 1.0, 1.0
AA_E, Z_E = 1.0 / 1836.0, -1.0

CASES = [
    ("flat_ny16 (8x32x4)", Path("tests/validation_runs/vorticity_ny16"),
     "MMS_straight_slab_8_32_4_True.fci.grid.nc", False,
     Normalization.from_reference_quantities(Tnorm=5.0, Nnorm=1e18, Bnorm=1.0)),
    ("curved (36x8x128)", Path("tests/validation_runs/vorticity_curved"),
     "W7X_smooth_fci_example_1.fci.grid.nc", True,
     Normalization.from_reference_quantities(Tnorm=20.0, Nnorm=5e18, Bnorm=2.5)),
]

N_REPEAT = 20


def log(msg):
    print(msg, flush=True)


log(f"JAX devices: {jax.devices()}")

for label, run_dir, grid_name, toroidal_y, norm in CASES:
    grid_file = run_dir / grid_name
    dmp_file = run_dir / "data" / "BOUT.dmp.0.nc"
    raw_grid = load_raw_grid(grid_file)
    geometry = normalize_geometry(build_geometry(raw_grid, toroidal_y=toroidal_y), norm)
    Vort = get_field(dmp_file, "Vort", t_index=1)
    Ph = get_field(dmp_file, "Ph+", t_index=1)
    Pe = get_field(dmp_file, "Pe", t_index=1)
    pih = pi_hat([(Ph, Z_H, AA_H), (Pe, Z_E, AA_E)], 1.0)

    log(f"=== {label}: nx={raw_grid.nx} ny={raw_grid.ny} nz={raw_grid.nz} mxg={raw_grid.mxg} ===")

    C = 1.0 / geometry.Bxy**2
    t0 = time.time()
    coeffs = build_laplacian_coeffs(geometry, C, all_terms=True, nonuniform=True)
    factorization = factorize_laplacian_per_plane(coeffs, geometry)
    jax.block_until_ready(factorization.inverse)
    t1 = time.time()
    log(f"  dense: one-time factorize = {t1 - t0:.4f}s")

    solve_dense_jit = jax.jit(
        lambda Vort, pih: solve_phi(Vort, pih, geometry, 1.0, factorization=factorization)
    )
    jax.block_until_ready(solve_dense_jit(Vort, pih))  # compile
    t0 = time.time()
    for _ in range(N_REPEAT):
        phi = solve_dense_jit(Vort, pih)
    jax.block_until_ready(phi)
    t1 = time.time()
    dense_per_call = (t1 - t0) / N_REPEAT
    log(f"  dense: per-call solve (jitted, warm, after factorization) = {dense_per_call * 1000:.4f}ms")

    solve_var_jit = jax.jit(
        lambda Vort, pih: solve_phi(
            Vort, pih, geometry, 1.0, method="variational", tol=1e-10, atol=1e-14, maxiter=2000,
        )
    )
    t0 = time.time()
    jax.block_until_ready(solve_var_jit(Vort, pih))  # first call: compile + solve
    t1 = time.time()
    log(f"  variational: first call (compile+solve) = {t1 - t0:.4f}s")

    t0 = time.time()
    for _ in range(N_REPEAT):
        phi_v = solve_var_jit(Vort, pih)
    jax.block_until_ready(phi_v)
    t1 = time.time()
    var_per_call = (t1 - t0) / N_REPEAT
    log(f"  variational: per-call solve (jitted, warm) = {var_per_call * 1000:.4f}ms")

    log(f"  warm per-call speedup (dense/variational): {dense_per_call / var_per_call:.3f}x")
    log("")

log("done")
