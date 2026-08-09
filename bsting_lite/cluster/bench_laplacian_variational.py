"""One-off benchmark script for task #58/#61/#62: dense (factorized) vs
variational (Jacobi-preconditioned CG) vs banded Cholesky (task #59) vs
multigrid-preconditioned CG (task #60) vs Chebyshev-preconditioned CG
(task #62) Laplacian-invert timing at two grid resolutions, on real GPU
hardware (matching this project's own convention that performance
numbers come from real SLURM GPU runs, not CPU). Not a permanent module
-- run via bsting_lite/cluster/run_gpu.sbatch or srun, see PARITY.md's
task #55/#58/#59/#60/#61/#62 entries for the recorded results.
"""

import time

import jax

from bsting_lite.config.normalization import Normalization
from bsting_lite.grid.geometry import build_geometry, normalize_geometry
from bsting_lite.grid.gridfile import load_raw_grid
from bsting_lite.io.hermes3_dump import get_field
from bsting_lite.operators.laplacian import (
    build_chebyshev_preconditioner,
    build_laplacian_coeffs,
    build_multigrid_preconditioner,
    factorize_laplacian_per_plane,
    factorize_laplacian_variational_banded,
    solve_laplacian_variational,
)
from bsting_lite.physics.vorticity import pi_hat, solve_phi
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

    # --- banded Cholesky (task #59) ---
    t0 = time.time()
    banded_factorization = factorize_laplacian_variational_banded(C, geometry)
    jax.block_until_ready(banded_factorization.Lpacked)
    t1 = time.time()
    log(f"  banded: one-time factorize (bandwidth={banded_factorization.bandwidth}) = {t1 - t0:.4f}s")

    solve_banded_jit = jax.jit(
        lambda Vort, pih: solve_phi(
            Vort, pih, geometry, 1.0, method="banded", banded_factorization=banded_factorization,
        )
    )
    jax.block_until_ready(solve_banded_jit(Vort, pih))  # compile
    t0 = time.time()
    for _ in range(N_REPEAT):
        phi_b = solve_banded_jit(Vort, pih)
    jax.block_until_ready(phi_b)
    t1 = time.time()
    banded_per_call = (t1 - t0) / N_REPEAT
    log(f"  banded: per-call solve (jitted, warm, after factorization) = {banded_per_call * 1000:.4f}ms")
    log(f"  warm per-call speedup (dense/banded): {dense_per_call / banded_per_call:.3f}x")

    # --- multigrid-preconditioned CG (task #60) ---
    C_arr = 1.0 / geometry.Bxy**2
    t0 = time.time()
    mg_preconditioner = build_multigrid_preconditioner(C, geometry, Vort.shape, max_level=1, n_smooth=2)
    jax.block_until_ready(mg_preconditioner(pih))  # build + one warm-up apply, not timed as "solve"
    t1 = time.time()
    log(f"  multigrid: one-time hierarchy build (max_level=1) = {t1 - t0:.4f}s")

    solve_mg_jit = jax.jit(
        lambda Vort: solve_laplacian_variational(
            Vort, C_arr, geometry, tol=1e-8, atol=1e-12, maxiter=8000,
            precondition=False, preconditioner=mg_preconditioner,
        )
    )
    t0 = time.time()
    jax.block_until_ready(solve_mg_jit(Vort))  # compile + solve
    t1 = time.time()
    log(f"  multigrid: first call (compile+solve) = {t1 - t0:.4f}s")

    n_repeat_mg = 3  # multigrid is drastically slower than everything else -- see task #60/#61
    t0 = time.time()
    for _ in range(n_repeat_mg):
        phi_mg = solve_mg_jit(Vort)
    jax.block_until_ready(phi_mg)
    t1 = time.time()
    mg_per_call = (t1 - t0) / n_repeat_mg
    log(f"  multigrid: per-call solve (jitted, warm, n={n_repeat_mg}) = {mg_per_call * 1000:.4f}ms")
    log(f"  warm per-call speedup (dense/multigrid): {dense_per_call / mg_per_call:.3f}x")

    # --- Chebyshev-preconditioned CG (task #62) ---
    t0 = time.time()
    cheb_preconditioner = build_chebyshev_preconditioner(C, geometry, Vort.shape, degree=20)
    jax.block_until_ready(cheb_preconditioner(pih))
    t1 = time.time()
    log(f"  chebyshev: one-time eigenvalue-bounds build (degree=20) = {t1 - t0:.4f}s")

    solve_cheb_jit = jax.jit(
        lambda Vort: solve_laplacian_variational(
            Vort, C_arr, geometry, tol=1e-8, atol=1e-12, maxiter=2000,
            precondition=False, preconditioner=cheb_preconditioner,
        )
    )
    t0 = time.time()
    jax.block_until_ready(solve_cheb_jit(Vort))  # compile + solve
    t1 = time.time()
    log(f"  chebyshev: first call (compile+solve) = {t1 - t0:.4f}s")

    t0 = time.time()
    for _ in range(N_REPEAT):
        phi_cheb = solve_cheb_jit(Vort)
    jax.block_until_ready(phi_cheb)
    t1 = time.time()
    cheb_per_call = (t1 - t0) / N_REPEAT
    log(f"  chebyshev: per-call solve (jitted, warm) = {cheb_per_call * 1000:.4f}ms")
    log(f"  warm per-call speedup (dense/chebyshev): {dense_per_call / cheb_per_call:.3f}x")
    log("")

log("done")
