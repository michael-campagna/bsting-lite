"""One-off benchmark script for task #63: measures warm-starting's
effect on each CG-based Laplacian-solve method (Jacobi-CG task #56,
multigrid-CG task #60, Chebyshev-CG task #62) -- "dense"/"banded" are
direct solves and don't use x0 at all, so they're not included here.

Simulates a realistic "nearby" right-hand side the way successive
rhs()/Newton/GMRES evaluations would actually produce one -- Vort
perturbed by a small relative amount -- and compares solving for the
perturbed Vort starting from x0=0 (cold) against x0=phi solved for the
*original*, unperturbed Vort (warm), for each method. Uses a custom
counting-CG (matching jax.scipy.sparse.linalg.cg's own algorithm) since
jax's own cg doesn't report iteration count, to separate "warm-starting
reduced iteration count" from "warm-starting reduced wall time" (should
track each other, but worth confirming both).
"""

import time
from pathlib import Path

import jax
import jax.numpy as jnp

from bsting_lite.config.normalization import Normalization
from bsting_lite.grid.geometry import build_geometry, normalize_geometry
from bsting_lite.grid.gridfile import load_raw_grid
from bsting_lite.io.hermes3_dump import get_field
from bsting_lite.operators.laplacian import (
    build_chebyshev_preconditioner,
    build_multigrid_preconditioner,
    build_variational_diagonal,
    dirichlet_x_boundary_mask,
    energy_functional,
)

PERTURBATION_REL = 1e-4  # assumed scale of Vort change between nearby Newton/GMRES evaluations


def cg_with_count(matvec, b, x0, tol, atol, maxiter, M=None):
    if M is None:
        M = lambda x: x
    bs = jnp.vdot(b, b).real
    atol2 = jnp.maximum(atol**2, tol**2 * bs)

    def cond_fn(carry):
        x, r, gamma, p, k = carry
        rs = jnp.vdot(r, r).real
        return (rs > atol2) & (k < maxiter)

    def body_fn(carry):
        x, r, gamma, p, k = carry
        Ap = matvec(p)
        alpha = gamma / jnp.vdot(p, Ap).real
        x_ = x + alpha * p
        r_ = r - alpha * Ap
        z_ = M(r_)
        gamma_ = jnp.vdot(r_, z_).real
        beta_ = gamma_ / gamma
        p_ = z_ + beta_ * p
        return x_, r_, gamma_, p_, k + 1

    r0 = b - matvec(x0)
    z0 = M(r0)
    gamma0 = jnp.vdot(r0, z0).real
    p0 = z0
    x_final, r_final, gamma_final, p_final, k_final = jax.lax.while_loop(
        cond_fn, body_fn, (x0, r0, gamma0, p0, 0)
    )
    resid = jnp.sqrt(jnp.vdot(r_final, r_final).real)
    rel_resid = resid / jnp.sqrt(jnp.maximum(bs, 1e-300))
    return x_final, k_final, rel_resid


CASES = [
    ("flat_ny16 (8x32x4)", Path("tests/validation_runs/vorticity_ny16"),
     "MMS_straight_slab_8_32_4_True.fci.grid.nc", False,
     Normalization.from_reference_quantities(Tnorm=5.0, Nnorm=1e18, Bnorm=1.0)),
    ("curved (36x8x128)", Path("tests/validation_runs/vorticity_curved"),
     "W7X_smooth_fci_example_1.fci.grid.nc", True,
     Normalization.from_reference_quantities(Tnorm=20.0, Nnorm=5e18, Bnorm=2.5)),
]


def log(msg):
    print(msg, flush=True)


log(f"JAX devices: {jax.devices()}")
log(f"Perturbation scale: {PERTURBATION_REL:.0e} relative (assumed nearby-Newton/GMRES-evaluation scale)")

for label, run_dir, grid_name, toroidal_y, norm in CASES:
    grid_file = run_dir / grid_name
    dmp_file = run_dir / "data" / "BOUT.dmp.0.nc"
    raw_grid = load_raw_grid(grid_file)
    geometry = normalize_geometry(build_geometry(raw_grid, toroidal_y=toroidal_y), norm)
    Vort = jnp.asarray(get_field(dmp_file, "Vort", t_index=1))
    C = 1.0 / geometry.Bxy**2
    nx = Vort.shape[0]

    log(f"\n=== {label}: nx={raw_grid.nx} ny={raw_grid.ny} nz={raw_grid.nz} mxg={raw_grid.mxg} ===")

    is_dirichlet = jnp.broadcast_to(dirichlet_x_boundary_mask(nx, geometry.mxg), Vort.shape)
    key = jax.random.PRNGKey(0)
    noise = jax.random.normal(key, Vort.shape)
    Vort_perturbed = Vort + PERTURBATION_REL * jnp.max(jnp.abs(Vort)) * noise

    def build_matvec_b(Vort_field):
        grad_H = jax.grad(lambda v: energy_functional(v, C, Vort_field, geometry, is_dirichlet, 0.0))
        zeros = jnp.zeros_like(Vort_field)
        c = grad_H(zeros)
        return (lambda v: grad_H(v) - c), -c

    matvec_orig, b_orig = build_matvec_b(Vort)
    matvec_pert, b_pert = build_matvec_b(Vort_perturbed)

    # solve the "original" Vort once (warm-start source)
    diag = build_variational_diagonal(C, geometry, Vort.shape)
    safe_diag = jnp.where(is_dirichlet, 1.0, diag)
    M_jacobi = lambda r: jnp.where(is_dirichlet, 0.0, r / safe_diag)
    zeros = jnp.zeros_like(Vort)
    solve_orig_jit = jax.jit(
        lambda: cg_with_count(matvec_orig, b_orig, zeros, 1e-8, 1e-12, 20000, M=M_jacobi)
    )
    phi_orig, k_orig, r_orig = solve_orig_jit()
    jax.block_until_ready(phi_orig)
    log(f"  (warm-start source solve: {int(k_orig)} iters, rel_resid={float(r_orig):.2e})")

    preconditioners = {
        "Jacobi": M_jacobi,
        "multigrid": build_multigrid_preconditioner(C, geometry, Vort.shape, max_level=1, n_smooth=2),
        "chebyshev": build_chebyshev_preconditioner(C, geometry, Vort.shape, degree=20),
    }

    N_REPEAT = 10
    for name, M in preconditioners.items():
        maxiter = 20000 if name != "multigrid" else 8000  # matches task #61's own multigrid maxiter

        solve_jit = jax.jit(
            lambda x0, mv=matvec_pert, bb=b_pert, MM=M, mi=maxiter: cg_with_count(
                mv, bb, x0, 1e-8, 1e-12, mi, M=MM
            )
        )

        x_cold, k_cold, r_cold = solve_jit(zeros)
        jax.block_until_ready((x_cold, k_cold, r_cold))  # compile
        t0 = time.time()
        for _ in range(N_REPEAT):
            x_cold, k_cold, r_cold = solve_jit(zeros)
        jax.block_until_ready((x_cold, k_cold, r_cold))
        cold_time = (time.time() - t0) / N_REPEAT

        x_warm, k_warm, r_warm = solve_jit(phi_orig)
        jax.block_until_ready((x_warm, k_warm, r_warm))  # compile
        t0 = time.time()
        for _ in range(N_REPEAT):
            x_warm, k_warm, r_warm = solve_jit(phi_orig)
        jax.block_until_ready((x_warm, k_warm, r_warm))
        warm_time = (time.time() - t0) / N_REPEAT

        log(
            f"  {name}: cold={int(k_cold)} iters/{cold_time*1000:.3f}ms (rel_resid={float(r_cold):.2e}), "
            f"warm={int(k_warm)} iters/{warm_time*1000:.3f}ms (rel_resid={float(r_warm):.2e}), "
            f"speedup={cold_time/warm_time:.3f}x"
        )

log("\ndone")
