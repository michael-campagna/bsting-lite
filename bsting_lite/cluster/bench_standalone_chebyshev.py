"""One-off benchmark for task #65: standalone (CG-free) Chebyshev
semi-iteration (`solve_laplacian_variational_chebyshev`) vs Jacobi-CG
(task #56) and Chebyshev-preconditioned CG (task #62) -- tests whether
removing CG's own per-iteration vdot-based global reductions (paid on
every outer iteration regardless of which preconditioner is used) is
actually a net win on a single A100, given standalone Chebyshev pays a
real cost in return: no adaptive/residual-driven stopping, so `degree`
must be chosen generously up front from the *exact* condition number
(classical Chebyshev semi-iteration error bound), not tuned by
convergence like CG is.

Also tests whether warm-starting (task #63's finding) lets a *smaller*
degree reach the same accuracy, since the recurrence's error contracts
multiplicatively from x0's own starting error.
"""

import math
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
    build_variational_diagonal,
    compute_laplacian_eigenvalue_bounds,
    dirichlet_x_boundary_mask,
    energy_functional,
    solve_laplacian_variational_chebyshev,
)

PERTURBATION_REL = 1e-4
TARGET_TOL = 1e-8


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


def required_chebyshev_degree(lambda_min, lambda_max, tol):
    """Classical Chebyshev semi-iteration error bound: ||e_k|| <=
    2*rho^k/(1+rho^(2k)) * ||e_0||, rho = (sqrt(kappa)-1)/(sqrt(kappa)+1).
    Solve for the smallest k with 2*rho^k <= tol (a slightly conservative
    but standard estimate, ignoring the 1/(1+rho^(2k)) <= 1 factor)."""
    kappa = lambda_max / lambda_min
    sqrt_kappa = math.sqrt(kappa)
    rho = (sqrt_kappa - 1.0) / (sqrt_kappa + 1.0)
    if rho <= 0:
        return 1
    k = math.log(tol / 2.0) / math.log(rho)
    return max(int(math.ceil(k)), 1)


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
    zeros = jnp.zeros_like(Vort)

    t0 = time.time()
    lambda_min, lambda_max = compute_laplacian_eigenvalue_bounds(C, geometry, Vort.shape, is_dirichlet)
    eig_setup_time = time.time() - t0
    kappa = lambda_max / lambda_min
    degree_est = required_chebyshev_degree(lambda_min, lambda_max, TARGET_TOL)
    log(
        f"  lambda_min={lambda_min:.4g} lambda_max={lambda_max:.4g} kappa={kappa:.4g} "
        f"eig_setup={eig_setup_time:.2f}s -> theoretical degree for tol={TARGET_TOL:.0e}: {degree_est}"
    )

    # Reference solution (Jacobi-CG, tight tolerance) to check standalone Chebyshev's accuracy against.
    def build_matvec_b(Vort_field):
        grad_H = jax.grad(lambda v: energy_functional(v, C, Vort_field, geometry, is_dirichlet, 0.0))
        c = grad_H(zeros)
        return (lambda v: grad_H(v) - c), -c

    matvec_pert, b_pert = build_matvec_b(Vort_perturbed)
    matvec_orig, b_orig = build_matvec_b(Vort)

    diag = build_variational_diagonal(C, geometry, Vort.shape)
    safe_diag = jnp.where(is_dirichlet, 1.0, diag)
    M_jacobi = lambda r: jnp.where(is_dirichlet, 0.0, r / safe_diag)

    ref, _, ref_resid = jax.jit(
        lambda: cg_with_count(matvec_pert, b_pert, zeros, 1e-12, 1e-14, 20000, M=M_jacobi)
    )()
    jax.block_until_ready(ref)
    log(f"  (reference solve: rel_resid={float(ref_resid):.2e})")

    phi_orig, _, _ = jax.jit(
        lambda: cg_with_count(matvec_orig, b_orig, zeros, 1e-8, 1e-12, 20000, M=M_jacobi)
    )()
    jax.block_until_ready(phi_orig)

    N_REPEAT = 10

    log("  -- standalone Chebyshev: degree sweep (cold x0=0) --")
    for mult in (0.5, 1.0, 1.5, 2.0):
        degree = max(int(degree_est * mult), 1)
        solve_jit = jax.jit(
            lambda x0, d=degree: solve_laplacian_variational_chebyshev(
                Vort_perturbed, C, geometry, is_dirichlet, 0.0, x0=x0,
                degree=d, lambda_min=lambda_min, lambda_max=lambda_max,
            )
        )
        out = solve_jit(zeros)
        jax.block_until_ready(out)
        t0 = time.time()
        for _ in range(N_REPEAT):
            out = solve_jit(zeros)
        jax.block_until_ready(out)
        t1 = (time.time() - t0) / N_REPEAT
        rel_err = float(jnp.linalg.norm(out - ref) / jnp.linalg.norm(ref))
        log(f"    degree={degree} (x{mult}): {t1*1000:.3f}ms, rel_err_vs_ref={rel_err:.2e}")

    log("  -- standalone Chebyshev: same degree sweep, warm x0=phi_orig --")
    for mult in (0.5, 1.0, 1.5, 2.0):
        degree = max(int(degree_est * mult), 1)
        solve_jit = jax.jit(
            lambda x0, d=degree: solve_laplacian_variational_chebyshev(
                Vort_perturbed, C, geometry, is_dirichlet, 0.0, x0=x0,
                degree=d, lambda_min=lambda_min, lambda_max=lambda_max,
            )
        )
        out = solve_jit(phi_orig)
        jax.block_until_ready(out)
        t0 = time.time()
        for _ in range(N_REPEAT):
            out = solve_jit(phi_orig)
        jax.block_until_ready(out)
        t1 = (time.time() - t0) / N_REPEAT
        rel_err = float(jnp.linalg.norm(out - ref) / jnp.linalg.norm(ref))
        log(f"    degree={degree} (x{mult}): {t1*1000:.3f}ms, rel_err_vs_ref={rel_err:.2e}")

    log("  -- comparison: Jacobi-CG and Chebyshev-preconditioned-CG (cold + warm) --")
    M_cheb_precond = build_chebyshev_preconditioner(C, geometry, Vort.shape, is_dirichlet, degree=20)
    for name, M in (("Jacobi-CG", M_jacobi), ("Chebyshev-preconditioned-CG", M_cheb_precond)):
        solve_jit = jax.jit(
            lambda x0, MM=M: cg_with_count(matvec_pert, b_pert, x0, 1e-8, 1e-12, 20000, M=MM)
        )
        for start_name, x0 in (("cold", zeros), ("warm", phi_orig)):
            out, k, rr = solve_jit(x0)
            jax.block_until_ready((out, k, rr))
            t0 = time.time()
            for _ in range(N_REPEAT):
                out, k, rr = solve_jit(x0)
            jax.block_until_ready((out, k, rr))
            t1 = (time.time() - t0) / N_REPEAT
            log(f"    {name} ({start_name}): {int(k)} iters, {t1*1000:.3f}ms, rel_resid={float(rr):.2e}")

log("\ndone")
