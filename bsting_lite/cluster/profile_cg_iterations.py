"""Diagnostic script (not a permanent module): measures how many CG
iterations solve_laplacian_variational's solve actually takes, and how
much time each iteration costs, at three grid sizes -- to determine
whether the dense-vs-variational speed gap (task #55/#58) is dominated by
iteration *count* (favoring a better preconditioner / sparse-factorization
approach) or per-iteration *cost* (favoring a hand-coded, non-autodiff
matvec). jax.scipy.sparse.linalg.cg doesn't report an iteration count
(its own docstring: "info: None -- placeholder... In the future, JAX will
report the number of iterations"), so this reimplements the identical
algorithm (standard preconditioned CG, matching jax's own
lax.custom_linear_solve-based cg) with an explicit iteration counter.
"""

import time
from pathlib import Path

import jax
import jax.numpy as jnp

from bsting_lite.config.normalization import Normalization
from bsting_lite.grid.geometry import Geometry, build_geometry, normalize_geometry
from bsting_lite.grid.gridfile import load_raw_grid
from bsting_lite.io.hermes3_dump import get_field
from bsting_lite.operators.laplacian import (
    build_variational_diagonal,
    dirichlet_x_boundary_mask,
    energy_functional,
)
from bsting_lite.physics.vorticity import pi_hat

AA_H, Z_H = 1.0, 1.0
AA_E, Z_E = 1.0 / 1836.0, -1.0


def cg_with_count(matvec, b, x0, tol, atol, maxiter, M=None):
    """Standard preconditioned CG, identical algorithm to
    jax.scipy.sparse.linalg.cg, but returns the iteration count actually
    taken instead of discarding it."""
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
    return x_final, k_final, resid


def profile_one(label, Vort, C, geometry, tol=1e-8, atol=1e-12, maxiter=5000):
    nx = Vort.shape[0]
    is_dirichlet = jnp.broadcast_to(dirichlet_x_boundary_mask(nx, geometry.mxg), Vort.shape)
    grad_H = jax.grad(
        lambda v: energy_functional(v, C, Vort, geometry, is_dirichlet, 0.0)
    )
    zeros = jnp.zeros_like(Vort)
    c = grad_H(zeros)
    matvec = lambda v: grad_H(v) - c
    b = -c

    print(f"--- {label} ({Vort.shape[0]}x{Vort.shape[1]}x{Vort.shape[2]}, "
          f"n_unknowns={Vort.size}) ---", flush=True)

    for precond_label, M in [("unpreconditioned", None), ("Jacobi-preconditioned", "jacobi")]:
        if M == "jacobi":
            diagonal = build_variational_diagonal(C, geometry, Vort.shape, is_dirichlet=is_dirichlet)
            safe_diag = jnp.where(is_dirichlet, 1.0, diagonal)
            M_fn = lambda r: jnp.where(is_dirichlet, 0.0, r / safe_diag)
        else:
            M_fn = None

        solve_jit = jax.jit(
            lambda b, x0: cg_with_count(matvec, b, x0, tol, atol, maxiter, M=M_fn)
        )
        # warm up / compile
        _, k0, r0 = solve_jit(b, zeros)
        jax.block_until_ready((k0, r0))

        t0 = time.time()
        x, k, resid = solve_jit(b, zeros)
        jax.block_until_ready((x, k, resid))
        t1 = time.time()

        k_int = int(k)
        per_iter_ms = (t1 - t0) / max(k_int, 1) * 1000
        print(
            f"  {precond_label}: {k_int} iterations, total {t1 - t0:.4f}s, "
            f"~{per_iter_ms:.4f}ms/iteration, final residual {float(resid):.3e} "
            f"(b norm {float(jnp.sqrt(jnp.vdot(b, b).real)):.3e})",
            flush=True,
        )


def main():
    print(f"JAX devices: {jax.devices()}", flush=True)

    # --- flat grid ---
    run_dir = Path("tests/validation_runs/vorticity_ny16")
    grid_file = run_dir / "MMS_straight_slab_8_32_4_True.fci.grid.nc"
    dmp_file = run_dir / "data" / "BOUT.dmp.0.nc"
    norm = Normalization.from_reference_quantities(Tnorm=5.0, Nnorm=1e18, Bnorm=1.0)
    raw_grid = load_raw_grid(grid_file)
    geometry = normalize_geometry(build_geometry(raw_grid, toroidal_y=False), norm)
    Vort = jnp.asarray(get_field(dmp_file, "Vort", t_index=1))
    C = 1.0 / geometry.Bxy**2
    profile_one("flat_ny16", Vort, C, geometry)

    # --- curved grid ---
    run_dir = Path("tests/validation_runs/vorticity_curved")
    grid_file = run_dir / "W7X_smooth_fci_example_1.fci.grid.nc"
    dmp_file = run_dir / "data" / "BOUT.dmp.0.nc"
    norm = Normalization.from_reference_quantities(Tnorm=20.0, Nnorm=5e18, Bnorm=2.5)
    raw_grid = load_raw_grid(grid_file)
    geometry = normalize_geometry(build_geometry(raw_grid, toroidal_y=True), norm)
    Vort = jnp.asarray(get_field(dmp_file, "Vort", t_index=1))
    C = 1.0 / geometry.Bxy**2
    profile_one("curved_w7x", Vort, C, geometry)

    # --- large eos grid (synthetic Vort -- no real dump for this grid) ---
    grid_file = Path("/home/mc9352/zoidberg/equilibria_and_shapes/eos_g2000/eos_fci_close_34_60_64.nc")
    norm = Normalization.from_reference_quantities(Tnorm=20.0, Nnorm=5e18, Bnorm=2.5)
    raw_grid = load_raw_grid(grid_file)
    geometry = normalize_geometry(build_geometry(raw_grid, toroidal_y=True), norm)
    nx, ny, nz = raw_grid.nx, raw_grid.ny, raw_grid.nz
    import numpy as np
    x = np.linspace(0.0, 1.0, nx)[:, None, None]
    y = np.linspace(0.0, 2 * np.pi, ny, endpoint=False)[None, :, None]
    z = np.linspace(0.0, 2 * np.pi, nz, endpoint=False)[None, None, :]
    Vort = jnp.asarray(0.01 * (0.5 * np.sin(2 * x) + 0.3 * np.cos(y) + 0.2 * np.sin(z)))
    C = 1.0 / geometry.Bxy**2
    profile_one("eos_large_ny60", Vort, C, geometry, maxiter=20000)

    print("DONE", flush=True)


if __name__ == "__main__":
    main()
