"""Profiling pass for task #66: where does Chebyshev's time actually go,
and is there room left to improve it? Three questions:

1. How much of a Chebyshev solve's wall time is "pure matvec" (the
   ``jax.grad(energy_functional)`` call, run ``degree`` times) vs other
   per-scan-step overhead (elementwise vector arithmetic, scalar-coefficient
   bookkeeping)?
2. Is float32 numerically viable for this operator at all? (Real risk,
   not just a speed hope: task #62's own module note found this operator's
   eigenvalue range is wide enough that even float64's naive recursive
   Chebyshev form was unstable -- float32 has ~9 fewer decimal digits.)
3. Does the *eigenvalue-bound setup cost* (one-time, but non-trivial --
   ~48s on the curved grid per PARITY.md) dominate anything at production
   scale, or is it genuinely a fire-and-forget one-time cost as assumed?
"""

import dataclasses
import time
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

from bsting_lite.config.normalization import Normalization
from bsting_lite.grid.geometry import build_geometry, normalize_geometry
from bsting_lite.grid.gridfile import load_raw_grid
from bsting_lite.io.hermes3_dump import get_field
from bsting_lite.operators.laplacian import (
    _chebyshev_apply,
    build_chebyshev_preconditioner,
    build_variational_diagonal,
    compute_laplacian_eigenvalue_bounds,
    dirichlet_x_boundary_mask,
    energy_functional,
)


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
    return x_final, k_final, resid


def cast_geometry_f32(geometry):
    updates = {}
    for f in dataclasses.fields(geometry):
        val = getattr(geometry, f.name)
        if isinstance(val, (np.ndarray, jnp.ndarray)) and np.issubdtype(np.asarray(val).dtype, np.floating):
            updates[f.name] = jnp.asarray(val, dtype=jnp.float32)
    return dataclasses.replace(geometry, **updates)


def log(msg):
    print(msg, flush=True)


log(f"JAX devices: {jax.devices()}")

CASES = [
    ("flat_ny16 (8x32x4)", Path("tests/validation_runs/vorticity_ny16"),
     "MMS_straight_slab_8_32_4_True.fci.grid.nc", False,
     Normalization.from_reference_quantities(Tnorm=5.0, Nnorm=1e18, Bnorm=1.0)),
    ("curved (36x8x128)", Path("tests/validation_runs/vorticity_curved"),
     "W7X_smooth_fci_example_1.fci.grid.nc", True,
     Normalization.from_reference_quantities(Tnorm=20.0, Nnorm=5e18, Bnorm=2.5)),
]

for label, run_dir, grid_name, toroidal_y, norm in CASES:
    grid_file = run_dir / grid_name
    dmp_file = run_dir / "data" / "BOUT.dmp.0.nc"
    raw_grid = load_raw_grid(grid_file)
    geometry = normalize_geometry(build_geometry(raw_grid, toroidal_y=toroidal_y), norm)
    Vort = jnp.asarray(get_field(dmp_file, "Vort", t_index=1))
    C = 1.0 / geometry.Bxy**2
    nx = Vort.shape[0]
    is_dirichlet = jnp.broadcast_to(dirichlet_x_boundary_mask(nx, geometry.mxg), Vort.shape)

    log(f"\n=== {label} ===")

    grad_H = jax.grad(lambda v: energy_functional(v, C, Vort, geometry, is_dirichlet, 0.0))
    zeros = jnp.zeros_like(Vort)
    matvec_jit = jax.jit(grad_H)
    out = matvec_jit(zeros)
    jax.block_until_ready(out)
    N = 200
    t0 = time.time()
    for _ in range(N):
        out = matvec_jit(out)
    jax.block_until_ready(out)
    matvec_time = (time.time() - t0) / N
    log(f"  single matvec (jitted, warm): {matvec_time*1000:.4f}ms")

    # Compare against degree=200 standalone Chebyshev scan (200 matvecs) to
    # see how much overhead the scan/coefficient bookkeeping adds beyond
    # "200 * one matvec".
    t0 = time.time()
    lambda_min, lambda_max = compute_laplacian_eigenvalue_bounds(C, geometry, Vort.shape, is_dirichlet)
    eig_time = time.time() - t0
    log(f"  eigenvalue-bound one-time setup: {eig_time:.2f}s (lambda_min={lambda_min:.4g}, lambda_max={lambda_max:.4g})")

    c = grad_H(zeros)
    matvec = lambda v: grad_H(v) - c
    b = -c
    degree = 200
    scan_jit = jax.jit(lambda: _chebyshev_apply(matvec, b, lambda_min, lambda_max, degree))
    out = scan_jit()
    jax.block_until_ready(out)
    t0 = time.time()
    for _ in range(20):
        out = scan_jit()
    jax.block_until_ready(out)
    scan_time = (time.time() - t0) / 20
    naive_estimate = degree * matvec_time
    log(
        f"  degree={degree} chebyshev scan: {scan_time*1000:.3f}ms actual vs "
        f"{naive_estimate*1000:.3f}ms naive (degree * single-matvec) -- "
        f"overhead factor {scan_time/naive_estimate:.2f}x"
    )

    # float32 viability check: build the SPD operator/diagonal/eigenvalue-
    # bounds in float32 (explicit dtype casts, independent of the global
    # BSTING_LITE_X64 switch -- JAX preserves explicit dtypes either way),
    # solve with a degree=20 Chebyshev-preconditioned CG, compare against
    # the float64 Jacobi-CG reference used elsewhere in this project.
    C_f32 = jnp.asarray(C, dtype=jnp.float32)
    Vort_f32 = jnp.asarray(Vort, dtype=jnp.float32)
    geometry_f32 = cast_geometry_f32(geometry)
    is_dirichlet_shape = Vort.shape

    diag64 = build_variational_diagonal(C, geometry, Vort.shape)
    safe_diag64 = jnp.where(is_dirichlet, 1.0, diag64)
    M_jacobi64 = lambda r: jnp.where(is_dirichlet, 0.0, r / safe_diag64)
    grad_H64 = jax.grad(lambda v: energy_functional(v, C, Vort, geometry, is_dirichlet, 0.0))
    c64 = grad_H64(zeros)
    matvec64 = lambda v: grad_H64(v) - c64
    ref64, _, _ = jax.jit(
        lambda: cg_with_count(matvec64, -c64, zeros, 1e-12, 1e-14, 20000, M=M_jacobi64)
    )()
    jax.block_until_ready(ref64)

    try:
        M_cheb_f32 = build_chebyshev_preconditioner(C_f32, geometry_f32, is_dirichlet_shape, degree=20)
        grad_H_f32 = jax.grad(
            lambda v: energy_functional(v, C_f32, Vort_f32, geometry_f32, is_dirichlet, jnp.float32(0.0))
        )
        zeros_f32 = jnp.zeros_like(Vort_f32)
        c_f32 = grad_H_f32(zeros_f32)
        matvec_f32 = lambda v: grad_H_f32(v) - c_f32
        out_f32, k_f32, r_f32 = jax.jit(
            lambda: cg_with_count(matvec_f32, -c_f32, zeros_f32, 1e-6, 1e-8, 20000, M=M_cheb_f32)
        )()
        jax.block_until_ready((out_f32, k_f32, r_f32))
        rel_err = float(jnp.linalg.norm(out_f32.astype(jnp.float64) - ref64) / jnp.linalg.norm(ref64))
        log(
            f"  float32 Chebyshev-preconditioned-CG: {int(k_f32)} iters, "
            f"internal abs_resid={float(r_f32):.2e}, rel_err_vs_float64_ref={rel_err:.2e}"
        )
    except Exception as exc:
        log(f"  float32 Chebyshev-preconditioned-CG FAILED: {exc!r}")

log("\ndone")
