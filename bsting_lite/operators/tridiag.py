"""Batched tridiagonal (Thomas algorithm) solve along the y axis.

Task #197-#199 follow-up: the edge-band Spitzer-Harm thermal runaway
investigation found parallel (y-direction) resolution matters *more* than
radial resolution for this instability's numerical severity, and that the
existing diagonal (Jacobi) preconditioner (``physics.rhs.
build_thermal_conduction_diagonal``, task #187) -- which discards all
y-neighbor coupling -- is exactly the kind of preconditioner known to be
weak for a diffusive/parabolic operator, since the operator's stiffness
comes from that coupling, not from the diagonal magnitude alone.

Real hermes-3 has an analogous mechanism (``InvertParDiv``, used by
``evolve_pressure.cxx::precon()``) that solves the linearized parallel-
conduction operator via a per-flux-surface cyclic tridiagonal solve along
y -- but its only implementation (``InvertParDivCR``) is guarded by
``#if not BOUT_USE_METRIC_3D`` (confirmed directly from source) and is
therefore never compiled for FCI/stellarator (3D-metric) grids -- real
hermes-3 has no working non-diagonal preconditioner for this project's own
use case at all, and no FCI/stellarator example ever sets
``enable_precon``. This module is therefore a bsting_lite-only mechanism
(same spirit as ``pressure_floor_relax_rate`` or the existing diagonal
estimator -- not a physics term, a numerical stabilizer), not a port.

Approximation made here (deliberately, same tradeoff every FCI-aware
preconditioner in the literature makes): FCI's ``yup``/``ydown`` are a
16-tap Hermite-spline gather across a 4x4 patch in (x,z) at the
neighboring y-plane, not a single-neighbor coupling -- exactly resolving
that spread in a preconditioner is possible but expensive. Instead this
treats the same-(x,z)-index point at y+-1 as the coupling target (ignoring
the spline's spatial spread for preconditioning purposes only -- the
actual RHS/Jacobian-vector product GMRES uses is untouched and remains
exact). A preconditioner only needs to be *directionally* useful, not
exact; capturing the dominant (y) coupling direction structurally, even
approximately, is expected to help far more than a pure diagonal estimate
that captures none of it.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp


def _thomas_solve_1d(a: jnp.ndarray, b: jnp.ndarray, c: jnp.ndarray, d: jnp.ndarray) -> jnp.ndarray:
    """Solve one tridiagonal system ``a[i]*x[i-1] + b[i]*x[i] + c[i]*x[i+1] = d[i]``.

    ``a[0]`` and ``c[-1]`` must be zero (no wraparound -- open, not cyclic,
    matching this project's use: the field-line boundary is handled by
    zeroing the coupling coefficient there, the same convention
    ``div_par_k_grad_par_mod``'s own ``has_bndry_yup``/``has_bndry_ydown``
    already use). Standard Thomas algorithm: forward elimination then back
    substitution, each a ``jax.lax.scan`` so this stays a plain traced
    function (no Python-level loop over ``ny``).
    """

    def forward_step(carry, elems):
        cp_prev, dp_prev = carry
        a_i, b_i, c_i, d_i = elems
        denom = b_i - a_i * cp_prev
        cp_i = c_i / denom
        dp_i = (d_i - a_i * dp_prev) / denom
        return (cp_i, dp_i), (cp_i, dp_i)

    init_carry = (jnp.zeros((), dtype=d.dtype), jnp.zeros((), dtype=d.dtype))
    _, (cp, dp) = jax.lax.scan(forward_step, init_carry, (a, b, c, d))

    def backward_step(x_next, elems):
        cp_i, dp_i = elems
        x_i = dp_i - cp_i * x_next
        return x_i, x_i

    _, x = jax.lax.scan(backward_step, jnp.zeros((), dtype=d.dtype), (cp, dp), reverse=True)
    return x


_solve_over_z = jax.vmap(_thomas_solve_1d, in_axes=(1, 1, 1, 1), out_axes=1)
_solve_batched = jax.vmap(_solve_over_z, in_axes=(0, 0, 0, 0), out_axes=0)


def thomas_solve_along_y(a: jnp.ndarray, b: jnp.ndarray, c: jnp.ndarray, d: jnp.ndarray) -> jnp.ndarray:
    """Batched tridiagonal solve along axis 1 (y) of ``(nx, ny, nz)`` arrays.

    ``a``/``b``/``c``/``d`` all share that shape; ``a[:, 0, :]`` and
    ``c[:, -1, :]`` must be zero (see ``_thomas_solve_1d``).
    """
    return _solve_batched(a, b, c, d)
