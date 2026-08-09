"""Pseudo-time relaxation method for the electrostatic potential, ported
from hermes-3's ``relax_potential.cxx`` (task #71) -- a genuine alternative
to ``physics/vorticity.py::solve_phi``'s direct Laplacian invert, not
another discretization of the same instantaneous solve.

Motivation (found while investigating why even the fastest per-call
Laplacian solve, task #65's standalone Chebyshev, didn't fix the diffrax
integrator hang on a large grid): the hang isn't really about solve
*speed*, it's about solve *count* -- every solve-based method pays its
cost on every one of the many nested Newton/GMRES/Kvaerno5-stage/adaptive-
step evaluations diffrax's implicit integrator needs (``lineax.GMRES``
differentiates the *entire* ``rhs`` via ``jax.jvp`` on every Krylov
iteration -- see ``integrate/diffrax_backend.py``'s own docstring). No
amount of per-solve speedup removes that multiplicative structure.

``relax_potential`` sidesteps it entirely: instead of solving
``Div_perp(C*Grad_perp(phi)) = Vort`` exactly (or approximately) every
``rhs()`` call, it makes a *rescaled* potential ``phi1 = lambda_2 * phi``
a genuinely time-integrated ``State`` field, driven by

    ddt(phi1) = lambda_1 * (Div_a_Grad_perp(C, phi) - Vort)

-- i.e. just the *residual* of that same equation, one matvec (via the
already-ported, already-validated ``operators/perpendicular.py::
div_a_grad_perp_fv`` finite-volume operator -- confirmed from source this
is the *same* operator real hermes-3's own ``(*dagp)(...)`` call uses
here, not a new discretization), no inner solve of any kind. ``phi``
relaxes toward the manifold where this residual is zero at a rate set by
``lambda_1``; ``lambda_2`` rescales for numerical conditioning of the
resulting stiff dynamics (real hermes-3 defaults: ``lambda_1=100.0``,
``lambda_2=10000.0``, documented ``lambda_2 > lambda_1``). Valid at
steady state, not for timescales shorter than the relaxation timescale
(``1/lambda_1``) -- exactly the tradeoff the header comment in hermes-3's
own ``relax_potential.hxx`` states.

Every ``ddt(Vort)`` term this method needs (diamagnetic, ExB advection,
parallel current) is *already* ported and validated in
``physics/vorticity.py`` -- this module only adds the one genuinely new
piece, the ``ddt(phi1)`` relaxation term itself.
"""

from __future__ import annotations

import jax.numpy as jnp

from bsting_lite.operators.perpendicular import div_a_grad_perp_fv
from bsting_lite.physics.boundary_x import XBoundaryCondition, apply_x_boundary

_NEUMANN_0 = XBoundaryCondition("neumann", 0.0)


def relax_potential_ddt_phi1(
    phi: jnp.ndarray,
    Vort: jnp.ndarray,
    C: jnp.ndarray,
    dagp_fv_factors: dict[str, jnp.ndarray],
    lambda_1: float,
    charges_AAs_Ps: list[tuple[float, float, jnp.ndarray]],
    Bsq: jnp.ndarray,
    dx: jnp.ndarray,
    mxg: int,
    diamagnetic_polarisation: bool = True,
) -> jnp.ndarray:
    """``ddt(phi1)`` (task #71) -- the one new equation this method adds.

    ``C`` is ``average_atomic_mass / Bxy**2`` (same convention as every
    other Laplacian method in this project -- see ``physics/vorticity.py::
    solve_phi``). ``charges_AAs_Ps`` is a list of ``(charge, AA,
    pressure)`` triples for every species with both charge and pressure
    set -- confirmed from source this real hermes-3 term includes
    electrons too (the C++ comment's own "should it?" aside notwithstanding
    -- ported faithfully, not "fixed").

    ``phi``'s x guard cells are set to Neumann(0) before use, matching
    real hermes-3's own ``phi1.applyBoundary("neumann")`` (called every
    ``transform()``, before anything reads ``phi1``/``phi``). Needed here,
    not just faithful-for-its-own-sake: unlike ``anomalous_diffusion_3d``'s
    N/T/V inputs (whose guard cells are reset by ``_apply_x_boundary_
    conditions`` every ``rhs()`` call before any physics term runs),
    ``phi`` is derived from ``phi1``, a genuinely *integrated* ``State``
    field with no such reset elsewhere.

    Separately, the *returned* ``ddt(phi1)`` is explicitly zeroed at the
    same guard rows before returning (same ``jnp.where(boundary_rows,
    0.0, ...)`` convention ``operators/laplacian.py`` already uses):
    ``div_a_grad_perp_fv``'s own outermost-guard-row geometric factors are
    exactly zero there (confirmed directly), so ``dagp(...)``'s output is
    *structurally* NaN at those two rows regardless of what ``phi``'s
    value is -- fixing the input alone doesn't fix this. Left unmasked,
    that NaN would flow into ``dstate``, and diffrax's own adaptive-step
    error-norm computation reduces over the *whole* state array (including
    guard cells) -- a single NaN there poisons every subsequent norm
    diffrax computes, which is exactly the kind of failure that looks like
    a hang (endless step-size shrinking chasing an undefined error
    estimate) rather than a clean crash."""
    phi = apply_x_boundary(phi, dx, mxg, _NEUMANN_0, _NEUMANN_0)

    fac_XX, fac_XZ = dagp_fv_factors["XX"], dagp_fv_factors["XZ"]
    fac_ZX, fac_ZZ = dagp_fv_factors["ZX"], dagp_fv_factors["ZZ"]
    volume = dagp_fv_factors["volume"]

    def dagp(a, f):
        return div_a_grad_perp_fv(a, f, fac_XX, fac_XZ, fac_ZX, fac_ZZ, volume, upwind=False)

    ddt_phi1 = lambda_1 * (dagp(C, phi) - Vort)

    if diamagnetic_polarisation:
        for charge, AA, P in charges_AAs_Ps:
            if charge == 0.0:
                continue
            ddt_phi1 = ddt_phi1 + lambda_1 * dagp(AA / Bsq, P)

    nx = phi.shape[0]
    ix = jnp.arange(nx)[:, None, None]
    boundary_rows = (ix == mxg - 1) | (ix == mxg - 2) | (ix == nx - mxg) | (ix == nx - mxg + 1)
    ddt_phi1 = jnp.where(boundary_rows, 0.0, ddt_phi1)

    return ddt_phi1
