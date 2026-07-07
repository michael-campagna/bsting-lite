"""Perpendicular Laplacian inversion, ported from BOUT-dev's own
``invert/laplace`` machinery -- specifically the real-space (not spectral)
per-y-plane discretization used by ``LaplacePetsc``/``LaplacePetsc3dAmg``
(``Coeffs()`` in petsc_laplace.cxx / the matching block in petsc3damg.cxx),
which is what real hermes-3 FCI examples actually select
(``[vorticity:laplacian] type = petsc`` -- confirmed from
examples/fci/blob2d-te-ti and examples/stellarator/diffusion-flow-evolveT;
the *default* Laplacian type, "tri", is a z-FFT/tridiagonal solver that
throws "tridagMatrix does not yet work with 3D metric" on any real FCI
grid, confirmed empirically -- FCI's nonzero g13 breaks z-FFT
separability, exactly per the project plan's own note).

The general equation BOUT-dev's ``Laplacian`` class solves is documented in
invert_laplace.cxx:

    D*Laplace_perp(x) + (1/C1)*Grad_perp(C2)&middot;Grad_perp(x) + A*x = B

``physics/vorticity.py`` (not yet ported) only ever calls ``setCoefC``
(setting C1=C2=C simultaneously -- confirmed from petsc_laplace.hxx's own
``setCoefC``) and never ``setCoefA``/``setCoefD``, so this module only
implements the ``D=1, A=0`` case: ``Laplace_perp(x) + (1/C)*Grad_perp(C)
&middot;Grad_perp(x) = B``.

Confirmed from petsc_laplace.cxx's ``Coeffs()`` (with hermes-3's own
``all_terms=true`` default, and this project's own established g12=g23=0
FCI convention dropping every g12/g23-weighted term):

    coef1 = g11                                   (x second derivative)
    coef2 = g33                                   (z second derivative)
    coef3 = 2*g13                                 (x-z mixed derivative)
    coef4 = G1 + [nonuniform-dx correction] + g11*ddx_C + g13*ddz_C
    coef5 = G3 + g13*ddx_C + g33*ddz_C

where ``G1``/``G3`` are ``grid/geometry.py``'s own (already validated
against an analytic case) Christoffel-type correction terms, and
``ddx_C``/``ddz_C`` are 2nd-order central differences of ``C`` divided by
``C`` itself at that point -- ``ddx_C = (C[x+1]-C[x-1])/(2*dx*C[x])``. The
"nonuniform-dx correction" (``-0.5*(dx[x+1]-dx[x-1])/dx**2 * g11``) is
included for completeness but is exactly zero on every uniform-dx grid this
project has used so far.

Radial (x) boundary condition: with no ``inner_boundary_flags``/
``outer_boundary_flags`` set (0 -- confirmed the *default*, and what this
module targets first), BOUT-dev's Laplacian solvers use a plain
zero-Dirichlet condition at the cell face between the guard and first real
column, in the same "value at face, second guard column copies the first"
form as this project's own ``dirichlet_o2``
(physics/sheath_boundary_parallel.py) -- confirmed against real hermes-3
output, not assumed (see tests/parity/test_laplacian_vs_hermes3.py).
z has no boundary (periodic).

No y-coupling: every coefficient and boundary condition here is evaluated
independently at each y-plane (this operator never reads yup/ydown), so
solving is a batch of ``nx*nz``-sized independent 2D systems, one per
y-plane -- exactly the "assemble matrix-free per-y-plane stencil, vmap the
GMRES solve over y" design from the project plan. In practice this module
solves the whole (nx, ny, nz) problem in a single ``jax.scipy.sparse.linalg.
gmres`` call instead of an explicit per-plane vmap: since the operator has
no y-coupling, the assembled system is exactly block-diagonal in y, and a
single Krylov solve over the whole flattened problem converges to the same
per-block solutions correctly (just less optimally-tuned than per-block
restarts would be) -- simpler to implement, revisit with an explicit vmap
only if convergence in practice needs per-plane tuning.
"""

from __future__ import annotations

from dataclasses import dataclass

import jax
import jax.numpy as jnp

from bsting_rf.grid.geometry import Geometry
from bsting_rf.operators.perpendicular import _roll_z_down, _roll_z_up, _shift_x_down, _shift_x_up


@dataclass(frozen=True)
class LaplacianCoeffs:
    coef1: jnp.ndarray  # x second-derivative coefficient (g11)
    coef2: jnp.ndarray  # z second-derivative coefficient (g33)
    coef3: jnp.ndarray  # x-z mixed-derivative coefficient (2*g13)
    coef4: jnp.ndarray  # x first-derivative coefficient
    coef5: jnp.ndarray  # z first-derivative coefficient


def build_laplacian_coeffs(
    geometry: Geometry, C: jnp.ndarray, all_terms: bool = True, nonuniform: bool = True,
) -> LaplacianCoeffs:
    """``C`` is the same field passed to hermes-3's ``setCoefC`` (e.g.
    vorticity.py's ``average_atomic_mass / Bxy**2``)."""
    coef1 = geometry.g11
    coef2 = geometry.g33
    coef3 = 2.0 * geometry.g13

    coef4 = geometry.G1 if all_terms else jnp.zeros_like(geometry.G1)
    coef5 = geometry.G3 if all_terms else jnp.zeros_like(geometry.G3)

    if nonuniform:
        dx_xp, dx_xm = _shift_x_up(geometry.dx), _shift_x_down(geometry.dx)
        coef4 = coef4 - 0.5 * (dx_xp - dx_xm) / geometry.dx**2 * coef1

    C_xp, C_xm = _shift_x_up(C), _shift_x_down(C)
    C_zp, C_zm = _roll_z_up(C), _roll_z_down(C)
    ddx_C = (C_xp - C_xm) / (2.0 * geometry.dx * C)
    ddz_C = (C_zp - C_zm) / (2.0 * geometry.dz * C)
    coef4 = coef4 + geometry.g11 * ddx_C + geometry.g13 * ddz_C
    coef5 = coef5 + geometry.g13 * ddx_C + geometry.g33 * ddz_C

    return LaplacianCoeffs(coef1=coef1, coef2=coef2, coef3=coef3, coef4=coef4, coef5=coef5)


def apply_laplacian(
    x: jnp.ndarray, coeffs: LaplacianCoeffs, geometry: Geometry,
) -> jnp.ndarray:
    """``A @ x`` for the elliptic operator described in the module
    docstring, including the (zero-Dirichlet, default-flags) radial
    boundary rows -- so this is directly usable as a ``gmres`` matvec
    against a right-hand-side that is the real source term at interior
    points and exactly 0 at the 4 boundary-row indices (2 guard columns on
    each side, matching ``geometry.mxg``).
    """
    dx, dz = geometry.dx, geometry.dz
    x_xp, x_xm = _shift_x_up(x), _shift_x_down(x)
    x_zp, x_zm = _roll_z_up(x), _roll_z_down(x)
    x_xpzp, x_xpzm = _roll_z_up(x_xp), _roll_z_down(x_xp)
    x_xmzp, x_xmzm = _roll_z_up(x_xm), _roll_z_down(x_xm)

    C_df_dx = coeffs.coef4 / (2.0 * dx)
    C_df_dz = coeffs.coef5 / (2.0 * dz)
    C_d2f_dx2 = coeffs.coef1 / dx**2
    C_d2f_dz2 = coeffs.coef2 / dz**2
    C_d2f_dxdz = coeffs.coef3 / (4.0 * dx * dz)

    result = (
        -2.0 * (C_d2f_dx2 + C_d2f_dz2) * x
        + (C_df_dx + C_d2f_dx2) * x_xp
        + (-C_df_dx + C_d2f_dx2) * x_xm
        + (C_df_dz + C_d2f_dz2) * x_zp
        + (-C_df_dz + C_d2f_dz2) * x_zm
        + C_d2f_dxdz * (x_xpzp - x_xpzm - x_xmzp + x_xmzm)
    )

    mxg = geometry.mxg
    nx = x.shape[0]
    ix = jnp.arange(nx)[:, None, None]
    left_value = x + x_xp  # row mxg-1: x[mxg-1] + x[mxg] = 0
    left_copy = x - x_xp  # row mxg-2: x[mxg-2] - x[mxg-1] = 0
    right_value = x + x_xm  # row nx-mxg: x[nx-mxg] + x[nx-mxg-1] = 0
    right_copy = x - x_xm  # row nx-mxg+1: x[nx-mxg+1] - x[nx-mxg] = 0

    result = jnp.where(ix == mxg - 1, left_value, result)
    result = jnp.where(ix == mxg - 2, left_copy, result)
    result = jnp.where(ix == nx - mxg, right_value, result)
    result = jnp.where(ix == nx - mxg + 1, right_copy, result)
    return result


def solve_laplacian(
    b: jnp.ndarray,
    coeffs: LaplacianCoeffs,
    geometry: Geometry,
    x0: jnp.ndarray | None = None,
    tol: float = 1e-10,
    atol: float = 1e-14,
    restart: int = 20,
    maxiter: int | None = None,
) -> jnp.ndarray:
    """Solves ``apply_laplacian(x, coeffs, geometry) == b`` for ``x``.
    ``b`` must already be 0 at the 4 boundary-row x-indices (see
    ``apply_laplacian``) -- the real source term only belongs at interior
    points.
    """
    if x0 is None:
        x0 = jnp.zeros_like(b)
    matvec = lambda x: apply_laplacian(x, coeffs, geometry)
    solution, _ = jax.scipy.sparse.linalg.gmres(
        matvec, b, x0=x0, tol=tol, atol=atol, restart=restart, maxiter=maxiter,
    )
    return solution
