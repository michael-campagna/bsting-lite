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

import dataclasses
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


def _diagonal(coeffs: LaplacianCoeffs, geometry: Geometry) -> jnp.ndarray:
    """The diagonal of ``apply_laplacian``'s operator, read directly off its
    own formula: ``-2*(C_d2f_dx2 + C_d2f_dz2)`` at interior rows, ``1`` at
    the 4 boundary rows (``left_value``/``left_copy``/``right_value``/
    ``right_copy`` each have a bare ``+x`` or ``-x`` term). Used only for a
    Jacobi (diagonal) preconditioner -- see ``solve_laplacian``'s note on
    why this is needed at all on a real (non-flat-MMS-test) curved grid."""
    dx, dz = geometry.dx, geometry.dz
    C_d2f_dx2 = coeffs.coef1 / dx**2
    C_d2f_dz2 = coeffs.coef2 / dz**2
    interior = -2.0 * (C_d2f_dx2 + C_d2f_dz2)

    mxg = geometry.mxg
    nx = interior.shape[0]
    ix = jnp.arange(nx)[:, None, None]
    is_boundary_row = (ix == mxg - 1) | (ix == mxg - 2) | (ix == nx - mxg) | (ix == nx - mxg + 1)
    return jnp.where(is_boundary_row, 1.0, interior)


def solve_laplacian(
    b: jnp.ndarray,
    coeffs: LaplacianCoeffs,
    geometry: Geometry,
    x0: jnp.ndarray | None = None,
    tol: float = 1e-10,
    atol: float = 1e-14,
    restart: int = 20,
    maxiter: int | None = None,
    precondition: bool = True,
) -> jnp.ndarray:
    """Solves ``apply_laplacian(x, coeffs, geometry) == b`` for ``x``.
    ``b`` must already be 0 at the 4 boundary-row x-indices (see
    ``apply_laplacian``) -- the real source term only belongs at interior
    points.

    ``precondition`` (default on): applies a simple Jacobi (diagonal)
    preconditioner. Helps, but is NOT sufficient by itself on a real
    curved grid ~36x larger than any flat MMS test grid used until
    2026-07-06 (fci-example-1's W7-X grid) -- confirmed empirically: even
    with this preconditioner, this function's single, monolithic
    (nx*ny*nz)-sized GMRES call didn't converge within many minutes.
    ``solve_laplacian_per_plane`` below is the fix that actually works in
    practice on that grid -- see its own docstring for why. This function
    is kept as the direct, single-call primitive (still correct, still
    what every flat-grid test uses) and as the per-plane solver's own
    building block.
    """
    if x0 is None:
        x0 = jnp.zeros_like(b)
    matvec = lambda x: apply_laplacian(x, coeffs, geometry)
    M = None
    if precondition:
        diag = _diagonal(coeffs, geometry)
        M = lambda r: r / diag
    solution, _ = jax.scipy.sparse.linalg.gmres(
        matvec, b, x0=x0, tol=tol, atol=atol, restart=restart, maxiter=maxiter, M=M,
    )
    return solution


@dataclass(frozen=True)
class LaplacianFactorization:
    """A precomputed, per-y-plane dense inverse of ``apply_laplacian``'s
    operator -- see ``factorize_laplacian_per_plane``'s docstring for why
    this exists at all. ``inverse`` has shape ``(ny, nx*nz, nx*nz)``."""

    inverse: jnp.ndarray
    nx: int
    nz: int


def factorize_laplacian_per_plane(coeffs: LaplacianCoeffs, geometry: Geometry) -> LaplacianFactorization:
    """Precomputes a dense inverse of ``apply_laplacian``'s operator, one
    per y-plane (this operator has no y-coupling -- see module docstring).

    Why this exists: ``coeffs``/``geometry`` -- and therefore the operator
    itself -- never change during a run (``coeffs`` is built once from
    static geometry in ``physics/vorticity.py::solve_phi``; only the
    right-hand side, from the evolving ``Vort``, changes each call). Every
    iterative solve (``solve_laplacian``/``solve_laplacian_per_plane``)
    therefore re-solves the *same* linear system from scratch on every
    single ``rhs()`` call -- wasted work, and (per PARITY.md's 2026-07-06
    entry) the dominant cost on a real curved grid, where unpreconditioned
    GMRES took 30-45+ minutes per call. Factoring once and reusing the
    factorization turns every later solve into a single batched matmul
    (``apply_laplacian_factorization``) -- no Krylov iteration at all.

    Dense (not sparse-LU) because this operator's discretization (see
    ``build_laplacian_coeffs``'s docstring) is genuinely non-normal, not
    just mildly asymmetric -- confirmed empirically on the real curved
    fci-example-1 grid: relative asymmetry ~1.8x the operator's own scale,
    eigenvalues dominated by a large imaginary component (~1900) versus a
    much smaller real part (~13), i.e. the odd-derivative
    "advection-like" ``(1/C)*Grad_perp(C)*Grad_perp(x)`` term genuinely
    dominates this discretization's spectrum. A from-scratch sparse
    direct solver (or the conservative/self-adjoint reformulation that
    would make this SPD and CG-solvable) isn't worth building given a
    dense inverse per plane is already fast in practice: ~2.5s on a
    single CPU core for a 4608x4608 plane (this project's largest grid so
    far), one-time cost, batched over all y-planes in a single
    ``jnp.linalg.inv`` call (natively batches over leading axes on both
    CPU and GPU -- lowers to cuSOLVER's batched ``getrf``/``getri`` on
    GPU, exactly the kind of batched dense linear algebra a GPU is built
    for). Revisit only if a much larger grid makes ``O((nx*nz)^2)`` dense
    storage per plane impractical (see the project plan's M4 GPU-
    performance milestone) -- every grid used so far is comfortably
    within reach (~170MB/plane at this grid's size, in float64).

    The dense operator itself is assembled by applying ``apply_laplacian``
    to a batch of one-hot basis vectors via ``jax.vmap`` (not a Python
    loop over basis vectors -- confirmed much faster: a naive per-vector
    Python loop took ~8s for one plane in early testing, dominated by
    per-call dispatch overhead, not the actual arithmetic).
    """
    nx, ny, nz = coeffs.coef1.shape
    n = nx * nz
    basis = jnp.eye(n, dtype=coeffs.coef1.dtype).reshape(n, nx, 1, nz)

    matrices = []
    for y in range(ny):
        coeffs_y = LaplacianCoeffs(
            coef1=coeffs.coef1[:, y : y + 1, :], coef2=coeffs.coef2[:, y : y + 1, :],
            coef3=coeffs.coef3[:, y : y + 1, :], coef4=coeffs.coef4[:, y : y + 1, :],
            coef5=coeffs.coef5[:, y : y + 1, :],
        )
        geometry_y = dataclasses.replace(
            geometry, dx=geometry.dx[:, y : y + 1, :], dz=geometry.dz[:, y : y + 1, :],
        )
        # apply_laplacian(e_j) = A @ e_j = column j of A, so vmapping over
        # the basis and stacking gives A^T (row j of the stack is column j
        # of A) -- transpose to recover A itself.
        columns = jax.vmap(lambda e: apply_laplacian(e, coeffs_y, geometry_y).reshape(-1))(basis)
        matrices.append(columns.T)

    stacked = jnp.stack(matrices, axis=0)  # (ny, n, n)
    inverse = jnp.linalg.inv(stacked)
    return LaplacianFactorization(inverse=inverse, nx=nx, nz=nz)


def apply_laplacian_factorization(b: jnp.ndarray, factorization: LaplacianFactorization) -> jnp.ndarray:
    """Solves ``apply_laplacian(x, coeffs, geometry) == b`` for ``x`` using
    a precomputed ``LaplacianFactorization`` -- a single batched matmul,
    no iterative solve. ``b`` must already be 0 at the 4 boundary-row
    x-indices, same convention as ``solve_laplacian``."""
    nx, nz = factorization.nx, factorization.nz
    ny = b.shape[1]
    b_flat = jnp.moveaxis(b, 1, 0).reshape(ny, nx * nz)
    x_flat = jnp.einsum("yij,yj->yi", factorization.inverse, b_flat)
    return jnp.moveaxis(x_flat.reshape(ny, nx, nz), 0, 1)


def solve_laplacian_per_plane(
    b: jnp.ndarray,
    coeffs: LaplacianCoeffs,
    geometry: Geometry,
    x0: jnp.ndarray | None = None,
    tol: float = 1e-10,
    atol: float = 1e-14,
    restart: int = 20,
    maxiter: int | None = None,
    precondition: bool = True,
) -> jnp.ndarray:
    """Same equation as ``solve_laplacian``, but solves each of the ``ny``
    independent 2D (x,z) systems separately instead of one big block-
    diagonal (nx*ny*nz)-sized GMRES problem -- this operator has no
    y-coupling at all (see module docstring), so this is an exact
    decomposition, not an approximation; the two give identical answers up
    to ordinary GMRES convergence-tolerance noise.

    Found necessary in practice, exactly matching what the project plan
    anticipated ("assemble matrix-free per-y-plane stencil, vmap the GMRES
    solve over y... revisit [the simpler single-call approach] only if
    convergence in practice needs per-plane tuning"): on the real curved
    fci-example-1 W7-X grid (8 y-planes, 36x more unknowns per plane than
    any flat MMS test grid used until 2026-07-06), the monolithic solve
    with Jacobi preconditioning still didn't converge within many minutes
    -- GMRES's restart budget has to cover a Krylov subspace scaled to the
    *whole* problem, not the much smaller (and better-conditioned, since
    Jacobi is now exact-diagonal-per-block) individual block. Solving each
    plane on its own with the *same* restart/tol lets each block's own
    Krylov subspace actually resolve it. A plain Python loop over ``ny``
    (not ``jax.vmap``) since ``ny`` is small in every grid used so far and
    ``Geometry``/``LaplacianCoeffs`` aren't registered JAX pytrees --
    revisit with a real vmap if a much larger ``ny`` ever makes the
    unrolled loop itself a bottleneck (see the project plan's M4 GPU-
    performance milestone).
    """
    ny = b.shape[1]
    planes = []
    for y in range(ny):
        b_y = b[:, y : y + 1, :]
        coeffs_y = LaplacianCoeffs(
            coef1=coeffs.coef1[:, y : y + 1, :],
            coef2=coeffs.coef2[:, y : y + 1, :],
            coef3=coeffs.coef3[:, y : y + 1, :],
            coef4=coeffs.coef4[:, y : y + 1, :],
            coef5=coeffs.coef5[:, y : y + 1, :],
        )
        geometry_y = dataclasses.replace(
            geometry, dx=geometry.dx[:, y : y + 1, :], dz=geometry.dz[:, y : y + 1, :],
        )
        x0_y = None if x0 is None else x0[:, y : y + 1, :]
        planes.append(
            solve_laplacian(
                b_y, coeffs_y, geometry_y, x0=x0_y,
                tol=tol, atol=atol, restart=restart, maxiter=maxiter, precondition=precondition,
            )
        )
    return jnp.concatenate(planes, axis=1)
