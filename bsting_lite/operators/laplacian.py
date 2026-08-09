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

**Swappable alternative -- energy-functional / matrix-free CG (added for
task #55)**: everything above (``apply_laplacian`` and its dense
per-plane factorization) is kept exactly as-is, unchanged, since real
hermes-3 validation depends on matching this specific discretization.
``energy_functional``/``solve_laplacian_variational`` below solve the
*same continuum equation* -- ``Div_perp(C*Grad_perp(x)) = Omega`` (the
conservative/self-adjoint form the module docstring above already
identifies as mathematically equivalent to BOUT-dev's expanded form) --
via a genuinely different route: build the discrete energy ``H(x) =
sum sqrt(g) dx dz [ (C/2) g^ij d_i(x) d_j(x) + Omega*x ]`` and find its
zero-gradient point with matrix-free CG (``jax.grad``/``jax.scipy.
sparse.linalg.cg``, no matrix ever assembled or factored). Since ``H`` is
exactly quadratic, its Hessian (the CG matvec) is symmetric *by
construction* -- unlike ``apply_laplacian``, which this docstring's own
analysis (see ``factorize_laplacian_per_plane``) shows is genuinely
non-normal. This means the two methods are different discretizations of
the same PDE: expected to agree to a few significant digits on a real
curved grid, not machine precision (see
tests/parity/test_laplacian_variational_vs_dense.py for the actually
measured agreement). The upside: no large dense per-plane factorization
closed over by ``build_rhs`` -- exactly the ~2.45GB closure that made
``diffrax.diffeqsolve``'s tracing hang/crash at scale (task #54/#55).

Discretization note: the energy density's cross (``g13``) term needs
*both* dphidx and dphidz at the same location. Using a plain centered
difference (stride-2, e.g. ``(x[i+1]-x[i-1])/(2*dx)``) for this would
introduce an *exact* null mode -- a checkerboard pattern alternating
sign every grid point has zero stride-2 derivative everywhere (its
stride-2 neighbors are always the same value), so on z (periodic, even
nz on every grid used so far) that mode would carry exactly zero energy
regardless of amplitude, making the discrete Hessian singular along that
direction and leaving CG without a well-posed problem. Fixed by building
the energy density at x-faces (adjacent-cell, stride-1: ``x[i+1]-x[i]``)
for *both* dphidx and dphidz (the latter averaged from each flanking
column's own stride-1 z-difference) -- a checkerboard pattern has a
*large* stride-1 difference, so this discretization assigns it real
(large, not small) energy, exactly the opposite of the stride-2 case.
Standard fix for this class of problem (equivalent to how finite-element/
graph-Laplacian stiffness matrices are always built from edge, not
skip-one, differences).
"""

from __future__ import annotations

import dataclasses
import math
from collections.abc import Callable
from dataclasses import dataclass

import jax
import jax.numpy as jnp
import numpy as np

from bsting_lite.grid.geometry import Geometry
from bsting_lite.operators.perpendicular import _roll_z_down, _roll_z_up, _shift_x_down, _shift_x_up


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


def solve_laplacian_dense_preconditioned(
    b: jnp.ndarray,
    coeffs: LaplacianCoeffs,
    geometry: Geometry,
    C: jnp.ndarray,
    lambda_min: float | None = None,
    lambda_max: float | None = None,
    is_dirichlet: jnp.ndarray | None = None,
    dirichlet_value: jnp.ndarray | float = 0.0,
    precond_degree: int = 20,
    x0: jnp.ndarray | None = None,
    tol: float = 1e-10,
    atol: float = 1e-14,
    restart: int = 30,
    maxiter: int | None = None,
) -> jnp.ndarray:
    """Solves ``apply_laplacian(x, coeffs, geometry) == b`` for ``x`` --
    exactly ``dense``'s own equation, same as ``solve_laplacian``/
    ``solve_laplacian_per_plane`` -- via matrix-free GMRES, but
    preconditioned by Chebyshev semi-iteration on ``energy_functional``'s
    operator (the same discretization ``"variational"``/``"chebyshev"``
    solve) instead of a plain Jacobi diagonal.

    **Why this exists (2026-07-12)**: exhaustive investigation (see
    PARITY.md's 2026-07-11/07-12 entries) established that `dense` is
    measurably *more accurate* than any energy-functional-based method
    (`variational`/`chebyshev`/`banded`) against the true continuum
    solution, and that this gap is inherent to `energy_functional`'s
    face-averaged (finite-volume-style) discretization -- two different,
    rigorously-derived attempts to close it by improving that
    discretization (harmonic-mean and higher-order face reconstruction)
    both failed on real production grids. Since `dense`'s own operator is
    provably non-symmetric (confirmed elsewhere in this project), no
    energy-functional-based method (always symmetric by construction) can
    ever exactly reproduce it -- so instead of continuing to chase
    `energy_functional`'s own accuracy, this solves `dense`'s own,
    already-accurate equation directly, using `energy_functional`'s cheap
    *matrix-free* SPD structure purely as a preconditioner (never as the
    equation being solved) to make GMRES converge fast despite `dense`'s
    non-normality -- which is exactly why plain Jacobi-preconditioned
    GMRES on `dense`'s own operator needed the large dense per-plane
    factorization (``factorize_laplacian_per_plane``) as a fallback in
    the first place (see ``solve_laplacian``'s own docstring). Confirmed
    directly on the real curved production grid
    (``diag_gmres_variational_preconditioner.py``): matches the trusted
    `dense` reference to ~9e-5 relative (residual-tolerance-limited, not
    a discretization gap) at every preconditioner degree tested (5 to
    40) -- three to four orders of magnitude tighter than
    `variational`/`chebyshev`/`banded`'s own ~1% gap from `dense`.

    ``lambda_min``/``lambda_max``: the *exact* global eigenvalue bounds of
    ``energy_functional``'s operator (``compute_laplacian_eigenvalue_
    bounds``) -- the same one-time (per fixed geometry, reused every
    solve) computation ``"chebyshev"`` already uses, not recomputed here.
    ``precond_degree`` (default 20): fixed
    Chebyshev steps per preconditioner application -- unlike
    ``"chebyshev"``'s own *standalone* solve, this doesn't need to fully
    converge on its own (it only has to accelerate GMRES's own outer,
    residual-checked iteration, exactly like ``"chebyshev_cg"``'s
    preconditioner, task #62), so a modest fixed degree is standard
    practice, not a silent-under-convergence risk the way a *primary*
    fixed-degree solve would be.

    Solved as a single **monolithic** GMRES call over the whole
    ``(nx, ny, nz)`` block, not per-y-plane. ``apply_laplacian``/
    ``energy_functional`` never couple across y (only x/z shift/roll --
    see module docstring), so a per-plane split is not numerically
    required; it was tried first (mirroring ``solve_laplacian_per_plane``'s
    own pattern) but found to be severely slow in production, because a
    Python loop rebuilding ``matvec``/``M`` closures every iteration
    forces `jax.scipy.sparse.linalg.gmres` to retrace/recompile once per
    plane (its callable arguments are cache-keyed by closure identity, not
    just array shape) -- confirmed via the parity test suite taking
    ~364s vs a ~171s baseline, with a 32-plane test alone taking ~3
    minutes. The monolithic version compiles exactly once regardless of
    ``ny`` (confirmed on the real curved production grid,
    ``diag_gmres_monolithic_precond.py``: first call, including compile,
    2.4-3.9s across preconditioner degrees 10/20/40; matches the
    per-plane version's own ~9e-5 relative accuracy against `dense`
    exactly, since it solves the identical equation). Per-call cost after
    compilation is ~2.2-2.4s on that grid, essentially flat across
    preconditioner degree -- i.e. dominated by GMRES's own outer-iteration/
    dispatch overhead, not preconditioner work.
    """
    if is_dirichlet is None:
        nx = b.shape[0]
        is_dirichlet = jnp.broadcast_to(dirichlet_x_boundary_mask(nx, geometry.mxg), b.shape)

    if lambda_min is None or lambda_max is None:
        lambda_min, lambda_max = compute_laplacian_eigenvalue_bounds(
            C, geometry, b.shape, is_dirichlet, dirichlet_value,
        )

    if x0 is None:
        x0 = jnp.zeros_like(b)

    matvec_dense = lambda x: apply_laplacian(x, coeffs, geometry)

    zeros = jnp.zeros_like(b)
    grad_H = jax.grad(
        lambda v: energy_functional(v, C, zeros, geometry, is_dirichlet, dirichlet_value)
    )
    c = grad_H(zeros)
    matvec_var = lambda x: grad_H(x) - c

    def M(r, mv=matvec_var, lo=lambda_min, hi=lambda_max, deg=precond_degree):
        return _chebyshev_apply(mv, r, lo, hi, deg)

    sol, _ = jax.scipy.sparse.linalg.gmres(
        matvec_dense, b, x0=x0, tol=tol, atol=atol, restart=restart, maxiter=maxiter, M=M,
    )
    return sol


def solve_laplacian_dense_fixed_krylov(
    b: jnp.ndarray,
    coeffs: LaplacianCoeffs,
    geometry: Geometry,
    C: jnp.ndarray,
    lambda_min: float | None = None,
    lambda_max: float | None = None,
    is_dirichlet: jnp.ndarray | None = None,
    dirichlet_value: jnp.ndarray | float = 0.0,
    precond_degree: int = 20,
    krylov_dim: int = 20,
    x0: jnp.ndarray | None = None,
) -> jnp.ndarray:
    """Solves ``apply_laplacian(x, coeffs, geometry) == b`` for ``x`` --
    same equation as ``solve_laplacian_dense_preconditioned``, same
    Chebyshev-on-``energy_functional`` preconditioner -- but via a
    hand-rolled, **fixed-size** (static ``krylov_dim``, no residual-based
    stopping) preconditioned Arnoldi/GMRES, instead of
    ``jax.scipy.sparse.linalg.gmres``'s dynamic ``while_loop``.

    **Why this exists (2026-07-12, task #99)**: ``solve_laplacian_dense_
    preconditioned`` is accurate (~9e-5 relative vs `dense`) but was found
    to hang inside real `diffrax` trajectory integration -- root-caused to
    `diffrax`'s implicit solver differentiating through the *entire*
    `rhs()` every Newton iteration, which does not scale when nested
    around GMRES's own dynamic, residual-checked stopping (see that
    function's own docstring, and `solve_phi`'s "NOT suitable for diffrax"
    warning). Before concluding no GMRES-flavored approach could ever work
    inside `diffrax`, two narrower hypotheses were tested on the real
    curved production grid: (1) a plain fixed-depth *defect correction*
    loop (``x_{k+1} = x_k + M(b - A(x_k))``, no Krylov subspace at all) --
    this **stalled**, shrinking the residual by only ~0.4% over 10 steps
    (implied iteration-matrix spectral radius ~0.9996), because
    `apply_laplacian`'s operator is provably non-symmetric/non-normal and
    plain stationary (Richardson-style) iteration has no mechanism to
    compensate for that the way Krylov-subspace optimization does; (2)
    this function -- a *real* Arnoldi process, but with the Krylov
    dimension fixed in advance (a static Python ``for`` loop, fully
    unrolled at trace time, instead of a dynamic ``while_loop``) -- which
    **worked**: sweeping ``krylov_dim`` from 5 to 30 on the real curved
    grid (``diag_fixed_depth_gmres.py``) gave a smooth, real (non-stalled)
    convergence -- `rel_vs_dense` `9.2e-3` (`krylov_dim=5`) -> `2.8e-3`
    (`10`) -> `7.7e-4` (`20`) -> `1.2e-4` (`30`, `precond_degree=20`) --
    closing `chebyshev`'s own ~0.94% gap by ~77x at `krylov_dim=30`, for
    ~35ms per call (vs `dense_preconditioned`'s ~2.2-2.4s) -- confirming
    the earlier stall was specifically about *missing Krylov
    acceleration*, not an intrinsic property of using this preconditioner
    at all. Compile time (first call) grows with ``krylov_dim`` (the
    orthogonalization loop is ``O(krylov_dim^2)`` unrolled Python-level
    work) -- 2.6s to 15s across the same sweep -- a one-time cost per
    distinct ``(krylov_dim, precond_degree)`` pair.

    Implements left-preconditioned Arnoldi: builds an m-dimensional
    (``krylov_dim``) Krylov subspace for the preconditioned operator
    ``M @ apply_laplacian`` starting from ``M @ r0`` (``r0 = b -
    apply_laplacian(x0)``), via modified Gram-Schmidt, then solves the
    small dense ``(m+1) x m`` least-squares Hessenberg system
    (``jnp.linalg.lstsq``) for the coefficients of the optimal correction
    within that fixed subspace. ``M``: same Chebyshev-semi-iteration-on-
    ``energy_functional`` preconditioner as ``solve_laplacian_dense_
    preconditioned``, same ``lambda_min``/``lambda_max``/
    ``precond_degree`` conventions. No ``tol``/``atol``/``restart``/
    ``maxiter`` -- there is no convergence check at all, by design (that
    dynamism is exactly what this function exists to avoid); accuracy is
    controlled purely by the static ``krylov_dim``/``precond_degree``
    choice, the same tradeoff a fixed-degree Chebyshev solve already
    makes.

    **Status (2026-07-12, task #99/#100): CONFIRMED diffrax-compatible.**
    Unlike ``solve_laplacian_dense_preconditioned`` (hung 20+ minutes on a
    single `diffrax` step, job 2867907), a single `diffrax` `integrate()`
    step with this method wired in as ``vorticity_laplacian_method``
    completed in 92.60s (4 accepted steps, 0 rejected -- an entirely
    ordinary result, not a hang) on the small MMS grid
    (``diag_dense_fixed_krylov_integrate.py``, job 2868043), preceded by a
    fast plain-forward-jit warmup (``diag_dense_fixed_krylov_in_rhs.py``,
    job 2868035: build_rhs 3.82s, eager call 12.97s, jit warmup 10.98s,
    second call 0.018s). This confirms the hypothesis that motivated this
    function: fixing the Krylov subspace dimension in advance (a static
    Python loop, not a dynamic ``while_loop``) is what actually determines
    `diffrax` compatibility -- the earlier defect-correction stall showed
    *some* correction was needed beyond plain Chebyshev, and this shows a
    *statically-shaped* correction survives `diffrax`'s per-Newton-step
    autodiff where a dynamically-shaped one (full GMRES) did not.
    """
    if is_dirichlet is None:
        nx = b.shape[0]
        is_dirichlet = jnp.broadcast_to(dirichlet_x_boundary_mask(nx, geometry.mxg), b.shape)

    if lambda_min is None or lambda_max is None:
        lambda_min, lambda_max = compute_laplacian_eigenvalue_bounds(
            C, geometry, b.shape, is_dirichlet, dirichlet_value,
        )

    if x0 is None:
        x0 = jnp.zeros_like(b)

    matvec_dense = lambda x: apply_laplacian(x, coeffs, geometry)

    zeros = jnp.zeros_like(b)
    grad_H = jax.grad(
        lambda v: energy_functional(v, C, zeros, geometry, is_dirichlet, dirichlet_value)
    )
    c = grad_H(zeros)
    matvec_var = lambda x: grad_H(x) - c

    def M(r, mv=matvec_var, lo=lambda_min, hi=lambda_max, deg=precond_degree):
        return _chebyshev_apply(mv, r, lo, hi, deg)

    r0 = b - matvec_dense(x0)
    z0 = M(r0)
    beta = jnp.linalg.norm(z0)
    V = [z0 / beta]
    H = jnp.zeros((krylov_dim + 1, krylov_dim))

    for j in range(krylov_dim):
        w = M(matvec_dense(V[j]))
        for i in range(j + 1):
            h_ij = jnp.vdot(V[i], w)
            H = H.at[i, j].set(h_ij)
            w = w - h_ij * V[i]
        h_next = jnp.linalg.norm(w)
        H = H.at[j + 1, j].set(h_next)
        V.append(w / (h_next + 1e-30))

    e1 = jnp.zeros((krylov_dim + 1,)).at[0].set(beta)
    y, *_ = jnp.linalg.lstsq(H, e1)
    Vm = jnp.stack(V[:krylov_dim], axis=-1)
    correction = jnp.tensordot(Vm, y, axes=([-1], [0]))
    return x0 + correction


def dirichlet_x_boundary_mask(nx: int, mxg: int) -> jnp.ndarray:
    """``True`` at every x-index this project's boundary convention treats
    as a guard cell (see ``apply_laplacian``'s 4-boundary-row convention).
    The default mask for ``solve_laplacian_variational``: Dirichlet(0) on
    both x-boundaries, z left entirely free -- matches the boundary
    condition every currently-validated real FCI/stellarator example
    actually needs (see this module's own docstring; neither real example
    that uses vorticity sets a genuine Neumann flag). Shape ``(nx, 1, 1)``,
    broadcastable against any ``(nx, ny, nz)`` field."""
    ix = jnp.arange(nx)
    return ((ix < mxg) | (ix >= nx - mxg))[:, None, None]


def energy_functional(
    phi: jnp.ndarray,
    C: jnp.ndarray,
    Omega: jnp.ndarray,
    geometry: Geometry,
    is_dirichlet: jnp.ndarray,
    dirichlet_value: jnp.ndarray | float = 0.0,
) -> jnp.ndarray:
    """``H(phi) = sum sqrt(g) dx dz [ (C/2) g^ij d_i(phi) d_j(phi) +
    Omega*phi ]`` -- the user-proposed energy functional (``E_i =
    Grad_perp(phi)_i``, sign dropped since it's squared), discretized so
    its Euler-Lagrange equation is ``Div_perp(C*Grad_perp(phi)) = Omega``
    (see module docstring for why this is the same continuum equation
    ``apply_laplacian`` solves, and for the stride-1/face-centered
    discretization choice that avoids an exact checkerboard null mode).

    Dirichlet points (``is_dirichlet``, e.g. ``dirichlet_x_boundary_mask``'s
    output) are pinned to ``dirichlet_value`` before the energy is
    evaluated: ``jnp.where``'s own gradient rule already gives exactly
    zero gradient w.r.t. ``phi`` at those positions, for *any* real value
    there -- which is precisely "not a free variable". No Neumann-specific
    code exists anywhere in this function: every non-Dirichlet point is
    simply left free, and the zero-flux natural boundary condition falls
    out of unconstrained energy minimization by construction (the
    calculus-of-variations property this whole approach is built on).

    **Bug found and fixed (2026-07-11), found via user challenge**: an
    earlier version built one shared ``dphidz_face`` (the z-derivative
    x-averaged onto the x-face, needed to co-locate it with ``dphidx_face``
    for the cross/``g13`` term) and used that *same* averaged quantity,
    **squared**, for the ``g33`` (pure z-derivative) term too. Squaring an
    x-average introduces a spurious cross-column product
    (``dphidz_here[i]*dphidz_here[i+1]``) with no physical basis -- it
    couples diagonal neighbors even when ``g13=0`` (confirmed directly: a
    stencil probe on a constant-coefficient grid showed nonzero coupling
    to diagonal neighbors at ``g13=0``, where the true equation has none
    at all -- see ``tests/validation_runs/vorticity_methods_trajectory_
    comparison/probe_energy_functional_stencil.py``). This silently
    degraded the whole scheme from the expected 2nd-order convergence
    down to under 1st order (confirmed via a method-of-manufactured-
    solutions convergence study, ``mms_convergence_study.py`` in the same
    directory -- ``dense`` converged at a clean rate of ~2.0, this
    function's un-fixed version at ~0.56-0.87 and not improving toward
    2.0), which is what produced the ~48%/~7.9% dense-vs-variational
    disagreement on this project's own two test grids (not a genuine,
    converging discretization-choice floor as originally believed -- see
    PARITY.md's 2026-07-11 entries for the full history of that
    misdiagnosis). Fixed by keeping ``g11`` and ``g33`` each as their own
    *local*, un-averaged, single-column energy term (each individually
    still stride-1 in its own direction, so each independently keeps the
    same checkerboard-null-mode safety the original single shared term
    was built for -- a full 2D checkerboard is penalized by the ``g11``
    term, a z-only checkerboard by the ``g33`` term, an x-only
    checkerboard by the ``g11`` term), and reserving the x-averaged
    ``dphidz_face`` *only* for the cross term, where it is used linearly
    (not squared) and therefore never creates this spurious-coupling
    artifact.
    """
    phi_full = jnp.where(is_dirichlet, dirichlet_value, phi)

    # Guard-cell geometry can be numerically extreme (confirmed empirically:
    # J ~1e10 in a guard cell on a real test grid here, vs O(1) at every
    # interior point) -- physically meaningless since nothing else in this
    # project reads geometry there either (see this project's own
    # established interior_x convention), but averaging it straight onto a
    # boundary-adjacent face's weight/metric (as a naive `0.5*(a +
    # shift_x_up(a))` would) makes that one face's contribution to the
    # energy sum astronomically large relative to every other term --
    # confirmed to make grad-based CG numerically unstable in practice
    # (silently compilation-dependent: sometimes converges, sometimes
    # doesn't, in a way that traces back exactly to this cancellation).
    # Fixed by never reading raw geometry at a guard-cell x-index at all --
    # clamp to the nearest interior index first, a standard (and, since
    # each affected face's weight is itself O(dx) small, O(dx)-accurate)
    # substitute.
    nx = phi_full.shape[0]
    mxg = geometry.mxg
    # A plain numpy (not jnp) index array: nx/mxg are both static Python ints
    # here, and geometry.g11 etc. are themselves plain numpy arrays -- using
    # jnp.arange/jnp.clip would produce a traced value even though the
    # result is fully static, which numpy's fancy indexing can't accept.
    safe_ix = np.clip(np.arange(nx), mxg, nx - mxg - 1)
    dx, dz = jnp.asarray(geometry.dx)[safe_ix], jnp.asarray(geometry.dz)[safe_ix]
    C_safe = jnp.asarray(C)[safe_ix]
    g11, g13, g33, J = (
        jnp.asarray(geometry.g11)[safe_ix], jnp.asarray(geometry.g13)[safe_ix],
        jnp.asarray(geometry.g33)[safe_ix], jnp.asarray(geometry.J)[safe_ix],
    )

    # The x-face immediately adjacent to a Dirichlet guard cell is a half
    # distance away, not a full cell: `phi_full` pins the guard cell's
    # *own* value to `dirichlet_value`, but that value represents the
    # field at the true boundary (the face between the guard and first
    # free cell -- see `apply_laplacian`'s own module docstring), not at
    # the guard cell's own center a further half-cell out. Dividing by
    # the ordinary full `dx` there (as if the guard cell were a normal,
    # evenly-spaced neighbor) understates that face's gradient by exactly
    # 2x -- confirmed via a method-of-manufactured-solutions convergence
    # study (mms_convergence_study.py) that this silently pinned overall
    # convergence at well under 1st order even after fixing the g33
    # cross-column bug above, and confirmed correct by cross-checking
    # against `apply_laplacian`'s own ghost-point reflection convention
    # (`x[mxg-1] = 2*dirichlet_value - x[mxg]`, ultimately used to
    # eliminate the guard unknown from that row's own equation) --
    # halving the distance at a *fixed* guard value is algebraically
    # identical to using the full distance against that reflected value,
    # so this reproduces the exact same boundary condition
    # `apply_laplacian` already validates against real hermes-3.
    ix = jnp.arange(nx)[:, None, None]
    is_boundary_adjacent_face = (ix == mxg - 1) | (ix == nx - mxg - 1)
    dx_face = jnp.where(is_boundary_adjacent_face, 0.5 * dx, dx)

    dphidx_face = (_shift_x_up(phi_full) - phi_full) / dx_face  # at face (x, x+1), z-center, stride 1
    dphidz_here = (_roll_z_up(phi_full) - phi_full) / dz  # at face (z, z+1), x-center (this column), stride 1

    # **Harmonic-mean face-averaging tried and reverted (2026-07-11)**:
    # motivated by the textbook finite-volume result for a *genuinely
    # discontinuous* diffusivity (Patankar) -- for two adjacent cells
    # with piecewise-constant D1, D2 (D=C*g11) sharing a face, minimizing
    # the resulting two-piece energy over a free interface value gives
    # the exact minimum with a harmonic-mean face coefficient, not
    # arithmetic. Implemented and tested directly
    # (mms_convergence_study_boundary_layer.py, the sharp near-boundary
    # g11-drop scenario motivated by the real Helios grid): made accuracy
    # *worse* at every resolution tested (roughly 1.5-2x larger
    # `variational` error than plain arithmetic averaging, e.g. 7.95e-2
    # vs 5.43e-2 at n_free_x=16, 6.99e-4 vs 4.73e-4 at n_free_x=256). Root
    # cause, found via Taylor expansion: harmonic averaging is only the
    # *correct* face coefficient when the underlying coefficient is
    # genuinely piecewise-constant/discontinuous across the face -- our
    # metric coefficients are smooth (even where locally steep), and for
    # a smooth D(x), harmonic mean of D(x0-h)/D(x0+h) picks up an extra
    # bias term ``-h^2*(D'/D)^2`` relative to the true midpoint value
    # that plain arithmetic averaging does *not* have (arithmetic mean is
    # the unbiased O(h^2) Taylor approximation of D at the midpoint for
    # any smooth D); that extra bias is largest exactly where D varies
    # steeply (large log-derivative), i.e. precisely the boundary-layer
    # scenario this was meant to fix. Reverted to plain arithmetic
    # averaging below.
    #
    # **A second accuracy attempt, also tried and reverted (2026-07-12)**:
    # a 4-point (cubic Lagrange) higher-order face reconstruction
    # (``D_face = (9*D[i]+9*D[i+1]-D[i-1]-D[i+2])/16``, O(h^4) vs the
    # 2-point average's O(h^2), a purely linear Taylor-based improvement
    # with none of the harmonic-mean attempt's nonlinear-bias caveat).
    # Tested the same way: sharp near-boundary g11-drop MMS study, the
    # combined-realistic MMS accuracy verdict, and the real Helios grid.
    # Result was genuinely mixed, not uniformly bad like harmonic mean --
    # it *did* improve accuracy at coarse/under-resolved scales (e.g.
    # ~45% error reduction at n_free_x=32 on the boundary-layer test) --
    # but got *worse* at the finer resolutions closer to what real
    # production grids actually use (e.g. ~60% larger error at
    # n_free_x=128), and on the real Helios grid specifically, the mean
    # dense-vs-variational gap across 5 y-planes rose from 1.34% to 2.26%
    # (three of five planes markedly worse, only the already-best plane
    # roughly unchanged). Likely explanation: the wider 4-point stencil
    # samples the coefficient 1.5*dx from the face (vs 0.5*dx for the
    # 2-point average) -- reaching further away trades a smaller leading
    # (h^2) truncation-error coefficient for greater exposure to the
    # coefficient's own local curvature, which only pays off once dx is
    # small enough that this wider region is itself well inside the
    # locally-smooth regime -- not the case at the moderate,
    # pre-asymptotic resolutions this project's real grids actually run
    # at (see PARITY.md's self-convergence-rate entries). Reverted to
    # plain arithmetic (2-point) averaging below; see PARITY.md for the
    # full before/after numbers.
    C_face = 0.5 * (C_safe + _shift_x_up(C_safe))
    g11_face = 0.5 * (g11 + _shift_x_up(g11))

    # weight_xface must also shrink to half a cell at the boundary-adjacent
    # face -- it represents the *region* that face's energy contribution
    # stands for, which is only a half-cell wide there (from the true
    # boundary to the first free cell's own center), not a full cell like
    # every ordinary interior face. Verified symbolically (not just by
    # inspection): halving *only* the distance above (not this weight too)
    # overshoots the boundary-adjacent diagonal coefficient to 5x a normal
    # face's contribution instead of the correct 3x (matching
    # `apply_laplacian`'s own validated ghost-point-substitution result of
    # -3/dx^2, not -4/dx^2 or -5/dx^2) -- halving both gives exactly 3x.
    weight_xface = jnp.where(
        is_boundary_adjacent_face, 0.25, 0.5,
    ) * (J + _shift_x_up(J)) * dx * dz

    # g11 (x-derivative) energy: lives naturally at x-faces.
    g11_energy = jnp.sum(0.5 * C_face * g11_face * dphidx_face**2 * weight_xface)

    # g33 (z-derivative) energy: lives naturally at z-faces, LOCAL to each
    # column -- deliberately NOT x-averaged (see this function's own
    # docstring above for why squaring an x-averaged quantity here would
    # introduce spurious cross-column/diagonal coupling with no physical
    # basis).
    #
    # **Bug found and fixed (2026-07-11)**: dphidz_here is a stride-1
    # z-difference, naturally centered at the z-FACE (k+1/2) -- but g33,
    # C_safe, and J (via weight_zface) were all read at the z-CELL-CENTER
    # (k), never averaged onto that same face. This is the exact same
    # location-mismatch pattern as the cross-term bug above, just within
    # this term's own coefficient rather than a different quantity's
    # derivative. Invisible whenever g33/C/J are constant in z (every
    # earlier test), but once they vary in z as well as x -- exactly what
    # the real curved production grid does, confirmed by direct
    # inspection: g11/g13/J vary by a comparable amount over z alone as
    # over x alone, within a single (x,y) column -- this degraded
    # convergence to ~1st order (confirmed via
    # mms_convergence_study_2d_varying.py, the first test to vary
    # coefficients in both x and z simultaneously; at a resolution
    # matching the real grid, it reproduced almost exactly the real
    # grid's own ~1% dense-vs-variational gap). Fixed by averaging g33,
    # C, and J over z (to the same face dphidz_here already lives at) --
    # symmetric with how the cross term's coefficients are already
    # corner-averaged.
    g33_zface = 0.5 * (g33 + _roll_z_up(g33))
    C_zface = 0.5 * (C_safe + _roll_z_up(C_safe))
    weight_zface = 0.5 * (J + _roll_z_up(J)) * dx * dz
    g33_energy = jnp.sum(0.5 * C_zface * g33_zface * dphidz_here**2 * weight_zface)

    # Cross (g13) term: genuinely needs dphidx and dphidz co-located.
    # dphidz_here lives at a z-FACE (k+1/2); averaging it over x brings it
    # to the shared corner (x-face i+1/2, z-face k+1/2) -- but dphidx_face
    # on its own still lives at a z-CENTER (k), a full dz/2 away from that
    # corner. Multiplying these two as-is (an earlier version of this
    # function) leaves a systematic z-offset bias in the cross term.
    #
    # **Bug found and fixed (2026-07-11), found via isolating variable-
    # coefficient MMS convergence tests**: for constant g13, this bias
    # happens to cancel out under summation (translation symmetry), so
    # convergence still recovered to ~2nd order asymptotically -- which is
    # exactly why the earlier constant-coefficient stencil probe (which
    # only checks discrete coefficients, not *where* a derivative estimate
    # is centered) and the constant-coefficient MMS study (which used
    # g13=0 throughout, never exercising this term's convergence rate at
    # all) both missed it. But once g13 (or C/g11/g33) varies spatially --
    # exactly the case on any real curved grid -- that cancellation breaks
    # and the bias becomes a genuine, non-vanishing O(dz) error, degrading
    # convergence toward 1st order instead of 2nd (confirmed via
    # mms_convergence_study_isolate.py's case A/B/C split: varying
    # g11/g33 with g13=0 converged cleanly at 2.0, constant-g13 recovered
    # to 2.0 asymptotically, but varying-g13 degraded monotonically toward
    # 1.0). This is what produced the residual ~3.8% dense-vs-variational
    # gap on the real curved production grid even after the g33/boundary
    # fixes above.
    #
    # Fixed by also averaging dphidx_face over z, landing both derivative
    # estimates on the same shared corner -- symmetric with how dphidz_face
    # is already built by averaging dphidz_here over x.
    dphidx_corner = 0.5 * (dphidx_face + _roll_z_up(dphidx_face))
    dphidz_face = 0.5 * (dphidz_here + _shift_x_up(dphidz_here))
    g13_face = 0.5 * (g13 + _shift_x_up(g13))
    g13_corner = 0.5 * (g13_face + _roll_z_up(g13_face))
    C_corner = 0.5 * (C_face + _roll_z_up(C_face))
    weight_corner = 0.5 * (weight_xface + _roll_z_up(weight_xface))
    cross_energy = jnp.sum(C_corner * g13_corner * dphidx_corner * dphidz_face * weight_corner)

    quad_energy = g11_energy + g33_energy + cross_energy

    linear_density = Omega * phi_full * J * dx * dz
    linear_energy = jnp.sum(jnp.where(is_dirichlet, 0.0, linear_density))
    return quad_energy + linear_energy


def _variational_diagonal_from_matvec(matvec, shape: tuple[int, int, int]) -> jnp.ndarray:
    """The diagonal of the (implicit, matrix-free) linear operator
    ``matvec`` -- built for a Jacobi preconditioner on
    ``solve_laplacian_variational``'s CG solve, without ever assembling a
    matrix (defeating the whole point of the matrix-free approach).

    ``energy_functional``'s stencil couples each grid point to at most its
    immediate x/z neighbors, offset by at most 1 in *both* directions
    simultaneously (the diamond-shaped cross-term support -- see that
    function's docstring), so no two points sharing the same ``(x mod 2, z
    mod 2)`` color are ever coupled by one matvec. Probing with 4
    "one-hot-per-color" vectors and reading off ``matvec(probe)`` exactly
    at that probe's own colored points therefore recovers the *entire*
    diagonal in 4 matvec calls total, not one per grid point -- a standard
    graph-coloring trick for sparse Jacobian/Hessian-diagonal extraction,
    and exact here (not an approximation) given the stencil's bounded
    support. Requires even ``nz`` for the coloring to be non-self-adjacent
    across the periodic z boundary -- true of every grid this project
    uses (z is always even-sized: 4, 32, 64, 128 seen so far).
    """
    nx, ny, nz = shape
    ix = jnp.arange(nx)[:, None, None]
    iz = jnp.arange(nz)[None, None, :]
    diag = jnp.zeros(shape)
    for cx in range(2):
        for cz in range(2):
            mask = ((ix % 2) == cx) & ((iz % 2) == cz)
            mask = jnp.broadcast_to(mask, shape)
            probe = matvec(mask.astype(jnp.float64 if jax.config.jax_enable_x64 else jnp.float32))
            diag = jnp.where(mask, probe, diag)
    return diag


def solve_laplacian_variational(
    Omega: jnp.ndarray,
    C: jnp.ndarray,
    geometry: Geometry,
    is_dirichlet: jnp.ndarray | None = None,
    dirichlet_value: jnp.ndarray | float = 0.0,
    x0: jnp.ndarray | None = None,
    tol: float = 1e-8,
    atol: float = 1e-12,
    maxiter: int | None = None,
    precondition: bool = True,
    diagonal: jnp.ndarray | None = None,
    preconditioner: Callable[[jnp.ndarray], jnp.ndarray] | None = None,
) -> jnp.ndarray:
    """Solves ``Div_perp(C*Grad_perp(phi)) = Omega`` for ``phi`` via
    matrix-free CG on the gradient of ``energy_functional`` -- the
    swappable alternative to ``solve_laplacian``/``solve_laplacian_per_
    plane``/``apply_laplacian_factorization`` requested for task #55 (see
    module docstring for the full derivation/rationale).

    ``H`` is exactly quadratic in ``phi``: ``H(v) = 0.5*v^T A v + c^T v``
    for some fixed symmetric ``A``/vector ``c``, so ``grad(H)(v) = A v +
    c`` -- evaluating this at ``v=0`` gives exactly ``c`` (no need to
    build ``A``/``c`` as separate functions), and ``grad(H)(v) - c`` gives
    exactly ``A v`` for any ``v`` -- a genuine matrix-free matvec, no
    Jacobian ever materialized. CG then solves ``A phi = -c``.

    ``precondition`` (default on): Jacobi (diagonal) preconditioning --
    ``A``'s diagonal depends only on ``C``/geometry, never on ``Omega``
    (the same operator solves for every right-hand side), so ``diagonal``
    can be precomputed once (``variational_diagonal``) and reused across
    every call, exactly like ``factorize_laplacian_per_plane``'s
    factorization is reused for the dense method -- ``physics/rhs.py::
    build_rhs`` does this. Falls back to computing it fresh (still just 4
    matvec calls, not expensive) when not given, e.g. for direct/
    standalone use.

    No large closed-over dense factorization here at all (contrast
    ``factorize_laplacian_per_plane``) -- ``geometry``/``C``/``diagonal``
    (a single field-shaped array, not a matrix) are the only things this
    closes over.
    """
    if is_dirichlet is None:
        nx = Omega.shape[0]
        is_dirichlet = jnp.broadcast_to(dirichlet_x_boundary_mask(nx, geometry.mxg), Omega.shape)

    grad_H = jax.grad(
        lambda v: energy_functional(v, C, Omega, geometry, is_dirichlet, dirichlet_value)
    )
    zeros = jnp.zeros_like(Omega)
    c = grad_H(zeros)
    matvec = lambda v: grad_H(v) - c
    b = -c
    if x0 is None:
        x0 = zeros

    M = None
    if preconditioner is not None:
        # e.g. build_multigrid_preconditioner's V-cycle (task #60) --
        # takes priority over plain Jacobi when given.
        M = preconditioner
    elif precondition:
        if diagonal is None:
            diagonal = _variational_diagonal_from_matvec(matvec, Omega.shape)
        # Dirichlet positions have a structurally-zero diagonal (matvec
        # is always exactly 0 there, by construction -- see
        # energy_functional's docstring) -- guard the division and leave
        # the preconditioned residual at exactly 0 there, matching ``b``
        # (also always 0 at those positions).
        safe_diagonal = jnp.where(is_dirichlet, 1.0, diagonal)
        M = lambda r: jnp.where(is_dirichlet, 0.0, r / safe_diagonal)

    solution, _ = jax.scipy.sparse.linalg.cg(matvec, b, x0=x0, tol=tol, atol=atol, maxiter=maxiter, M=M)
    return jnp.where(is_dirichlet, dirichlet_value, solution)


def build_variational_diagonal(
    C: jnp.ndarray,
    geometry: Geometry,
    shape: tuple[int, int, int],
    is_dirichlet: jnp.ndarray | None = None,
    dirichlet_value: jnp.ndarray | float = 0.0,
) -> jnp.ndarray:
    """Precomputes ``solve_laplacian_variational``'s Jacobi-preconditioner
    diagonal once, for ``physics/rhs.py::build_rhs`` to build a single
    time and reuse across every call -- the diagonal depends only on
    ``C``/``geometry`` (the quadratic part of the energy), never on
    ``Omega``/``Vort``, exactly like ``factorize_laplacian_per_plane``'s
    factorization for the dense method. Unlike that factorization,
    this is a single field-shaped array (``shape``), not a dense
    per-plane matrix -- no closure-size concern at all.
    """
    if is_dirichlet is None:
        nx = shape[0]
        is_dirichlet = jnp.broadcast_to(dirichlet_x_boundary_mask(nx, geometry.mxg), shape)
    zeros = jnp.zeros(shape)
    grad_H = jax.grad(
        lambda v: energy_functional(v, C, zeros, geometry, is_dirichlet, dirichlet_value)
    )
    c = grad_H(zeros)
    matvec = lambda v: grad_H(v) - c
    return _variational_diagonal_from_matvec(matvec, shape)


# --- Banded Cholesky (task #59): a third solve method for the variational
# operator, alongside "variational" (matrix-free CG). Exploits two facts
# established above: (1) energy_functional's Hessian A is SPD (confirmed
# empirically -- symmetric, positive on random probes), so a Cholesky
# factorization always exists without pivoting; (2) A's stencil only
# couples a grid point to neighbors within +-1 in *both* x and z
# simultaneously (the diamond cross-term support), so ordering unknowns
# x-major (index = x*nz+z, the natural C-order flattening of an (nx,1,nz)
# plane) makes A genuinely *banded* with half-bandwidth ~nz -- far
# narrower than the full (nx*nz)^2 dense structure the "dense" method
# factors. Periodic z reintroduces a handful of far-from-diagonal
# corner-coupling entries (the (x,0)<->(x+1,nz-1)-style wraps) that break
# a bandwidth-of-just-nz+1 assumption -- rather than a separate low-rank
# (Woodbury) correction for those few entries, this uses a uniformly
# wider band (2*nz) that provably covers every possible coupling,
# trading a ~2-4x larger band for much simpler, lower-risk code.
#
# Storage: same per-plane structure as factorize_laplacian_per_plane (no
# y-coupling -- see module docstring), but instead of a dense (n,n)
# inverse per plane, only the *packed lower-triangular band* of the
# Cholesky factor L is kept (n, bandwidth+1) -- e.g. for the curved grid
# (n=4608, bandwidth=256) that's ~260x smaller than the dense inverse's
# storage, and for the large 34x60x64 grid (n=2176, bandwidth=128) closer
# to ~17x smaller -- avoiding the large-closure problem that breaks
# diffrax's tracing (task #54/#55) while still being a genuine
# precomputed factorization (no CG iteration at all -- a fixed number of
# arithmetic operations per solve, independent of conditioning).
#
# The *assembly* step (building A, then jnp.linalg.cholesky(A)) still
# temporarily materializes a dense (n,n) array per plane -- same cost
# profile as factorize_laplacian_per_plane's own one-time setup, already
# established as acceptable (a few seconds, one-time). Only the small
# packed band is kept in the returned/closed-over factorization.
#
# Validated (before use here) against a dense reference on synthetic
# random SPD banded matrices at several sizes, machine-precision
# agreement -- see the forward/back-substitution routines below.


def _pack_lower_band(L: jnp.ndarray, bandwidth: int) -> jnp.ndarray:
    """``Lpacked[i,k] = L[i, i-k]`` for ``k=0..bandwidth`` (0 where
    ``i-k<0``) -- packed lower-triangular-banded storage, half the width
    of a full symmetric band since a Cholesky factor is triangular."""
    n = L.shape[0]
    cols = []
    for k in range(bandwidth + 1):
        col = jnp.diagonal(L, offset=-k)
        col = jnp.concatenate([jnp.zeros(k, dtype=L.dtype), col])
        cols.append(col)
    return jnp.stack(cols, axis=1)


def _banded_forward_solve(Lpacked: jnp.ndarray, b: jnp.ndarray, bandwidth: int) -> jnp.ndarray:
    """Solves ``L @ y = b`` for lower-triangular banded ``L`` (packed per
    ``_pack_lower_band``) via forward substitution, ``O(n*bandwidth)``."""
    init_buffer = jnp.zeros(bandwidth, dtype=b.dtype)

    def step(buffer, inputs):
        Lrow, bi = inputs
        s = jnp.dot(Lrow[1:], buffer)
        yi = (bi - s) / Lrow[0]
        new_buffer = jnp.concatenate([yi[None], buffer[:-1]])
        return new_buffer, yi

    _, y = jax.lax.scan(step, init_buffer, (Lpacked, b))
    return y


def _banded_back_solve(Lpacked: jnp.ndarray, y: jnp.ndarray, bandwidth: int) -> jnp.ndarray:
    """Solves ``L^T @ x = y`` (the matching upper-triangular system) via
    back substitution, ``O(n*bandwidth)``. Together with
    ``_banded_forward_solve``, solves ``L L^T x = b`` -- a banded
    Cholesky solve, without ever forming a dense matrix."""
    n = y.shape[0]
    if bandwidth == 0:
        return y / Lpacked[:, 0]
    cols = []
    for k in range(1, bandwidth + 1):
        col = Lpacked[:, k]
        shifted = jnp.concatenate([col[k:], jnp.zeros(k, dtype=Lpacked.dtype)])
        cols.append(shifted)
    U_super = jnp.stack(cols, axis=1)
    diag = Lpacked[:, 0]

    init_buffer = jnp.zeros(bandwidth, dtype=y.dtype)

    def step(buffer, inputs):
        Urow, yi, di = inputs
        s = jnp.dot(Urow, buffer)
        xi = (yi - s) / di
        new_buffer = jnp.concatenate([xi[None], buffer[:-1]])
        return new_buffer, xi

    _, x_rev = jax.lax.scan(step, init_buffer, (U_super[::-1], y[::-1], diag[::-1]))
    return x_rev[::-1]


@dataclass(frozen=True)
class BandedFactorization:
    """A precomputed, per-y-plane banded Cholesky factorization of the
    variational operator (``energy_functional``'s Hessian). ``Lpacked``
    has shape ``(ny, nx*nz, bandwidth+1)``."""

    Lpacked: jnp.ndarray
    nx: int
    nz: int
    bandwidth: int


def factorize_laplacian_variational_banded(
    C: jnp.ndarray,
    geometry: Geometry,
    is_dirichlet: jnp.ndarray | None = None,
    dirichlet_value: jnp.ndarray | float = 0.0,
    bandwidth: int | None = None,
) -> BandedFactorization:
    """Precomputes a banded Cholesky factorization of the variational
    operator, one per y-plane (no y-coupling -- see module docstring).
    ``bandwidth`` defaults to ``2*nz``, safely covering both the direct
    (+-1 in x and z) stencil couplings and the periodic-z wraparound
    corner couplings (see this section's own module-level note above).

    Dirichlet (guard-cell) rows/columns of the assembled operator are
    structurally all-zero (matvec is always exactly 0 there -- see
    energy_functional's docstring), which is singular and not
    Cholesky-factorizable as-is; fixed by setting those diagonal entries
    to 1 (an identity block), matching the same "boundary rows get a
    trivial 1.0" convention already used by ``_diagonal``/
    ``apply_laplacian`` for the dense method. Since the matching
    right-hand-side entries are also always 0 there (``energy_functional``
    masks the linear term the same way), this correctly reproduces
    ``dirichlet_value`` at those positions after solving.
    """
    nx, ny, nz = C.shape
    if is_dirichlet is None:
        is_dirichlet = jnp.broadcast_to(dirichlet_x_boundary_mask(nx, geometry.mxg), C.shape)
    if bandwidth is None:
        bandwidth = 2 * nz

    n = nx * nz
    basis = jnp.eye(n, dtype=C.dtype).reshape(n, nx, 1, nz)
    zeros_plane = jnp.zeros((nx, 1, nz), dtype=C.dtype)

    packed_planes = []
    for y in range(ny):
        C_y = C[:, y : y + 1, :]
        is_dirichlet_y = is_dirichlet[:, y : y + 1, :]
        geometry_y = dataclasses.replace(
            geometry,
            dx=geometry.dx[:, y : y + 1, :], dz=geometry.dz[:, y : y + 1, :],
            g11=geometry.g11[:, y : y + 1, :], g13=geometry.g13[:, y : y + 1, :],
            g33=geometry.g33[:, y : y + 1, :], J=geometry.J[:, y : y + 1, :],
        )
        grad_H_y = jax.grad(
            lambda v: energy_functional(v, C_y, zeros_plane, geometry_y, is_dirichlet_y, dirichlet_value)
        )
        # apply_laplacian-style basis-probing (see factorize_laplacian_per_
        # plane), but the Hessian is symmetric (unlike apply_laplacian's
        # non-normal operator), so no transpose is needed: column j of the
        # vmap'd stack already equals A_y's own column j.
        A_y = jax.vmap(lambda e: grad_H_y(e.reshape(nx, 1, nz)).reshape(-1))(basis)
        dirichlet_diag = is_dirichlet_y.reshape(-1).astype(A_y.dtype)
        A_y = A_y + jnp.diag(dirichlet_diag)  # 0 -> 1 exactly at dirichlet rows/cols
        L_y = jnp.linalg.cholesky(A_y)
        packed_planes.append(_pack_lower_band(L_y, bandwidth))

    Lpacked = jnp.stack(packed_planes, axis=0)
    return BandedFactorization(Lpacked=Lpacked, nx=nx, nz=nz, bandwidth=bandwidth)


def apply_banded_factorization(b: jnp.ndarray, factorization: BandedFactorization) -> jnp.ndarray:
    """Solves ``A @ x = b`` for ``x`` using a precomputed
    ``BandedFactorization`` -- ``ny`` independent banded forward/back
    substitutions (vmapped, since planes are independent -- see module
    docstring), no iteration at all."""
    nx, nz, bandwidth = factorization.nx, factorization.nz, factorization.bandwidth
    ny = b.shape[1]
    b_flat = jnp.moveaxis(b, 1, 0).reshape(ny, nx * nz)

    def solve_one(Lpacked_y, b_y):
        y = _banded_forward_solve(Lpacked_y, b_y, bandwidth)
        return _banded_back_solve(Lpacked_y, y, bandwidth)

    x_flat = jax.vmap(solve_one)(factorization.Lpacked, b_flat)
    return jnp.moveaxis(x_flat.reshape(ny, nx, nz), 0, 1)


def solve_laplacian_variational_banded(
    Omega: jnp.ndarray,
    factorization: BandedFactorization,
    is_dirichlet: jnp.ndarray | None = None,
    dirichlet_value: jnp.ndarray | float = 0.0,
    geometry: Geometry | None = None,
    C: jnp.ndarray | None = None,
) -> jnp.ndarray:
    """Solves ``Div_perp(C*Grad_perp(phi)) = Omega`` for ``phi`` using a
    precomputed ``BandedFactorization`` -- the swappable, banded-Cholesky
    alternative to ``solve_laplacian_variational``'s CG solve. Needs
    ``geometry``/``C`` only to build the right-hand side (via
    ``energy_functional``'s own linear-term gradient, matching
    ``solve_laplacian_variational``'s ``c = grad_H(zeros)`` construction)
    -- the operator itself is already baked into ``factorization``.
    """
    if is_dirichlet is None:
        nx = Omega.shape[0]
        is_dirichlet = jnp.broadcast_to(dirichlet_x_boundary_mask(nx, geometry.mxg), Omega.shape)
    zeros = jnp.zeros_like(Omega)
    grad_H = jax.grad(
        lambda v: energy_functional(v, C, Omega, geometry, is_dirichlet, dirichlet_value)
    )
    b = -grad_H(zeros)
    solution = apply_banded_factorization(b, factorization)
    return jnp.where(is_dirichlet, dirichlet_value, solution)


# --- Multigrid-preconditioned CG (task #60): a fourth solve mode,
# comparing directly against banded Cholesky (task #59) as the two
# candidates identified for beating plain Jacobi-CG's iteration-count
# blowup at scale. Builds a per-y-plane geometric V-cycle, used as CG's
# preconditioner `M` (not a direct solve like "banded" -- multigrid here
# accelerates convergence of the same matrix-free CG already used by
# "variational", rather than replacing it).
#
# Coarsening: standard 2x-in-both-directions geometric coarsening: block-
# summing 2x2 fine cells for restriction, and each coarse value copied to
# its 2x2 fine block for prolongation -- these are exact transposes of
# each other (confirmed numerically before use here: <Rv,w> == <v,Pw> for
# every grid size this project uses, including odd nx), which is what
# guarantees the coarse-grid operator (built implicitly as
# restrict . matvec . prolong, never assembled as an explicit matrix --
# "Galerkin" coarsening) stays symmetric positive definite whenever the
# fine one is. Odd nx is handled by zero-padding before restricting and
# trimming after prolonging.
#
# Smoother: weighted Jacobi (omega=2/3, a standard choice -- damps
# high-frequency error effectively without needing a stronger, more
# complex smoother). The fine level's diagonal reuses the already-
# validated 4-color extraction (_variational_diagonal_from_matvec,
# correct because the true operator's reach is confirmed exactly +-1 in
# both x and z simultaneously); coarser levels use a brute-force
# (vmap'd, cheap given how small coarse grids are) diagonal extraction
# instead, since composing restrict/matvec/prolong can widen the
# effective stencil reach beyond what the 4-coloring scheme assumes.


def _prolong_2x(vc: jnp.ndarray, nx: int, nz: int) -> jnp.ndarray:
    """Smooth bilinear prolongation ``(nx_c,nz_c) -> (nx,nz)`` via
    ``jax.image.resize``.

    An earlier version used piecewise-constant prolongation (each coarse
    value copied to its whole 2x2 fine block) -- mathematically valid
    (its exact transpose, block-sum restriction, does give a symmetric,
    Galerkin-consistent coarse operator, confirmed by direct probing),
    but empirically catastrophic here: piecewise-constant interpolation
    is a classic source of high-frequency aliasing (sharp block edges
    are rich in high-frequency content), and this operator's eigenvalues
    span from ~0 to ~2.4e6 (confirmed directly) -- even a small
    high-frequency component introduced by the interpolation gets
    amplified by orders of magnitude when the fine matvec is next
    applied, dwarfing the genuine low-frequency correction multigrid is
    supposed to supply. Confirmed as the actual mechanism: the
    preconditioner's output magnitude for the real right-hand side barely
    changed across omega in [2/3, 1e-4] (ruling out the smoother as the
    cause) while the residual after one preconditioner application stayed
    ~1000x larger than the input itself, at any omega -- symptomatic of a
    transfer-operator problem, not a smoothing one.
    """
    return jax.image.resize(vc, (nx, nz), method="bilinear")


def _restrict_2x(v: jnp.ndarray) -> jnp.ndarray:
    """The *exact* adjoint of ``_prolong_2x``, via autodiff (not a
    separately hand-derived formula) -- guarantees ``R = P^T`` exactly,
    which is what makes the Galerkin-coarsened operator ``R . A . P``
    provably symmetric whenever ``A`` is, with zero risk of a hand-
    derived-transpose mismatch bug. ``(nx,nz) -> (ceil(nx/2), nz/2)``."""
    nx, nz = v.shape
    nx_c, nz_c = (nx + 1) // 2, nz // 2
    _, vjp_fn = jax.vjp(lambda vc: _prolong_2x(vc, nx, nz), jnp.zeros((nx_c, nz_c), dtype=v.dtype))
    return vjp_fn(v)[0]


def _weighted_jacobi_smooth(matvec, diag, x, b, n_iter, omega=2.0 / 3.0):
    def step(x, _):
        r = b - matvec(x)
        return x + omega * r / diag, None

    x, _ = jax.lax.scan(step, x, None, length=n_iter)
    return x


def _brute_force_diagonal_2d(matvec, shape: tuple[int, int]) -> jnp.ndarray:
    """Exact diagonal of a 2D matvec via one probe per grid point (vmap'd)
    -- only used at coarse multigrid levels, where this is cheap; the
    fine level uses the far more efficient 4-color
    ``_variational_diagonal_from_matvec`` instead (safe there because the
    true operator's reach is confirmed bounded to +-1)."""
    nx, nz = shape
    n = nx * nz
    basis = jnp.eye(n, dtype=jnp.float64).reshape(n, nx, nz)
    columns = jax.vmap(lambda e: matvec(e).reshape(-1))(basis)
    return jnp.diagonal(columns).reshape(nx, nz)


def _build_mg_levels(matvec0, diag0, shape, max_level, coarsest_size):
    """Precomputes the whole multigrid level hierarchy *once* (matvec and
    Jacobi diagonal at every intermediate level; a Cholesky factorization
    -- not just the assembled matrix -- at the coarsest level), instead
    of rebuilding it inside every single preconditioner application. An
    earlier version built ``matvec_c``/``diag_c``/the coarsest dense
    solve fresh on every call to ``M(r)`` (i.e. every CG iteration) --
    functionally correct but wasteful, since none of it depends on the
    residual being preconditioned; confirmed to make a full CG solve here
    take minutes instead of seconds. Returns a list of per-level dicts;
    the last entry has ``"chol"`` (the Cholesky factor) instead of
    ``"diag"``.
    """
    levels = []
    matvec, diag, nx, nz = matvec0, diag0, shape[0], shape[1]
    level = 0
    while True:
        if level >= max_level or nx * nz <= coarsest_size:
            # Coarsest level: precompute a Cholesky factorization instead
            # of a fresh dense solve per application -- see docstring
            # above. A is PSD, not PD (a Dirichlet-derived null space
            # spread across combinations of coordinates, not aligned
            # with individual zero-diagonal rows -- confirmed directly:
            # a 1152x1152 coarse operator here had a genuine
            # 10-dimensional null space); regularized with a small
            # *uniform* shift (scaled to the operator's own trace, so
            # it's scale-invariant) rather than trying to identify
            # individual null directions.
            n = nx * nz
            basis = jnp.eye(n, dtype=jnp.float64).reshape(n, nx, nz)
            A = jax.vmap(lambda e: matvec(e).reshape(-1))(basis)
            eps = 1e-10 * jnp.trace(A) / n
            A = A + eps * jnp.eye(n, dtype=A.dtype)
            L = jnp.linalg.cholesky(A)
            levels.append({"matvec": matvec, "chol": L, "shape": (nx, nz)})
            return levels

        levels.append({"matvec": matvec, "diag": diag, "shape": (nx, nz)})
        matvec_prev, nx_prev, nz_prev = matvec, nx, nz
        matvec = lambda vc, mv=matvec_prev, nxp=nx_prev, nzp=nz_prev: _restrict_2x(mv(_prolong_2x(vc, nxp, nzp)))
        nx, nz = (nx + 1) // 2, nz // 2
        level += 1
        diag = _brute_force_diagonal_2d(matvec, (nx, nz))
        diag = jnp.where(jnp.abs(diag) < 1e-300, 1.0, diag)


def _apply_v_cycle(levels, idx, x, b, n_smooth, omega):
    """Applies the V-cycle using the precomputed ``levels`` hierarchy
    (``_build_mg_levels``) -- no rebuilding, just smoothing/transfer/
    triangular-solve arithmetic. No explicit Dirichlet-position masking
    anywhere in here (unlike the fine-level callers elsewhere in this
    module) -- deliberately: ``matvec`` (built from ``energy_functional``)
    already structurally returns exactly 0 at Dirichlet positions for any
    input, and ``b`` is 0 there by the same construction, so residuals
    and corrections are already naturally 0 at those positions without
    any extra intervention. An earlier version added its own ad-hoc
    coarse-level Dirichlet mask (restricting the fine mask via a crude
    "any child is Dirichlet" OR) and clamped residuals/corrections
    against it -- this silently zeroed out coarse cells that were only
    *partially* Dirichlet-influenced, breaking the Galerkin coarsening's
    own symmetry (confirmed empirically: ~2% <x,My> vs <y,Mx> mismatch)
    and causing CG to diverge when used as a preconditioner. Removed.
    """
    level = levels[idx]
    matvec = level["matvec"]
    if "chol" in level:
        nx, nz = level["shape"]
        y = jax.scipy.linalg.solve_triangular(level["chol"], b.reshape(-1), lower=True)
        x_flat = jax.scipy.linalg.solve_triangular(level["chol"].T, y, lower=False)
        return x_flat.reshape(nx, nz)

    diag = level["diag"]
    nx, nz = level["shape"]
    x = _weighted_jacobi_smooth(matvec, diag, x, b, n_smooth, omega)
    r = b - matvec(x)
    r_c = _restrict_2x(r)

    e_c = _apply_v_cycle(levels, idx + 1, jnp.zeros_like(r_c), r_c, n_smooth, omega)

    x = x + _prolong_2x(e_c, nx, nz)
    x = _weighted_jacobi_smooth(matvec, diag, x, b, n_smooth, omega)
    return x


def build_multigrid_preconditioner(
    C: jnp.ndarray,
    geometry: Geometry,
    shape: tuple[int, int, int],
    is_dirichlet: jnp.ndarray | None = None,
    dirichlet_value: jnp.ndarray | float = 0.0,
    max_level: int = 2,
    n_smooth: int = 2,
    coarsest_size: int = 64,
    omega: float = 2.0 / 3.0,
):
    """Builds a per-y-plane geometric-multigrid V-cycle preconditioner
    function ``M(r) -> approx A^{-1} r``, usable directly as
    ``jax.scipy.sparse.linalg.cg``'s ``M`` argument -- the multigrid
    alternative to ``build_variational_diagonal``'s plain Jacobi
    preconditioner (task #60), still combined with the same matrix-free
    CG solve (unlike "banded", this doesn't replace CG, it accelerates
    it). ``max_level`` caps the number of coarsenings (each halving both
    grid dimensions); ``coarsest_size`` additionally stops coarsening
    once a level's unknown count drops to or below it (whichever limit
    is hit first), where the coarsest level is solved directly (dense).
    """
    nx, ny, nz = shape
    if is_dirichlet is None:
        is_dirichlet = jnp.broadcast_to(dirichlet_x_boundary_mask(nx, geometry.mxg), shape)
    zeros_plane = jnp.zeros((nx, 1, nz), dtype=C.dtype)

    plane_levels = []
    for y in range(ny):
        C_y = C[:, y : y + 1, :]
        is_dirichlet_y = is_dirichlet[:, y : y + 1, :]
        geometry_y = dataclasses.replace(
            geometry,
            dx=geometry.dx[:, y : y + 1, :], dz=geometry.dz[:, y : y + 1, :],
            g11=geometry.g11[:, y : y + 1, :], g13=geometry.g13[:, y : y + 1, :],
            g33=geometry.g33[:, y : y + 1, :], J=geometry.J[:, y : y + 1, :],
        )
        grad_H_y = jax.grad(
            lambda v: energy_functional(v, C_y, zeros_plane, geometry_y, is_dirichlet_y, dirichlet_value)
        )
        matvec_y_2d = lambda v2d, g=grad_H_y: g(v2d.reshape(nx, 1, nz)).reshape(nx, nz)
        diag_y_2d = _variational_diagonal_from_matvec(
            lambda v, g=grad_H_y: g(v), (nx, 1, nz)
        ).reshape(nx, nz)
        is_dirichlet_y_2d = is_dirichlet_y.reshape(nx, nz)
        diag_y_2d = jnp.where(is_dirichlet_y_2d, 1.0, diag_y_2d)

        plane_levels.append(
            _build_mg_levels(matvec_y_2d, diag_y_2d, (nx, nz), max_level, coarsest_size)
        )

    def M(r):
        results = []
        for y in range(ny):
            x_y = _apply_v_cycle(
                plane_levels[y], 0, jnp.zeros_like(r[:, y, :]), r[:, y, :], n_smooth, omega,
            )
            results.append(x_y)
        return jnp.stack(results, axis=1)

    return M


# --- Chebyshev polynomial preconditioning (task #62): a fifth alternative,
# tried after banded Cholesky (task #59) and multigrid (task #60) both
# turned out to be dominated on GPU by a sequential dependency chain
# (banded's forward/back substitution; multigrid's coarsest-level solve).
# Chebyshev sidesteps that failure mode entirely: applying a fixed-degree
# polynomial p_k(A) as a preconditioner needs only repeated matvecs and
# elementwise vector arithmetic -- the exact same operation the "variational"
# method's own matvec already does efficiently, no dense/banded solve or
# per-plane loop anywhere. It also runs on the *whole* (nx,ny,nz) domain in
# one call (unlike multigrid's per-plane Python loop), since matvec/vector
# ops are already correct across the whole block-diagonal-in-y domain.
#
# Getting a numerically *stable* implementation took real care (validated
# on synthetic SPD systems before use here, see PARITY.md's task #62 entry):
# (1) the "recursive alpha/beta" textbook form of Chebyshev iteration is
# numerically unstable for wide eigenvalue ranges -- switched to the
# stable form that tracks the actual Chebyshev polynomial values T_k(sigma)
# via their own 3-term recurrence, then derives the per-step coefficient
# from a ratio of consecutive T_k values. (2) A "safely conservative"
# (deliberately tiny) lambda_min, or a lambda_max estimated by iterative
# means (power iteration) without a safety margin, both caused catastrophic
# numerical blow-up at high degree -- any true eigenvalue landing just
# outside the assumed [lambda_min, lambda_max] range gets amplified
# *exponentially* by the Chebyshev polynomial, and power iteration's own
# lambda_max estimate is a slight underestimate by construction. Fixed by
# computing *exact* eigenvalue bounds via jnp.linalg.eigvalsh on the same
# per-plane dense assembly banded Cholesky already uses (same O(n^3) cost
# order as that method's own setup, not a new expense) -- excluding the
# identity-fixed Dirichlet eigenvalues from the search -- plus a small
# safety margin on lambda_max for floating-point robustness.


def _chebyshev_apply(matvec, b, lambda_min, lambda_max, degree, x0=None):
    """The numerically stable Chebyshev semi-iterative method (see module
    note above): tracks the scalar Chebyshev polynomial values ``c_k =
    T_k(sigma)`` via their own 3-term recurrence (bounded, stable) rather
    than a recursively-updated step-size ratio (confirmed unstable for
    wide eigenvalue ranges). Solves ``A x = b`` approximately, starting
    from ``x0`` (defaults to all-zero -- the preconditioner-application use
    case, task #62). Task #65's standalone solver passes a real ``x0`` for
    warm-starting; note this recurrence has no residual-based stopping
    criterion at all (fixed ``degree`` iterations, unconditionally) --
    unlike CG, there's no adaptive correction if ``degree``/eigenvalue
    bounds are off, by design (removing any per-iteration convergence
    check is exactly what removes the per-iteration global reduction --
    see task #65's module note)."""
    theta = (lambda_max + lambda_min) / 2.0
    delta = (lambda_max - lambda_min) / 2.0
    sigma = theta / delta

    if x0 is None:
        x0 = jnp.zeros_like(b)
    r0 = b - matvec(x0)
    x1 = x0 + r0 / theta

    def step(carry, _):
        x_prev, x_curr, c_prev, c_curr = carry
        r_curr = b - matvec(x_curr)
        c_next = 2.0 * sigma * c_curr - c_prev
        omega = 2.0 * sigma * c_curr / c_next
        x_next = omega * (x_curr - x_prev + r_curr / theta) + x_prev
        return (x_curr, x_next, c_curr, c_next), None

    init = (x0, x1, jnp.asarray(1.0, dtype=b.dtype), jnp.asarray(sigma, dtype=b.dtype))
    (_, x_final, _, _), _ = jax.lax.scan(step, init, None, length=max(degree - 1, 0))
    return x_final


def required_chebyshev_degree(lambda_min: float, lambda_max: float, tol: float) -> int:
    """Task #81: classical Chebyshev semi-iteration error bound --
    ``||e_k|| <= 2*rho^k/(1+rho^(2k)) * ||e_0||``, ``rho =
    (sqrt(kappa)-1)/(sqrt(kappa)+1)``, ``kappa = lambda_max/lambda_min``.
    Solves for the smallest ``k`` with ``2*rho^k <= tol`` (a slightly
    conservative but standard estimate, ignoring the
    ``1/(1+rho^(2k)) <= 1`` factor). Since ``lambda_min``/``lambda_max``
    are computed *exactly* (not estimated -- see ``compute_laplacian_
    eigenvalue_bounds``), this is a real, usable a priori estimate of the
    iteration count needed, not a guess -- used both to set the fixed
    ``degree`` for ``solve_laplacian_variational_chebyshev`` (task #65,
    originally derived ad hoc in ``bench_standalone_chebyshev.py``, now
    promoted here as a real, importable function) and to scale the
    adaptive solver's own ``chunk_degree``/``max_degree`` defaults (task
    #81) so convergence-check frequency scales sensibly with problem
    difficulty instead of using a fixed constant regardless of ``kappa``.
    """
    kappa = lambda_max / lambda_min
    sqrt_kappa = math.sqrt(kappa)
    rho = (sqrt_kappa - 1.0) / (sqrt_kappa + 1.0)
    if rho <= 0:
        return 1
    k = math.log(tol / 2.0) / math.log(rho)
    return max(int(math.ceil(k)), 1)


def _chebyshev_apply_adaptive(
    matvec, b, lambda_min, lambda_max, tol, atol, chunk_degree=20, max_degree=20000, x0=None,
):
    """Task #78: residual-based adaptive version of ``_chebyshev_apply`` --
    runs until convergence (or ``max_degree``), instead of always running
    exactly a fixed ``degree`` steps regardless of whether that's too few
    (silently under-converged, task #65's own known risk) or too many
    (wasted matvecs once already converged).

    Removing *every* per-step convergence check is what made the plain
    fixed-degree version reduction-free (see ``_chebyshev_apply``'s own
    docstring) -- checking convergence every single step would reintroduce
    exactly the per-iteration ``vdot`` reduction task #65 was built to
    avoid. This keeps most of that benefit by checking only once per
    ``chunk_degree``-sized block (the same "restart" granularity
    ``lineax.GMRES``/this project's own CG already use elsewhere) via an
    outer ``jax.lax.while_loop`` around an inner fixed-length
    ``jax.lax.scan`` -- ``degree-1`` chunks-worth of reduction-free
    matvecs, one reduction per chunk, not per matvec.

    Correctness of chunking relies on the recurrence's own state
    ``(x_prev, x_curr, c_prev, c_curr)`` being a genuine Markov state (the
    next step is fully determined by it, independent of how many steps
    already elapsed) -- confirmed by inspection of ``_chebyshev_apply``'s
    own ``step`` function, so running two chunks back-to-back gives
    exactly the same trajectory as one long scan of the combined length.

    Returns ``(x_final, degree_used)`` -- unlike the fixed-degree version,
    the actual iteration count is now data-dependent and worth returning
    for diagnostics (matching ``cg_with_count``'s own convention
    elsewhere in this project).
    """
    theta = (lambda_max + lambda_min) / 2.0
    delta = (lambda_max - lambda_min) / 2.0
    sigma = theta / delta

    if x0 is None:
        x0 = jnp.zeros_like(b)
    r0 = b - matvec(x0)
    x1 = x0 + r0 / theta

    bs = jnp.vdot(b, b).real
    atol2 = jnp.maximum(atol**2, tol**2 * bs)

    def step(carry, _):
        x_prev, x_curr, c_prev, c_curr = carry
        r_curr = b - matvec(x_curr)
        c_next = 2.0 * sigma * c_curr - c_prev
        omega = 2.0 * sigma * c_curr / c_next
        x_next = omega * (x_curr - x_prev + r_curr / theta) + x_prev
        return (x_curr, x_next, c_curr, c_next), None

    def run_chunk(carry):
        carry_out, _ = jax.lax.scan(step, carry, None, length=chunk_degree)
        return carry_out

    def cond_fn(loop_state):
        _, k, converged = loop_state
        return (~converged) & (k < max_degree)

    def body_fn(loop_state):
        carry, k, _ = loop_state
        carry = run_chunk(carry)
        x_curr = carry[1]
        r = b - matvec(x_curr)
        rs = jnp.vdot(r, r).real
        converged = rs <= atol2
        return carry, k + chunk_degree, converged

    init_carry = (x0, x1, jnp.asarray(1.0, dtype=b.dtype), jnp.asarray(sigma, dtype=b.dtype))
    r1 = b - matvec(x1)
    converged0 = jnp.vdot(r1, r1).real <= atol2
    final_carry, final_k, _ = jax.lax.while_loop(
        cond_fn, body_fn, (init_carry, jnp.asarray(1, dtype=jnp.int32), converged0)
    )
    return final_carry[1], final_k


def _plane_eigenvalue_bounds(matvec, is_dirichlet_2d, shape):
    """Exact eigenvalue bounds of the (confirmed SPD, on the free/
    non-Dirichlet subspace) 2D per-plane operator, via a dense assembly
    (reusing the same basis-probe pattern as ``factorize_laplacian_
    variational_banded``) and ``jnp.linalg.eigvalsh``. The identity fix
    at Dirichlet rows/cols (needed for a well-posed dense matrix, same
    convention as the banded method) introduces an artificial eigenvalue
    at exactly 1.0 -- excluded from the search via ``is_dirichlet_2d``'s
    own free/fixed split, not a numerical threshold guess."""
    nx, nz = shape
    n = nx * nz
    basis = jnp.eye(n, dtype=jnp.float64).reshape(n, nx, nz)
    A = jax.vmap(lambda e: matvec(e).reshape(-1))(basis)
    # Free-subspace selection via a static numpy boolean mask (this runs
    # eagerly at setup time, not JIT-traced, so the mask itself is plain
    # numpy) so the Dirichlet identity-fix rows/cols never enter the
    # spectrum at all, rather than filtering eigenvalues by a threshold --
    # `A[np.ix_(...)]` fancy-indexes the *jax* array in place (no
    # np.asarray round-trip), and the eigendecomposition itself uses
    # jnp.linalg.eigvalsh (not np.linalg.eigvalsh) so the whole O(n^3)
    # dense eigendecomposition runs on-device (cuSOLVER on GPU) instead
    # of forcing a CPU-only NumPy fallback. Same exact computation (still
    # no power-iteration approximation, see module note above for why
    # that's unsafe), just not paying for it on the CPU.
    is_free = ~np.asarray(is_dirichlet_2d).reshape(-1)
    A_free = A[np.ix_(is_free, is_free)] if is_free.any() else A
    eigs_free = jnp.linalg.eigvalsh(A_free)
    return float(eigs_free[0]), float(eigs_free[-1])


def compute_laplacian_eigenvalue_bounds(
    C: jnp.ndarray,
    geometry: Geometry,
    shape: tuple[int, int, int],
    is_dirichlet: jnp.ndarray | None = None,
    dirichlet_value: jnp.ndarray | float = 0.0,
    lambda_max_safety: float = 1.05,
) -> tuple[float, float]:
    """Exact global ``[lambda_min, lambda_max]`` of the energy-functional
    operator (shared by ``build_chebyshev_preconditioner``, task #62, and
    ``build_chebyshev_solver``, task #65 -- factored out so both use
    identical, once-validated eigenvalue-bound logic rather than two
    independently-maintained copies). Computed *exactly* per plane (not
    estimated by power iteration -- see module note above for why that's
    unsafe) then combined into a single global bound: the operator is
    exactly block-diagonal in y (see module docstring), so its full
    spectrum is exactly the union of each plane's own spectrum.
    """
    nx, ny, nz = shape
    if is_dirichlet is None:
        is_dirichlet = jnp.broadcast_to(dirichlet_x_boundary_mask(nx, geometry.mxg), shape)
    zeros_plane = jnp.zeros((nx, 1, nz), dtype=C.dtype)

    lambda_min_global = float("inf")
    lambda_max_global = 0.0
    for y in range(ny):
        C_y = C[:, y : y + 1, :]
        is_dirichlet_y = is_dirichlet[:, y : y + 1, :]
        geometry_y = dataclasses.replace(
            geometry,
            dx=geometry.dx[:, y : y + 1, :], dz=geometry.dz[:, y : y + 1, :],
            g11=geometry.g11[:, y : y + 1, :], g13=geometry.g13[:, y : y + 1, :],
            g33=geometry.g33[:, y : y + 1, :], J=geometry.J[:, y : y + 1, :],
        )
        grad_H_y = jax.grad(
            lambda v: energy_functional(v, C_y, zeros_plane, geometry_y, is_dirichlet_y, dirichlet_value)
        )
        matvec_y_2d = lambda v2d, g=grad_H_y: g(v2d.reshape(nx, 1, nz)).reshape(nx, nz)
        lmin_y, lmax_y = _plane_eigenvalue_bounds(
            matvec_y_2d, is_dirichlet_y.reshape(nx, nz), (nx, nz)
        )
        lambda_min_global = min(lambda_min_global, lmin_y)
        lambda_max_global = max(lambda_max_global, lmax_y)

    lambda_max_global *= lambda_max_safety
    return lambda_min_global, lambda_max_global


def _lanczos_eigenvalue_bounds(
    matvec, is_dirichlet_2d: jnp.ndarray, shape: tuple[int, int], num_iters: int = 100,
    key: jax.Array | None = None,
) -> tuple[float, float]:
    """Matrix-free extreme-eigenvalue estimate of a (confirmed SPD) 2D
    per-plane operator via ``num_iters`` steps of the Lanczos algorithm --
    the matrix-free alternative to ``_plane_eigenvalue_bounds``'s dense
    ``jnp.linalg.eigvalsh`` assembly (task #102, 2026-07-12), needed
    because that assembly's ``O(n^2)`` memory (a full ``n x n`` dense
    matrix, ``n = nx*nz`` per plane) is intractable on grids much larger
    than this project's W7-X/small production grids -- confirmed directly:
    a 32GB allocation attempt (63488x63488 float64) on the Helios grid's
    per-plane size crashed with an out-of-memory error
    (``run_scaling_comparison_helios.py``, job 2868101).

    Builds a Krylov subspace via the standard 3-term Lanczos recurrence
    (structurally the same kind of fixed-length ``jax.lax.scan`` this
    module already uses for ``_chebyshev_apply``'s own semi-iteration --
    only matvecs and ``O(n)`` vector arithmetic, no dense assembly at
    all), then diagonalizes the resulting small ``num_iters x num_iters``
    tridiagonal matrix (``jnp.linalg.eigvalsh`` on a ~50x50 matrix is
    trivial, unlike the full per-plane operator) to get Ritz values --
    excellent estimates of the true operator's extreme eigenvalues for an
    SPD matrix, converging in far fewer iterations than plain power
    iteration extracts per matvec (Lanczos effectively does power
    iteration within a whole growing subspace, not a single vector).

    Dirichlet handling: rather than reproducing ``_plane_eigenvalue_
    bounds``'s "identity-fix the dense matrix, then exclude the resulting
    artificial eigenvalue" trick (which needs a materialized matrix to
    even express), this exploits ``energy_functional``'s own structure
    directly -- ``phi_full = jnp.where(is_dirichlet, dirichlet_value,
    phi)`` inside it means ``matvec``'s output is *exactly zero* at every
    Dirichlet position for *any* input (the gradient of a value pinned to
    a constant, w.r.t. that same input position, is structurally zero).
    So starting the Lanczos recurrence from a vector already zeroed at
    Dirichlet positions keeps the *entire* Krylov sequence confined to
    the free subspace by induction (each new Lanczos vector is built only
    from vectors already zero there, plus a matvec output that's zero
    there too) -- no explicit projection needed inside the loop itself,
    unlike the dense method's post-hoc masking.

    **Safety margin is the caller's responsibility, and non-negotiable**:
    like power iteration (see this module's own note above,
    "power iteration ... without a safety margin ... caused catastrophic
    numerical blow-up"), Lanczos Ritz values are a systematic
    *underestimate* of the true spectral spread in exact arithmetic (the
    interlacing property: true lambda_min <= Ritz_min <= ... <= Ritz_max
    <= true lambda_max) -- an eigenvalue landing just outside the assumed
    ``[lambda_min, lambda_max]`` interval gets amplified *exponentially*
    by ``_chebyshev_apply``'s polynomial. Validated against the exact
    dense bounds on the real curved W7-X grid before trusting this on any
    grid too large for that exact method to even run (see
    ``compute_laplacian_eigenvalue_bounds_lanczos``'s own docstring for
    the validated safety-margin defaults and the actual numbers).
    """
    nx, nz = shape
    if key is None:
        key = jax.random.PRNGKey(0)
    v0 = jax.random.normal(key, (nx, nz), dtype=jnp.float64)
    v0 = jnp.where(is_dirichlet_2d, 0.0, v0)
    v0 = v0 / jnp.linalg.norm(v0)

    V_init = jnp.zeros((num_iters, nx, nz), dtype=v0.dtype).at[0].set(v0)
    alphas_init = jnp.zeros((num_iters,), dtype=v0.dtype)
    betas_init = jnp.zeros((num_iters,), dtype=v0.dtype)

    def step(carry, i):
        V, alphas, betas = carry
        v_curr = V[i]
        w = matvec(v_curr)
        alpha = jnp.vdot(v_curr, w)
        w = w - alpha * v_curr
        # Full (double) reorthogonalization against every Lanczos vector
        # built so far -- the plain 3-term recurrence (2026-07-12: this
        # module's own first version) loses orthogonality after enough
        # iterations, especially on harder-conditioned operators; this
        # was confirmed necessary empirically, not theoretically --
        # produced a spurious *negative* Ritz value (a mathematical
        # impossibility for a confirmed-SPD operator) on one real Helios
        # y-plane without it (task #102's own follow-up investigation).
        # Unwritten future slots of ``V`` are exactly zero (from
        # initialization), so summing over the whole array needs no
        # explicit ``i``-dependent masking. Cost is ``O(num_iters)`` extra
        # work per step (``O(num_iters^2)`` total per plane) -- still
        # utterly negligible next to the ``O(n^2)`` memory this function
        # exists to avoid.
        coeffs = jnp.einsum("kij,ij->k", V, w)
        w = w - jnp.einsum("k,kij->ij", coeffs, V)
        coeffs2 = jnp.einsum("kij,ij->k", V, w)
        w = w - jnp.einsum("k,kij->ij", coeffs2, V)
        beta = jnp.linalg.norm(w)
        safe_beta = jnp.where(beta > 1e-300, beta, 1.0)
        v_next = jnp.where(beta > 1e-300, w / safe_beta, v_curr)
        alphas = alphas.at[i].set(alpha)
        betas = betas.at[i].set(beta)
        # Clamped index: on the last iteration this harmlessly overwrites
        # V[i] instead of writing out of bounds -- V's post-loop contents
        # are never read again (only alphas/betas feed the tridiagonal
        # eigenproblem below), so this has no effect on the result.
        V = V.at[jnp.minimum(i + 1, num_iters - 1)].set(v_next)
        return (V, alphas, betas), None

    (_, alphas, betas), _ = jax.lax.scan(
        step, (V_init, alphas_init, betas_init), jnp.arange(num_iters)
    )

    off_diag = betas[:-1]
    T = jnp.diag(alphas) + jnp.diag(off_diag, k=1) + jnp.diag(off_diag, k=-1)
    eigs = jnp.linalg.eigvalsh(T)
    return float(eigs[0]), float(eigs[-1])


def compute_laplacian_eigenvalue_bounds_lanczos(
    C: jnp.ndarray,
    geometry: Geometry,
    shape: tuple[int, int, int],
    is_dirichlet: jnp.ndarray | None = None,
    dirichlet_value: jnp.ndarray | float = 0.0,
    num_iters: int = 100,
    lambda_min_safety: float = 0.8,
    lambda_max_safety: float = 1.2,
    key: jax.Array | None = None,
) -> tuple[float, float]:
    """Matrix-free ``[lambda_min, lambda_max]`` of the energy-functional
    operator, via ``_lanczos_eigenvalue_bounds`` per plane -- the large-
    grid-safe alternative to ``compute_laplacian_eigenvalue_bounds``'s
    exact dense assembly (task #102, 2026-07-12). Same per-plane/
    block-diagonal-in-y combination logic as that function; use this one
    instead whenever the per-plane size (``nx*nz``) is too large for a
    dense ``O(n^2)``-memory eigendecomposition to fit in GPU memory.

    **Validated directly against the exact dense bounds on the real
    curved W7-X grid** (``diag_lanczos_eigenvalue_bounds.py``): exact
    ``lambda_min=8.5872e+02``/``lambda_max=1.3352e+06`` (``kappa~1555``).
    A sweep of ``num_iters`` (10 to 120) showed ``lambda_max`` converges
    to a safe (containing) estimate quickly (already safe by
    ``num_iters=20``, ratio ~1.14 vs exact), but ``lambda_min`` converges
    much more slowly and from *above* (matching Lanczos's own interlacing
    property -- Ritz_min is always >= the true minimum) -- ``num_iters=50``
    was still **unsafe** (``lambda_min`` ratio 1.10, i.e. too high, margin
    included) despite passing on ``lambda_max``; safety was only reached
    at ``num_iters=80`` (ratio 0.894) and comfortably so at ``num_iters=
    120`` (ratio 0.814). The default here (``100``) is chosen from that
    sweep, not a guess -- and since timing is dominated by one-time JIT
    compile (~3-4s, roughly flat from 10 to 120 iterations, not by the
    iteration count itself), there is essentially no cost to preferring
    more iterations for safety margin. The default safety
    margins (``0.8``/``1.2``, wider than ``compute_laplacian_eigenvalue_
    bounds``'s own ``1.05`` on ``lambda_max`` alone) exist *because*
    Lanczos Ritz values are an approximation, not the exact spectrum
    that function computes -- see ``_lanczos_eigenvalue_bounds``'s own
    docstring for why an insufficient margin here risks the same
    catastrophic Chebyshev blow-up plain power iteration caused
    previously in this project.
    """
    nx, ny, nz = shape
    if is_dirichlet is None:
        is_dirichlet = jnp.broadcast_to(dirichlet_x_boundary_mask(nx, geometry.mxg), shape)
    zeros_plane = jnp.zeros((nx, 1, nz), dtype=C.dtype)

    lambda_min_global = float("inf")
    lambda_max_global = 0.0
    for y in range(ny):
        C_y = C[:, y : y + 1, :]
        is_dirichlet_y = is_dirichlet[:, y : y + 1, :]
        geometry_y = dataclasses.replace(
            geometry,
            dx=geometry.dx[:, y : y + 1, :], dz=geometry.dz[:, y : y + 1, :],
            g11=geometry.g11[:, y : y + 1, :], g13=geometry.g13[:, y : y + 1, :],
            g33=geometry.g33[:, y : y + 1, :], J=geometry.J[:, y : y + 1, :],
        )
        grad_H_y = jax.grad(
            lambda v: energy_functional(v, C_y, zeros_plane, geometry_y, is_dirichlet_y, dirichlet_value)
        )
        matvec_y_2d = lambda v2d, g=grad_H_y: g(v2d.reshape(nx, 1, nz)).reshape(nx, nz)
        plane_key = None if key is None else jax.random.fold_in(key, y)
        lmin_y, lmax_y = _lanczos_eigenvalue_bounds(
            matvec_y_2d, is_dirichlet_y.reshape(nx, nz), (nx, nz), num_iters=num_iters, key=plane_key,
        )
        if lmin_y <= 0.0:
            raise ValueError(
                f"compute_laplacian_eigenvalue_bounds_lanczos: plane y={y} produced a "
                f"non-positive Ritz value ({lmin_y:.4e}) for a confirmed-SPD operator -- "
                f"a mathematical impossibility in exact arithmetic, signaling either "
                f"insufficient num_iters (currently {num_iters}) or a genuine loss-of-"
                f"orthogonality bug, not a value safe to silently clamp or continue with "
                f"(see this function's own docstring on why an under-margined bound risks "
                f"catastrophic downstream Chebyshev blow-up). Try a larger num_iters."
            )
        lambda_min_global = min(lambda_min_global, lmin_y)
        lambda_max_global = max(lambda_max_global, lmax_y)

    lambda_min_global *= lambda_min_safety
    lambda_max_global *= lambda_max_safety
    return lambda_min_global, lambda_max_global


def build_chebyshev_preconditioner(
    C: jnp.ndarray,
    geometry: Geometry,
    shape: tuple[int, int, int],
    is_dirichlet: jnp.ndarray | None = None,
    dirichlet_value: jnp.ndarray | float = 0.0,
    degree: int = 10,
    lambda_max_safety: float = 1.05,
):
    """Builds a Chebyshev-polynomial preconditioner ``M(r) -> p_k(A) r``
    (task #62) for use as ``solve_laplacian_variational``'s
    ``preconditioner=`` argument -- the third alternative after Jacobi
    (task #56) and multigrid (task #60), and the first that needs no
    per-plane loop or dense/banded solve at solve time (only matvecs and
    elementwise vector arithmetic, run once across the whole domain).
    """
    lambda_min_global, lambda_max_global = compute_laplacian_eigenvalue_bounds(
        C, geometry, shape, is_dirichlet, dirichlet_value, lambda_max_safety
    )
    if is_dirichlet is None:
        nx = shape[0]
        is_dirichlet = jnp.broadcast_to(dirichlet_x_boundary_mask(nx, geometry.mxg), shape)

    zeros_full = jnp.zeros(shape, dtype=C.dtype)
    grad_H_full = jax.grad(
        lambda v: energy_functional(v, C, zeros_full, geometry, is_dirichlet, dirichlet_value)
    )
    matvec_full = lambda v: grad_H_full(v)

    def M(r):
        return _chebyshev_apply(matvec_full, r, lambda_min_global, lambda_max_global, degree)

    return M


def solve_laplacian_variational_chebyshev(
    Omega: jnp.ndarray,
    C: jnp.ndarray,
    geometry: Geometry,
    is_dirichlet: jnp.ndarray | None = None,
    dirichlet_value: jnp.ndarray | float = 0.0,
    x0: jnp.ndarray | None = None,
    degree: int = 200,
    lambda_min: float | None = None,
    lambda_max: float | None = None,
    lambda_max_safety: float = 1.05,
) -> jnp.ndarray:
    """Solves the same equation as ``solve_laplacian_variational`` (task
    #56), but with pure Chebyshev semi-iteration (task #65) as the *entire*
    solve -- no CG wrapper at all, unlike ``build_chebyshev_preconditioner``
    (task #62), which nests a low-degree Chebyshev application inside CG's
    own outer loop.

    Motivation: CG's outer loop -- regardless of which preconditioner runs
    inside it -- does two ``vdot``-based global reductions every single
    iteration (for ``alpha``/``beta``), a genuine "wait for the whole
    domain before proceeding" synchronization point every step. Chebyshev
    semi-iteration needs none of that: ``_chebyshev_apply``'s recurrence
    uses only fixed scalar coefficients derived once from
    ``[lambda_min, lambda_max]``, so its entire ``degree``-step loop is
    matvecs and elementwise vector arithmetic with no reduction of any
    kind, all fused into one ``jax.lax.scan``.

    The real cost of removing CG's adaptive, residual-driven step
    directions: this recurrence has no way to notice or correct a bad
    ``degree``/eigenvalue-bound choice mid-solve (see ``_chebyshev_apply``'s
    docstring) -- ``degree`` must be picked generously enough up front
    (unlike the degree-~10-20 used when Chebyshev is only a preconditioner
    *inside* CG, since here it alone is responsible for reaching the target
    accuracy, not just improving CG's search direction).

    ``lambda_min``/``lambda_max`` are accepted directly (reuse
    ``compute_laplacian_eigenvalue_bounds``'s one-time result across every
    call, exactly like ``diagonal``/``preconditioner`` are reused elsewhere
    in this module) -- computed fresh here only as a fallback for direct/
    standalone use.
    """
    if is_dirichlet is None:
        nx = Omega.shape[0]
        is_dirichlet = jnp.broadcast_to(dirichlet_x_boundary_mask(nx, geometry.mxg), Omega.shape)

    if lambda_min is None or lambda_max is None:
        # Matrix-free (task #102), not the dense per-plane eigendecomposition --
        # that OOMs at large per-plane sizes (nx*nz), confirmed task #202 via
        # seed_chebyshev_warm_start's call into this exact fallback.
        lambda_min, lambda_max = compute_laplacian_eigenvalue_bounds_lanczos(
            C, geometry, Omega.shape, is_dirichlet, dirichlet_value, lambda_max_safety=lambda_max_safety
        )

    grad_H = jax.grad(
        lambda v: energy_functional(v, C, Omega, geometry, is_dirichlet, dirichlet_value)
    )
    zeros = jnp.zeros_like(Omega)
    c = grad_H(zeros)
    matvec = lambda v: grad_H(v) - c
    b = -c
    if x0 is None:
        x0 = zeros

    solution = _chebyshev_apply(matvec, b, lambda_min, lambda_max, degree, x0=x0)
    return jnp.where(is_dirichlet, dirichlet_value, solution)


def solve_laplacian_variational_chebyshev_adaptive(
    Omega: jnp.ndarray,
    C: jnp.ndarray,
    geometry: Geometry,
    is_dirichlet: jnp.ndarray | None = None,
    dirichlet_value: jnp.ndarray | float = 0.0,
    x0: jnp.ndarray | None = None,
    tol: float = 1e-8,
    atol: float = 1e-12,
    chunk_degree: int | None = None,
    max_degree: int | None = None,
    chunk_fraction: float = 0.1,
    max_degree_safety: float = 3.0,
    lambda_min: float | None = None,
    lambda_max: float | None = None,
    lambda_max_safety: float = 1.05,
) -> tuple[jnp.ndarray, jnp.ndarray]:
    """Task #78/#81: same equation/method as ``solve_laplacian_
    variational_chebyshev``, but runs until the residual actually
    satisfies ``tol``/``atol`` (or ``max_degree`` is hit) instead of
    always running exactly ``degree`` steps -- see ``_chebyshev_apply_
    adaptive``'s own docstring for the chunked-reduction design that
    keeps this mostly reduction-free. Returns ``(phi, degree_used)``.

    Directly answers task #65's own flagged risk: the fixed-``degree``
    version fails silently if ``degree`` turns out to be too small for a
    given grid's condition number (no error, just an under-converged
    answer) -- this version can't silently under-converge (it keeps
    going, up to ``max_degree``) and doesn't waste matvecs once already
    converged either.

    ``chunk_degree``/``max_degree`` (task #81, both default ``None``):
    rather than fixed constants regardless of problem difficulty, both
    default to being *derived* from ``required_chebyshev_degree``'s exact-
    eigenvalue-based a priori estimate ``ideal_degree`` -- ``chunk_degree
    = max(ideal_degree * chunk_fraction, 1)`` (check convergence roughly
    every tenth of the theoretically-expected iteration count, by
    default) and ``max_degree = ideal_degree * max_degree_safety`` (a
    safety margin above the theoretical estimate, not an unbounded
    guess). This makes convergence-check frequency scale sensibly with
    ``kappa`` automatically: an easy (small-``kappa``) problem checks
    often in absolute terms, a hard (large-``kappa``) one checks
    proportionally less often per matvec but still every ~10% of its own,
    much larger, expected iteration count -- keeping the same relative
    reduction-avoidance benefit either way. Explicit ``chunk_degree``/
    ``max_degree`` values still override this when given.
    """
    if is_dirichlet is None:
        nx = Omega.shape[0]
        is_dirichlet = jnp.broadcast_to(dirichlet_x_boundary_mask(nx, geometry.mxg), Omega.shape)

    if lambda_min is None or lambda_max is None:
        # Matrix-free (task #102), not the dense per-plane eigendecomposition --
        # that OOMs at large per-plane sizes (nx*nz), confirmed task #202 via
        # seed_chebyshev_warm_start's call into this exact fallback.
        lambda_min, lambda_max = compute_laplacian_eigenvalue_bounds_lanczos(
            C, geometry, Omega.shape, is_dirichlet, dirichlet_value, lambda_max_safety=lambda_max_safety
        )

    if chunk_degree is None or max_degree is None:
        ideal_degree = required_chebyshev_degree(lambda_min, lambda_max, tol)
        if chunk_degree is None:
            chunk_degree = max(int(round(ideal_degree * chunk_fraction)), 1)
        if max_degree is None:
            max_degree = max(int(math.ceil(ideal_degree * max_degree_safety)), chunk_degree)

    grad_H = jax.grad(
        lambda v: energy_functional(v, C, Omega, geometry, is_dirichlet, dirichlet_value)
    )
    zeros = jnp.zeros_like(Omega)
    c = grad_H(zeros)
    matvec = lambda v: grad_H(v) - c
    b = -c
    if x0 is None:
        x0 = zeros

    solution, degree_used = _chebyshev_apply_adaptive(
        matvec, b, lambda_min, lambda_max, tol, atol,
        chunk_degree=chunk_degree, max_degree=max_degree, x0=x0,
    )
    return jnp.where(is_dirichlet, dirichlet_value, solution), degree_used
