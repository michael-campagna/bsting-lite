"""X-direction (radial/plasma-edge) boundary conditions on evolved fields
(density/momentum/pressure), ported from BOUT-dev's
``include/boundary_standard.hxx``/``src/mesh/boundary_standard.cxx``.

Found missing 2026-07-06 while validating on a real curved, non-orthogonal
FCI grid (see PARITY.md): bsting_lite had no equivalent of this at all --
every straight-slab test grid used until then never needed it. On a real
grid, FCI's 4-point Hermite stencil for points well inside the interior can
still reach into the x guard cells (field lines shear across x), so these
have to hold real, physically-meaningful values, not BOUT++'s raw
``dirichlet(0)`` default.

In BOUT++, x boundary conditions are applied to the *evolved variables*
(the solver's own state fields) by the ``Solver``, immediately after
unpacking them from its internal state vector and *before* calling the
physics model's ``rhs()`` -- i.e. before any component (``evolve_density``
etc.) ever sees them. ``physics/rhs.py::build_rhs`` replicates this by
calling ``apply_x_boundary`` on each species' density/momentum/pressure at
the very start of its own ``rhs()``, before ``_build_working_species``.

Scope: the boundary operators every real FCI/stellarator example in
hermes-3 actually uses (confirmed by grepping every ``examples/{fci,
stellarator}/*/BOUT.inp``), plus ``free_o2`` (found needed by hermes-3's
own ``tests/integrated/2D-vorticity-inversion-fci``, task #151,
2026-07-16):

- ``dirichlet``/``dirichlet_o2`` -- these are literal synonyms in
  hermes-3's own ``boundary_factory.cxx`` (``add(new BoundaryDirichlet(),
  "dirichlet_o2")``), both ``BoundaryDirichlet``.
- ``neumann``/``neumann_o2``/``neumann_O2`` -- likewise all synonyms for
  ``BoundaryNeumann``.
- ``free_o2`` (``BoundaryFree_O2``): pure 2nd-order extrapolation from the
  interior, no boundary value at all -- ``f[guard] = 2*f[interior_1] -
  f[interior_2]``, applied sequentially outward (each guard cell uses the
  previously-set one), see ``_apply_free_o2_inner``/``_outer``.

Both are transcribed here from ``BoundaryDirichlet::apply``/
``BoundaryNeumann::apply``'s ``CELL_CENTRE`` (non-staggered) branch --
species fields are always cell-centred, so the staggered-grid branches
(``CELL_XLOW`` etc.) are irrelevant and not ported. Only ``mxg == 2`` (this
project's only guard width so far) is implemented; BOUT++'s own formulas
generalize to other widths but nothing here is exercised at width != 2.

Value convention: hermes-3's boundary value is a `FieldGenerator` that can
in principle depend on (x, y, z, t); every real example found until task
#151/#152 (2026-07-17, the real ``2D-*-anomalous-fci`` MMS tests'
``dirichlet_o2(`Nh+:solution`)``, genuinely z-varying) only ever used a
plain numeric constant, so ``XBoundaryCondition.value`` was originally a
plain float. It's now ``float | jnp.ndarray`` -- ``config/boundary_
parser.py::parse_boundary_condition`` returns a plain float whenever the
expression happens to be spatially uniform (the common case, kept as a
float rather than a degenerate constant array), and an array (evaluated at
the real boundary-row (x, y, z) grid coordinates, one value per (y, z)
point -- confirmed from BOUT-dev's own ``BoundaryDirichlet::apply``
non-staggered branch: the generator is evaluated once per (y, z) at the
*first* (near) guard cell's own x, and that same z-dependent value is
reused verbatim for every guard cell in the boundary's width, not
re-evaluated per guard-cell depth) only when it's genuinely non-uniform.
Either way, ``_apply_dirichlet_inner``/``_outer``/``_apply_neumann_inner``/
``_outer`` below need no change at all -- ``f[mxg]`` is already a plain
``(ny, nz)`` array at this dataclass's use sites, and ordinary broadcasting
handles a scalar or an ``(ny, nz)``-shaped ``value`` identically.

Region convention: "inner" = the low-x guard cells (``x = 0 .. mxg-1``,
BOUT++'s "core" boundary, ``bx = -1``); "outer" = the high-x guard cells
(``x = nx-mxg .. nx-1``, BOUT++'s "sol"/"all" boundary, ``bx = +1``) --
matches every real FCI/stellarator example's ``bndry_core``/``bndry_all``
split (no separatrix on these grids, so there's exactly one inner and one
outer x edge, not the tokamak core/sol/pf three-way split).
"""

from __future__ import annotations

from dataclasses import dataclass

import jax.numpy as jnp


@dataclass(frozen=True)
class XBoundaryCondition:
    kind: str = "dirichlet"  # "dirichlet" | "neumann" | "free_o2"
    value: float | jnp.ndarray = 0.0  # unused (and meaningless) for "free_o2"


def _apply_dirichlet_inner(f: jnp.ndarray, mxg: int, val: float) -> jnp.ndarray:
    # f[mxg-1] = 2*val - f[mxg]; f[mxg-2] = val (BoundaryDirichlet::apply,
    # CELL_CENTRE, bx=-1).
    f = f.at[mxg - 1].set(2.0 * val - f[mxg])
    f = f.at[mxg - 2].set(val)
    return f


def _apply_dirichlet_outer(f: jnp.ndarray, mxg: int, val: float) -> jnp.ndarray:
    nx = f.shape[0]
    # f[nx-mxg] = 2*val - f[nx-mxg-1]; f[nx-mxg+1] = val (bx=+1).
    f = f.at[nx - mxg].set(2.0 * val - f[nx - mxg - 1])
    f = f.at[nx - mxg + 1].set(val)
    return f


def _apply_neumann_inner(f: jnp.ndarray, dx: jnp.ndarray, mxg: int, val: float) -> jnp.ndarray:
    # delta = bx * dx[guard1] = -dx[mxg-1] (BoundaryNeumann::apply, CELL_CENTRE).
    delta = -dx[mxg - 1]
    f = f.at[mxg - 1].set(f[mxg] + delta * val)
    f = f.at[mxg - 2].set(f[mxg + 1] + 3.0 * delta * val)
    return f


def _apply_neumann_outer(f: jnp.ndarray, dx: jnp.ndarray, mxg: int, val: float) -> jnp.ndarray:
    nx = f.shape[0]
    delta = dx[nx - mxg]
    f = f.at[nx - mxg].set(f[nx - mxg - 1] + delta * val)
    f = f.at[nx - mxg + 1].set(f[nx - mxg - 2] + 3.0 * delta * val)
    return f


def _apply_free_o2_inner(f: jnp.ndarray, mxg: int) -> jnp.ndarray:
    # BoundaryFree_O2::apply, CELL_CENTRE, bx=-1: f[xi] = 2*f[xi+1] -
    # f[xi+2], applied sequentially outward from the interior (i=0 then
    # i=1, each using the PREVIOUS iteration's just-set guard value) --
    # found 2026-07-16 while porting 2D-vorticity-inversion-fci (task
    # #151). Closed form for mxg=2: f[mxg-1] = 2*f[mxg] - f[mxg+1];
    # f[mxg-2] = 2*f[mxg-1] - f[mxg] = 3*f[mxg] - 2*f[mxg+1] (substituting
    # the just-computed f[mxg-1]). Pure 2nd-order extrapolation, no
    # boundary VALUE at all -- unlike dirichlet/neumann.
    new_mxg_minus_1 = 2.0 * f[mxg] - f[mxg + 1]
    f = f.at[mxg - 1].set(new_mxg_minus_1)
    f = f.at[mxg - 2].set(2.0 * new_mxg_minus_1 - f[mxg])
    return f


def _apply_free_o2_outer(f: jnp.ndarray, mxg: int) -> jnp.ndarray:
    nx = f.shape[0]
    # bx=+1: f[xi] = 2*f[xi-1] - f[xi-2], same sequential/cascading pattern.
    new_nx_minus_mxg = 2.0 * f[nx - mxg - 1] - f[nx - mxg - 2]
    f = f.at[nx - mxg].set(new_nx_minus_mxg)
    f = f.at[nx - mxg + 1].set(2.0 * new_nx_minus_mxg - f[nx - mxg - 1])
    return f


def apply_x_boundary_to_ddt(
    ddt_f: jnp.ndarray,
    dx: jnp.ndarray,
    mxg: int,
    inner: XBoundaryCondition,
    outer: XBoundaryCondition,
) -> jnp.ndarray:
    """The other half of replicating BOUT++'s guard-cell handling: real
    BOUT++ never independently time-integrates a guard cell at all -- the
    ``Solver`` excludes them from its own state vector entirely, and
    ``applyBoundary()`` recomputes them fresh from the *current* interior
    values every time a field is unpacked (i.e. on every single ``rhs()``
    evaluation, not just at save points). bsting_lite's design instead makes
    the whole ``(nx, ny, nz)`` array -- guard cells included -- part of
    what diffrax integrates, so without this, a guard cell's saved value
    just drifts under whatever raw ``ddt`` the transport operators happen
    to produce there, which is neither the boundary-condition value nor
    physically meaningful (found 2026-07-16 from a user's own plot
    comparison against real BSTING).

    Fix: differentiate ``apply_x_boundary``'s own guard-cell formulas with
    respect to time. Every one of them is a *linear, time-invariant-value*
    function of the interior state (the boundary ``value`` is a constant
    from BOUT.inp, and ``dx`` is static geometry) -- e.g. dirichlet's
    ``f[mxg-1] = 2*val - f[mxg]`` differentiates to ``ddt[mxg-1] =
    -ddt[mxg]``; neumann's ``f[mxg-1] = f[mxg] + delta*val`` differentiates
    to ``ddt[mxg-1] = ddt[mxg]``. This is *exactly* ``apply_x_boundary``
    itself, called on the ``ddt`` array with the boundary value forced to
    zero (a constant's own time-derivative). Given a state that starts
    boundary-condition-consistent (``load_initial_state`` now applies
    ``apply_x_boundary`` to the initial condition -- see ``config/
    loader.py``), integrating this differentiated-constraint ``ddt``
    keeps it exactly consistent for all ``t`` (the standard index-reduction
    technique for enforcing a linear algebraic constraint on part of an ODE
    state) -- not merely an output-time patch, the actual integrated
    trajectory's guard cells stay correct at every intermediate adaptive
    sub-step too."""
    zero_inner = XBoundaryCondition(kind=inner.kind, value=0.0)
    zero_outer = XBoundaryCondition(kind=outer.kind, value=0.0)
    return apply_x_boundary(ddt_f, dx, mxg, zero_inner, zero_outer)


def apply_x_boundary(
    f: jnp.ndarray,
    dx: jnp.ndarray,
    mxg: int,
    inner: XBoundaryCondition,
    outer: XBoundaryCondition,
) -> jnp.ndarray:
    """Set the x guard cells (``x = 0..mxg-1`` and ``x = nx-mxg..nx-1``) of
    a cell-centred ``(nx, ny, nz)`` field ``f`` per ``inner``/``outer``,
    matching hermes-3/BOUT-dev's real guard-cell values before any
    component reads them. ``dx`` is ``geometry.dx`` (same shape as ``f``;
    only the x-index of each guard cell's own row is used, per BOUT-dev's
    own ``metric->dx(bndry->x, bndry->y, zk)``)."""
    if mxg != 2:
        raise NotImplementedError("apply_x_boundary only implements mxg == 2")

    f = jnp.asarray(f)
    if inner.kind == "dirichlet":
        f = _apply_dirichlet_inner(f, mxg, inner.value)
    elif inner.kind == "neumann":
        f = _apply_neumann_inner(f, dx, mxg, inner.value)
    elif inner.kind == "free_o2":
        f = _apply_free_o2_inner(f, mxg)
    else:
        raise ValueError(f"unsupported x boundary kind: {inner.kind!r}")

    if outer.kind == "dirichlet":
        f = _apply_dirichlet_outer(f, mxg, outer.value)
    elif outer.kind == "neumann":
        f = _apply_neumann_outer(f, dx, mxg, outer.value)
    elif outer.kind == "free_o2":
        f = _apply_free_o2_outer(f, mxg)
    else:
        raise ValueError(f"unsupported x boundary kind: {outer.kind!r}")

    return f
