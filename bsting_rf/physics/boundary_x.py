"""X-direction (radial/plasma-edge) boundary conditions on evolved fields
(density/momentum/pressure), ported from BOUT-dev's
``include/boundary_standard.hxx``/``src/mesh/boundary_standard.cxx``.

Found missing 2026-07-06 while validating on a real curved, non-orthogonal
FCI grid (see PARITY.md): bsting_rf had no equivalent of this at all --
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

Scope: only the two boundary operators every real FCI/stellarator example
in hermes-3 actually uses (confirmed by grepping every ``examples/{fci,
stellarator}/*/BOUT.inp``):

- ``dirichlet``/``dirichlet_o2`` -- these are literal synonyms in
  hermes-3's own ``boundary_factory.cxx`` (``add(new BoundaryDirichlet(),
  "dirichlet_o2")``), both ``BoundaryDirichlet``.
- ``neumann``/``neumann_o2``/``neumann_O2`` -- likewise all synonyms for
  ``BoundaryNeumann``.

Both are transcribed here from ``BoundaryDirichlet::apply``/
``BoundaryNeumann::apply``'s ``CELL_CENTRE`` (non-staggered) branch --
species fields are always cell-centred, so the staggered-grid branches
(``CELL_XLOW`` etc.) are irrelevant and not ported. Only ``mxg == 2`` (this
project's only guard width so far) is implemented; BOUT++'s own formulas
generalize to other widths but nothing here is exercised at width != 2.

Value convention: hermes-3's boundary value is a `FieldGenerator` that can
in principle depend on (x, y, z, t); every real example found only ever
uses a plain numeric constant (``dirichlet_o2(1.0)``, ``neumann_o2(0.0)``,
bare ``neumann`` defaulting to 0.0), so ``XBoundaryCondition.value`` is a
plain float -- extend to a field if a real config ever needs otherwise.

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
    kind: str = "dirichlet"  # "dirichlet" | "neumann"
    value: float = 0.0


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
    else:
        raise ValueError(f"unsupported x boundary kind: {inner.kind!r}")

    if outer.kind == "dirichlet":
        f = _apply_dirichlet_outer(f, mxg, outer.value)
    elif outer.kind == "neumann":
        f = _apply_neumann_outer(f, dx, mxg, outer.value)
    else:
        raise ValueError(f"unsupported x boundary kind: {outer.kind!r}")

    return f
