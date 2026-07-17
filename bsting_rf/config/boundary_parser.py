"""Parses BOUT.inp boundary-condition strings (``bndry_all``/``bndry_core``/
``bndry_xin``/``bndry_xout`` = ``"dirichlet"``/``"dirichlet_o2(1.0)"``/
``"neumann_o2"``/...) into ``physics/boundary_x.py::XBoundaryCondition``.

Scope (confirmed from source + every real FCI/stellarator example's own
BOUT.inp, matching ``physics/boundary_x.py``'s own already-established
scope exactly): ``dirichlet``/``dirichlet_o2`` (``BoundaryDirichlet``),
``neumann``/``neumann_o2``/``neumann_O2`` (``BoundaryNeumann``), and
``free_o2`` (``BoundaryFree_O2``, task #151, 2026-07-16). Other BOUT-dev
boundary operators (``robin``, ``constgradient``, ``zerolaplace``,
``free_o3``, ...) raise a clear error rather than silently mis-parsing.

The optional ``(value)`` argument is evaluated via ``config/
expressions.py``, the same grammar as ``function=``.
``XBoundaryCondition.value`` is a plain scalar (matching ``physics/
boundary_x.py``'s existing scalar-only implementation, and every real
example's own boundary value: ``dirichlet(1.0)``, ``dirichlet_o2(1.0)``,
``neumann_o2(0.0)``) -- a genuinely spatially-varying boundary expression
(confirmed to exist in some non-FCI BOUT-dev examples, e.g.
``neumann(mesh:inv_Ln * ...)``) is out of scope and raises a clear error,
since ``apply_x_boundary`` itself has no spatially-varying-value code path
to receive one. Detected heuristically by evaluating the expression at two
well-separated points and comparing -- not airtight against a pathological
expression that happens to agree at both, but sufficient for catching a
real spatially-varying boundary value by mistake.

Region convention (``bndry_all``/``bndry_core``/``bndry_xin``/
``bndry_xout`` -> inner/outer) is *not* handled here -- that's a per-species
BOUT.inp key-naming question resolved by the caller (``config/loader.py``,
stage 5/6), since it needs to know about a whole species section's set of
boundary keys at once, not just one string.
"""

from __future__ import annotations

import re

from bsting_rf.config.expressions import ResolveFn, evaluate
from bsting_rf.physics.boundary_x import XBoundaryCondition

_KIND_MAP = {
    "dirichlet": "dirichlet",
    "dirichlet_o2": "dirichlet",
    "dirichlet_o1": "dirichlet",
    "neumann": "neumann",
    "neumann_o2": "neumann",
    "neumann_O2": "neumann",
    "neumann_o1": "neumann",
    "free_o2": "free_o2",
}

_PATTERN = re.compile(r"^\s*([A-Za-z_][A-Za-z0-9_]*)\s*(?:\((.*)\))?\s*$")


class BoundaryParseError(ValueError):
    pass


def parse_boundary_condition(text: str, resolve: ResolveFn | None = None) -> XBoundaryCondition:
    match = _PATTERN.match(text)
    if not match:
        raise BoundaryParseError(f"Cannot parse boundary condition {text!r}")
    op_name, value_expr = match.group(1), match.group(2)

    if op_name not in _KIND_MAP:
        raise BoundaryParseError(
            f"Boundary operator '{op_name}' is not supported -- only dirichlet/dirichlet_o2/"
            "neumann/neumann_o2/neumann_O2/free_o2 (see config/boundary_parser.py's module docstring)"
        )
    kind = _KIND_MAP[op_name]

    if value_expr is None or value_expr.strip() == "":
        return XBoundaryCondition(kind=kind, value=0.0)

    value = float(evaluate(value_expr, x=0.0, y=0.0, z=0.0, t=0.0, resolve=resolve))
    probe = float(evaluate(value_expr, x=1.0, y=1.0, z=1.0, t=0.0, resolve=resolve))
    if probe != value:
        raise BoundaryParseError(
            f"Boundary condition value '{value_expr}' appears spatially varying -- "
            "not supported (XBoundaryCondition.value is a plain scalar)"
        )
    return XBoundaryCondition(kind=kind, value=value)
