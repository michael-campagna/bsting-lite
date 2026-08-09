"""State pytree schema.

Mirrors hermes-3's ``state["species"][name][field]`` nesting, but only for
quantities that are genuinely time-integrated (density, momentum, pressure
per species; vorticity). Everything else hermes-3 computes into its shared
`state` each RHS call (velocity, temperature, phi, collision rates, ...) is a
local/intermediate value recomputed inside the RHS pipeline here too, not
part of this pytree -- see physics/rhs.py.

A plain dict of arrays is already a valid JAX pytree, so no custom
registration is needed for v1. All state construction is isolated here so
that upgrading to an `equinox.Module` later (if dict overhead ever matters) is
a one-file change.
"""

from __future__ import annotations

from typing import Any

import jax.numpy as jnp

State = dict[str, Any]


def zeros_like_shape(shape: tuple[int, int, int], species: tuple[str, ...]) -> State:
    """Build a State pytree of zeros for the given species, with no vorticity field.

    Species field sets are not uniform in general (e.g. an electron species
    under quasineutral/zero_current closure carries only pressure, not
    density/momentum) -- callers that need a non-uniform field set per
    species should build the dict directly rather than through this helper.
    """
    z = jnp.zeros(shape)
    return {
        "species": {
            name: {"density": z, "momentum": z, "pressure": z} for name in species
        },
        "fields": {},
    }


def add_vorticity(state: State, shape: tuple[int, int, int]) -> State:
    return {**state, "fields": {**state["fields"], "vorticity": jnp.zeros(shape)}}


def add_phi1(state: State, shape: tuple[int, int, int]) -> State:
    """``phi1`` -- the rescaled, genuinely time-integrated potential
    (``phi1 = lambda_2 * phi``) used by ``vorticity_laplacian_method=
    "relax"`` (``physics/relax_potential.py``, task #71, ported from
    hermes-3's ``relax_potential.cxx``). Only present in ``State`` for
    that method -- every other method computes ``phi`` fresh each call via
    ``physics/vorticity.py::solve_phi`` instead of carrying it as state."""
    return {**state, "fields": {**state["fields"], "phi1": jnp.zeros(shape)}}


def add_phi_boundary_relax(state: State, side: str, ny: int) -> State:
    """``phi_boundary_inner``/``phi_boundary_outer`` -- the genuinely
    time-integrated radial (X) boundary VALUE (shape ``(ny,)``, one per
    y-plane, z-constant) for ``vorticity_phi_boundary_inner``/``_outer``'s
    ``"relax"`` mode (real hermes-3's ``phi_boundary_relax=true``, task
    #132) -- see ``config/schema.py::PhiBoundaryCondition``'s own docstring
    and ``physics/vorticity.py::relax_phi_boundary_ddt``. Only present in
    ``State`` when that side's mode is ``"relax"`` -- every other mode
    computes its boundary value fresh each call
    (``physics/rhs.py::_resolve_phi_boundary_value``) instead of carrying
    it as state. Zero-initialized, matching ``add_phi1``'s own convention;
    callers using ``mode="relax"`` are responsible for calling this (same
    contract as ``add_phi1`` for ``vorticity_laplacian_method="relax"``)."""
    if side not in ("inner", "outer"):
        raise ValueError(f"side must be 'inner' or 'outer', got {side!r}")
    key = f"phi_boundary_{side}"
    return {**state, "fields": {**state["fields"], key: jnp.zeros((ny,))}}


def add_phi_guess(state: State, shape: tuple[int, int, int]) -> State:
    """``phi_guess`` -- an auxiliary, fast-relaxing warm-start seed for
    ``vorticity_laplacian_method="chebyshev"`` (task #104/#110, default on
    via ``config.vorticity_chebyshev_warm_start``).

    Not the physical potential itself -- unlike `phi1` (`relax`'s genuine
    state variable, the *only* source of truth for `phi` in that method),
    `phi` is always still solved *exactly* every `rhs()` call via
    `chebyshev`'s own residual-checked solve; `phi_guess` only supplies
    that solve's starting point (`x0`), tracking the exact solve via a
    fast relaxation `ddt(phi_guess) = (phi_exact - phi_guess) / epsilon`
    (`physics/rhs.py`, hardcoded `epsilon=100`) so consecutive,
    physically-similar `rhs()` calls start from a near-converged guess
    instead of zero. This only allocates the zeroed field -- callers
    driving a real integration should use ``seed_chebyshev_warm_start``
    below instead, which also fills it with a real solve so the first
    `rhs()` call doesn't warm-start from zero.

    Net effect is grid-dependent (see `VORTICITY_SCALING_COMPARISON.md`'s
    task #104-#108 sections): a real win on large/expensive grids
    (large W7-X grid, Helios), a consistent ~45-53% slowdown on the small
    MMS test grid -- set ``config.vorticity_chebyshev_warm_start=False``
    (cold start) if profiling shows a regression on your own grid."""
    return {**state, "fields": {**state["fields"], "phi_guess": jnp.zeros(shape)}}


def seed_chebyshev_warm_start(state: State, geometry, config) -> State:
    """Adds ``phi_guess`` to ``state`` and fills it with a real t=0
    `chebyshev` solve (task #110) -- call once on the initial ``State``
    before starting integration when
    ``config.vorticity_laplacian_method == "chebyshev"`` and
    ``config.vorticity_chebyshev_warm_start`` is set; `rhs()` only ever
    relaxes `phi_guess` toward the exact solve from there (see
    `add_phi_guess`'s own docstring). Seeding with zeros instead (the
    pre-task-#110 default) would make the very first `rhs()` call solve
    from zero anyway, at zero extra cost, so this is not required for
    correctness -- only for warm-starting to actually help from step one."""
    from bsting_lite.physics.vorticity import pi_hat, solve_phi

    shape = state["fields"]["vorticity"].shape
    state = add_phi_guess(state, shape)
    pih0 = pi_hat(
        [
            (state["species"][sp.name]["pressure"], sp.charge, sp.AA)
            for sp in config.species_config
            if sp.charge != 0.0
        ],
        config.vorticity_average_atomic_mass,
    )
    phi0 = solve_phi(
        state["fields"]["vorticity"], pih0, geometry, config.vorticity_average_atomic_mass,
        method="chebyshev", chebyshev_tol=config.vorticity_chebyshev_tol,
        chebyshev_atol=config.vorticity_chebyshev_atol,
    )
    return {**state, "fields": {**state["fields"], "phi_guess": phi0}}


def tree_structure_matches(a: State, b: State) -> bool:
    import jax.tree_util as jtu

    return jtu.tree_structure(a) == jtu.tree_structure(b)
