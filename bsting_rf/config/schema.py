"""bsting_rf run configuration.

Unlike hermes-3's ``[hermes] components = ...`` string (which dynamically
selects and orders a component pipeline at runtime), bsting_rf's physics scope
is fixed and known in advance -- ``physics/rhs.py`` calls each physics term
directly. The only runtime physics on/off switches this config carries are for
drift terms, per the plan's RHS design decision.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

from bsting_rf.config.normalization import Normalization
from bsting_rf.physics.boundary_x import XBoundaryCondition


@dataclass(frozen=True)
class DriftConfig:
    enable_diamagnetic_drift: bool = False
    enable_exb_drift: bool = False


@dataclass(frozen=True)
class SolverConfig:
    backend: str = "diffrax"  # "diffrax" | "custom" -- see integrate/interface.py
    solver: str = "Kvaerno5"  # diffrax solver name, ignored by the custom backend
    t0: float = 0.0
    t1: float = 1.0
    dt0: float = 1e-4
    rtol: float = 1e-5
    atol: float = 1e-8
    max_steps: int = 100_000


@dataclass(frozen=True)
class SpeciesConfig:
    """One species' identity and which of the fixed evolve_*/closure terms
    are active for it -- mirrors hermes-3's ``[name] type = evolve_density,
    ...`` list, resolved once here (when a ``RunConfig`` is built) rather
    than dispatched at runtime. ``physics/rhs.py::build_rhs`` turns a tuple
    of these into a fixed, unrolled sequence of calls to the already-
    validated physics functions -- see its module docstring for the exact
    two-pass ("transform" then "finally") ordering this mirrors from
    ``component_scheduler.cxx``.

    Density/velocity closures are mutually exclusive with independently
    evolving them, matching hermes-3's own component choice per species:
    set ``evolve_density`` XOR ``quasineutral`` (density derived from other
    species' charge density -- e.g. electrons under quasineutrality); set
    ``evolve_momentum`` XOR ``zero_current`` (velocity derived from
    ambipolarity).
    """

    name: str
    charge: float
    AA: float
    is_electron: bool = False

    evolve_density: bool = False
    evolve_momentum: bool = False
    evolve_pressure: bool = False

    quasineutral: bool = False
    zero_current: bool = False

    # hermes-3's ``[name] type = neutral_mixed`` -- a single self-contained
    # component replacing evolve_density/momentum/pressure entirely for
    # this species (see physics/neutral_mixed.py's module docstring for the
    # real formula differences from the ion/electron evolve_* functions).
    # Mutually exclusive with evolve_density/momentum/pressure/quasineutral/
    # zero_current on the same species -- physics/rhs.py::_finally_pass
    # dispatches to physics.neutral_mixed.neutral_mixed() instead of those
    # when this is set. Note: hermes-3's own neutral_mixed.cxx default
    # density_floor is 1e-8, not this dataclass's generic ion/electron
    # default of 1e-5 -- set density_floor explicitly for a neutral_mixed
    # species (see tests/parity/test_neutral_mixed_curved_vs_hermes3.py,
    # which relies on physics/neutral_mixed.py's own 1e-8 default directly).
    neutral_mixed: bool = False

    anomalous_D: float | None = None
    anomalous_chi: float | None = None
    anomalous_nu: float | None = None

    # evolve_pressure.cxx's parallel heat conduction -- see
    # physics/rhs.py::_apply_thermal_conduction. kappa_coefficient=None uses
    # the real C++ default, dispatched by species type (is_electron ->
    # 3.16/sqrt(2), charge==0.0 -> 2.5 (neutral), else -> 3.9 (ion)) --
    # hermes-3 itself dispatches this by name-string (name=="e"/"i"/contains
    # "+"), but this project already partitions species this way everywhere
    # else (see rhs.py's electrons/ions/neutrals lists).
    thermal_conduction: bool = False
    kappa_coefficient: float | None = None
    dissipative: bool = False
    density_floor: float = 1e-5

    # X-direction (radial/plasma-edge) boundary conditions on this species'
    # own evolved fields -- see physics/boundary_x.py. Each is
    # (inner, outer) or None to leave that field's x guard cells untouched
    # (today's behaviour, and every existing test's default -- straight-
    # slab MMS grids never exercise this at all). Applied once per rhs()
    # call, before _build_working_species reads N/NV/P, matching where
    # BOUT++'s own Solver applies them (before the physics model ever runs).
    density_bc: tuple[XBoundaryCondition, XBoundaryCondition] | None = None
    momentum_bc: tuple[XBoundaryCondition, XBoundaryCondition] | None = None
    pressure_bc: tuple[XBoundaryCondition, XBoundaryCondition] | None = None

    # Target (parallel/y-boundary) particle recycling -- see
    # physics/recycling.py. Set on an *ion* species; applied to every
    # (neutral, ion) pair with matching AA, same convention as ionisation/
    # recombination/charge_exchange (physics/rhs.py::_neutral_ion_pairs).
    # None (default) disables recycling for this ion species.
    recycle_multiplier: float | None = None
    recycle_energy_eV: float = 3.0  # real C++ default (target_recycle_energy)


@dataclass(frozen=True)
class RunConfig:
    grid_file: Path
    normalization: Normalization
    drift: DriftConfig = field(default_factory=DriftConfig)
    solver: SolverConfig = field(default_factory=SolverConfig)
    mxg: int = 2  # radial guard cells, matches BOUT++'s default MXG
    species: tuple[str, ...] = ()  # plain names, used only for State's pytree shape

    # Physics wiring for physics/rhs.py::build_rhs -- see SpeciesConfig's
    # docstring. Deliberately separate from `species` (above): that field is
    # the minimal thing State needs (which keys exist); this is everything
    # the actual physics composition needs (charge, AA, active terms, ...).
    species_config: tuple[SpeciesConfig, ...] = ()
    include_collisions: bool = False
    include_sheath_boundary_parallel: bool = False
    include_electron_force_balance: bool = False
    include_sound_speed: bool = False
    # thermal_force.cxx -- bundles hermes-3's independently-toggled
    # electron_ion/ion_ion (both default true in the real C++) behind one
    # flag, matching the simplification already used for include_collisions.
    include_thermal_force: bool = False
    # ion_viscosity.cxx / electron_viscosity.cxx -- parallel-only scope
    # (see physics/{ion,electron}_viscosity.py's module docstrings for what
    # isn't ported and why). Both need include_collisions=True so
    # collision_frequency is populated first.
    include_ion_viscosity: bool = False
    include_electron_viscosity: bool = False
    ion_viscosity_heating: bool = True  # real C++ default
    # amjuel_hyd_ionisation.cxx / amjuel_hyd_recombination.cxx /
    # hydrogen_charge_exchange.cxx (same-isotope case only) -- see
    # physics/rhs.py::_apply_ionisation/_apply_recombination/
    # _apply_charge_exchange. Iterates every (neutral, ion) pair with
    # matching AA (this project's proxy for "same isotope", since species
    # aren't labelled with an isotope letter).
    include_ionisation: bool = False
    include_recombination: bool = False
    include_charge_exchange: bool = False
    # recycling_fci.cxx, target-recycling branch only -- see
    # physics/recycling.py and physics/rhs.py::_apply_target_recycling.
    # Needs include_sheath_boundary_parallel=True (reads its ion boundary
    # overrides). Per-ion opt-in is SpeciesConfig.recycle_multiplier.
    include_target_recycling: bool = False
    # Self-consistent Phi (physics/vorticity.py) -- when True, phi is solved
    # from state["fields"]["vorticity"] every rhs() call instead of being a
    # prescribed external input; supersedes drift.enable_exb_drift's
    # "prescribed phi" mode (see physics/rhs.py's module docstring). Fixed
    # real hermes-3 defaults (diamagnetic=true, diamagnetic_polarisation=
    # true, exb_advection=true/simplified) -- not independently toggled.
    include_vorticity: bool = False
    vorticity_average_atomic_mass: float = 1.0
    # operators/laplacian.py::solve_laplacian's GMRES parameters, exposed
    # here because the right values are genuinely grid-size-dependent: the
    # defaults (tol=1e-10) converge in ~1s on every flat MMS test grid used
    # until 2026-07-06, but the same unpreconditioned GMRES took 30-45+
    # minutes on a real curved grid ~36x larger (fci-example-1's W7-X grid)
    # before being tuned here -- see PARITY.md's 2026-07-06 entry. Looser
    # values trade Laplacian-invert accuracy for wall-clock time, same
    # tradeoff hermes-3 itself makes via its own PETSc rtol/atol/pctype
    # options (this project's Laplacian invert has no preconditioner yet;
    # see the plan's M4 GPU-performance milestone).
    vorticity_gmres_tol: float = 1e-10
    vorticity_gmres_atol: float = 1e-14
    vorticity_gmres_restart: int = 20
    vorticity_gmres_maxiter: int | None = None
    # Which Laplacian-invert discretization physics/vorticity.py::solve_phi
    # uses (task #55): "dense" (default) is the BOUT-dev-ported, hermes-3-
    # matching discretization above, kept exactly as-is for validation
    # against real hermes-3. "variational" is the energy-functional/
    # matrix-free-CG alternative (operators/laplacian.py::solve_laplacian_
    # variational) -- a different (symmetric-by-construction) discretization
    # of the same continuum equation, expected to agree with "dense" to a
    # few significant digits, not machine precision, but with no large
    # dense per-plane factorization closed over by build_rhs (see task #54's
    # diffrax-tracing scaling problem). vorticity_cg_* below are this
    # method's own CG tolerances; vorticity_gmres_* above are ignored when
    # this is "variational".
    vorticity_laplacian_method: str = "dense"
    vorticity_cg_tol: float = 1e-8
    vorticity_cg_atol: float = 1e-12
    vorticity_cg_maxiter: int | None = None

    def validate(self) -> None:
        """Raises ``config.components.IncompatibleComponentsError`` if
        this config has two components set that are genuinely
        incompatible in real hermes-3 (e.g. ``include_electron_force_
        balance`` and ``include_vorticity``) -- see ``config/
        components.py``'s ``INCOMPATIBLE_FLAG_PAIRS`` table, which this
        directly serves the "make sure the RHS composition adjusts
        correctly as more (possibly mutually exclusive) physics is
        added" requirement: a new incompatibility found while porting
        new physics is a one-line table entry there, not a new
        mechanism. Called automatically at the end of ``from_bout_inp``;
        callers building a ``RunConfig`` by hand may call it too."""
        from bsting_rf.config.components import check_compatibility

        check_compatibility(self)
