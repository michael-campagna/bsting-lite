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

import jax.numpy as jnp

from bsting_rf.config.normalization import Normalization
from bsting_rf.physics.boundary_x import XBoundaryCondition

_VALID_VORTICITY_METHODS = ("dense", "banded", "chebyshev", "dense_fixed_krylov", "relax")


@dataclass(frozen=True)
class DriftConfig:
    enable_diamagnetic_drift: bool = False
    enable_exb_drift: bool = False


@dataclass(frozen=True)
class PhiBoundaryCondition:
    """One radial (X) boundary's condition for vorticity's phi Laplacian
    solve -- generalizes real hermes-3's own ``sheath_boundary``/
    ``phi_boundary_relax`` vorticity.cxx options (task #130-#134,
    2026-07-13), which apply SYMMETRICALLY to both the inner and outer
    boundary. This project instead allows each side to be configured
    independently (a genuine generalization beyond what real hermes-3
    itself supports -- per explicit user request) via
    ``RunConfig.vorticity_phi_boundary_inner``/``_outer``.

    - ``"zero"`` (default, matches real hermes-3's own default when
      neither `sheath_boundary` nor `phi_boundary_relax` is set):
      Dirichlet(0) at the boundary face -- this project's own established
      default since vorticity was first ported.
    - ``"sheath"`` (real hermes-3's ``sheath_boundary=true``): Dirichlet
      at a Te-dependent j=0-sheath potential,
      ``sheathmult * z_average(Te)`` at the boundary-adjacent real column
      (``sheathmult = log(0.5*sqrt(1/(Me_over_Mp*pi)))``, using the
      electron mass ratio) -- see ``physics/vorticity.py::
      sheath_phi_boundary_value``.
    - ``"relax"`` (real hermes-3's ``phi_boundary_relax=true``): the real
      C++ relaxes the boundary value toward a Neumann-consistent target
      over ``phi_boundary_timescale``, using a DISCRETE per-rhs()-call
      exponential weight based on actual elapsed simulation time between
      consecutive calls. This has no continuous-time ODE equivalent under
      diffrax's own adaptive sub-stepping (a call may land at an
      intermediate stage time, not just a real accepted step) -- ported
      here as a REINTERPRETATION: a genuine relaxation ODE,
      ``d(phi_boundary)/dt = (target - phi_boundary) / timescale``, using
      an auxiliary State field, mirroring ``physics/relax_potential.py``'s
      own already-established pattern for exactly this situation (a real,
      physically-motivated smoothing, not invented fake dynamics -- see
      that module's own docstring). Not a bit-for-bit port of the C++'s
      literal discrete-event formula; see
      ``physics/vorticity.py::relax_phi_boundary_ddt``'s own docstring.
    """

    mode: str = "zero"  # "zero" | "sheath" | "relax"
    # Normalized time (real C++ default: phi_boundary_timescale=1e-4 seconds,
    # divided by this run's own Omega_ci to normalize -- pass the correct
    # value directly here, no BOUT.inp loader wiring for this yet).
    relax_timescale: float | None = None


@dataclass(frozen=True)
class FixedFractionRadiationConfig:
    """One ``fixed_fraction_<curve>`` component instance (fixed_fraction_
    radiation.hxx) -- a fixed-fraction-impurity coronal-equilibrium
    radiated-power sink on the electron energy equation. ``curve`` is a key
    into ``physics/fixed_fraction_radiation.py::COOLING_CURVES`` (e.g.
    "carbon", "argon", "hutchinson_carbon"). Multiple instances (e.g.
    carbon + neon together) are supported via ``RunConfig.
    fixed_fraction_radiation``'s tuple, matching how real hermes-3 lets you
    list several ``fixed_fraction_<curve>`` components together.
    """

    curve: str
    fraction: float
    multiplier: float = 1.0  # real C++'s R_multiplier, default 1.0
    name: str = ""  # for diagnostics only, matches the BOUT.inp section name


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
    # Method of Manufactured Solutions (real BOUT-dev's Solver::mms/
    # mms_initialise, solver.cxx -- see PARITY.md's 2026-07-16 MMS-harness
    # entry for the full research writeup). ``mms=True`` alone only means
    # "this is an MMS run" for bsting_rf's own purposes (which fields get a
    # solution=-based error diagnostic in the test harness); unlike real
    # BOUT-dev, it does NOT itself change how source= is applied -- see
    # SpeciesConfig.density_solution's docstring for why bsting_rf's
    # single-add source architecture needs no separate "add_mms_sources"
    # step. ``mms_initialise`` (defaults to ``mms``, matching the real C++
    # default) makes config/loader.py::load_initial_state seed each field
    # from its solution= expression at t=0 instead of function=.
    mms: bool = False
    mms_initialise: bool | None = None  # None -> defaults to `mms`, see above

    def __post_init__(self):
        if self.mms_initialise is None:
            object.__setattr__(self, "mms_initialise", self.mms)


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
    # fixed_fraction_ions.cxx (task #124-#127, 2026-07-13): this species'
    # density = fixed_fraction * electron density every step -- an
    # algebraic closure, structurally identical to quasineutral above (not
    # a transport equation). See physics/fixed_fraction_ions.py. Mutually
    # exclusive with evolve_density/quasineutral on the same species.
    fixed_fraction: float | None = None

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
    # neutral_mixed.cxx's neutral_conduction/neutral_viscosity (both real
    # default *off*, added task #122, 2026-07-13) -- parallel+perpendicular
    # heat conduction/viscosity for the neutral fluid, see physics/
    # neutral_mixed.py's module docstring. Only meaningful when
    # neutral_mixed=True.
    neutral_mixed_conduction: bool = False
    neutral_mixed_viscosity: bool = False

    anomalous_D: float | None = None
    anomalous_chi: float | None = None
    anomalous_nu: float | None = None
    # hermes-3's per-species component *choice* between anomalous_
    # diffusion_3d.cxx (default here, the real non-orthogonal FCI operator
    # every real example uses) and the older anomalous_diffusion.cxx (2D
    # z-averaged, tokamak-style -- physics/anomalous_diffusion.py). Same
    # anomalous_D/chi/nu numbers above are interpreted differently by each
    # (full 3D vs DC()-z-averaged before differencing) -- see physics/
    # rhs.py::_apply_anomalous_diffusion.
    anomalous_diffusion_z_averaged: bool = False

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

    # Prescribed particle/pressure source (real hermes-3's `[N{name}]
    # source=`/`[P{name}] source=`, evolve_density.cxx:126-132/evolve_
    # pressure.cxx:135-142) -- a genuine external physics input (e.g. gas
    # fueling, heating), not a solver-tuning knob, so it's NOT one of the
    # things this port is entitled to silently drop. Normalized by the
    # loader (config/loader.py::_build_species_config) via Nnorm*Omega_ci
    # (density) / QE*Nnorm*Tnorm*Omega_ci (pressure) -- the same source_
    # normalisation the real C++ divides by -- then added as the seed
    # value of working[name]["density_source"]/["pressure_source"] in
    # physics/rhs.py::_build_working_species, so every other physics term's
    # own contribution still adds on top of it exactly as before. `None`
    # (default) means no prescribed source, matching real hermes-3's own
    # `source = 0.0` default when the key is absent.
    density_source: float | None = None
    pressure_source: float | None = None
    # ``[NV{name}] source=`` -- unlike density_source/pressure_source above,
    # real evolve_momentum.cxx has NO source= concept at all in normal
    # physics mode (confirmed from source; _SOURCE_NORM deliberately has no
    # "NV" entry for exactly this reason). The only mechanism that ever
    # applies this key is real BOUT-dev's MMS-only ``Solver::
    # add_mms_sources`` (see this class's own MMS docstring below) -- so
    # config/loader.py only populates this when the species has
    # ``mms=true``, and always RAW (no normalization exists to undo, unlike
    # density_source/pressure_source's real-physics case).
    momentum_source: float | None = None

    # MMS support (real hermes-3's ``[N{name}]``/``[P{name}]``/
    # ``[NV{name}]`` ``solution=``/``disable_ddt=``, and evolve_momentum.cxx's
    # ``[NV{name}] isMMS=`` -- see SolverConfig.mms's docstring and
    # PARITY.md's 2026-07-16 entry). ``*_solution`` is the exact manufactured
    # solution field (same units/normalization as the state variable itself,
    # evaluated the same way ``function=`` is -- no extra source_norm
    # scaling), used by config/loader.py::load_initial_state when
    # ``RunConfig.solver.mms_initialise`` is set, and by the MMS test
    # harness to compute ``E_<field> = state - solution`` for the
    # convergence-order check. Real BOUT-dev re-evaluates ``solution=`` at
    # the live simulation time on every dump (Solver::calculate_mms_error);
    # every real hermes-3 FCI/stellarator MMS test's own ``solution=``
    # expression is static in space only (confirmed by grepping every
    # ``tests/integrated/*-fci`` BOUT.inp for a bare ``t`` token -- none
    # found), so a single field evaluated once at load time (t=0) is exact,
    # not an approximation, for every test this project actually runs.
    #
    # ``*_disable_ddt`` zeroes that field's own ddt at the very end of
    # rhs.py's per-species finalize (evolve_density.cxx/evolve_pressure.cxx/
    # evolve_momentum.cxx all do exactly this, unconditionally, right before
    # returning -- not a "freeze at solution=" mechanism, just "this
    # component's physics doesn't drive this field"; net ddt is whatever
    # density_source/pressure_source ends up being from source=, which is
    # `0` in every disable_ddt=true field this project's tests use).
    #
    # Real hermes-3's species-level ``mms=`` (evolve_density.cxx/evolve_
    # pressure.cxx/evolve_tracedensity.cxx: `if (isMMS) final_source = 0.0;`)
    # zeroes those components' own normalized-and-added copy of source= so
    # only BOUT-dev's Solver::add_mms_sources (solver.cxx:1562-1579) --
    # which adds source= completely RAW, with NO source_normalisation
    # division -- ends up applying it. bsting_rf has no second addition
    # (density_source/pressure_source are seeded from source= exactly once,
    # config/loader.py::_build_species_config), but the raw-vs-normalized
    # DISTINCTION is still physically real and must be reproduced: an MMS
    # species' source= is stored UNNORMALIZED (see loader.py's
    # is_species_mms logic) rather than divided by Nnorm*Omega_ci/
    # QE*Nnorm*Tnorm*Omega_ci like a real physical source= is. (Correction,
    # task #149, 2026-07-16: an earlier version of this comment claimed the
    # flag was a pure double-add guard and thus a structural no-op here --
    # wrong; dividing 1D-density-fci's real source=2.2847e-5*cos(y) by
    # Nnorm*Omega_ci~1e26 silently produced a ~1e-31 phantom source and a
    # 0% MMS convergence order until this was caught.)
    #
    # ``momentum_mms`` (real key: ``[NV{name}] isMMS=true``) is a genuinely
    # different mechanism -- it swaps evolve_momentum's advection
    # discretization from the flux-limited/dissipative ``FV::Div_par_fvv``
    # to the plain analytic ``Div_par(NV*V)`` (BOUT-dev's single-argument
    # ``Coordinates::Div_par``, i.e. operators/parallel.py::div_par_single)
    # -- the limiter/dissipation terms aren't smooth enough for clean MMS
    # convergence order. See physics/evolve_momentum.py.
    density_solution: jnp.ndarray | None = None
    pressure_solution: jnp.ndarray | None = None
    momentum_solution: jnp.ndarray | None = None
    density_disable_ddt: bool = False
    pressure_disable_ddt: bool = False
    momentum_disable_ddt: bool = False
    momentum_mms: bool = False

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
    # hydrogen_charge_exchange.cxx, cross-isotope case (e.g. h + d+ -> h+
    # + d) -- see physics/hydrogen_charge_exchange.py::
    # hydrogen_charge_exchange_cross_isotope and physics/rhs.py::
    # _apply_charge_exchange_cross_isotope. Applied to every ordered pair
    # of distinct-AA (neutral, ion) SpeciesConfig groups (this project's
    # isotope proxy) -- a no-op unless the config has species spanning
    # more than one AA. Independent of include_charge_exchange (the
    # same-isotope case above); both can be on together.
    include_charge_exchange_cross_isotope: bool = False
    # recycling_fci.cxx, target-recycling branch only -- see
    # physics/recycling.py and physics/rhs.py::_apply_target_recycling.
    # Needs include_sheath_boundary_parallel=True (reads its ion boundary
    # overrides). Per-ion opt-in is SpeciesConfig.recycle_multiplier.
    include_target_recycling: bool = False
    # fixed_fraction_radiation.hxx (task #124-#127, 2026-07-13) -- one
    # entry per fixed_fraction_<curve> component instance, see
    # FixedFractionRadiationConfig's own docstring. Each subtracts a
    # coronal-equilibrium radiated-power term from electron energy_source.
    fixed_fraction_radiation: tuple[FixedFractionRadiationConfig, ...] = ()
    # Self-consistent Phi (physics/vorticity.py) -- when True, phi is solved
    # from state["fields"]["vorticity"] every rhs() call instead of being a
    # prescribed external input; supersedes drift.enable_exb_drift's
    # "prescribed phi" mode (see physics/rhs.py's module docstring). Fixed
    # real hermes-3 defaults (diamagnetic=true, diamagnetic_polarisation=
    # true, exb_advection=true/simplified) -- not independently toggled.
    include_vorticity: bool = False
    vorticity_average_atomic_mass: float = 1.0
    # Radial (X) boundary condition for phi's own Laplacian solve --
    # PhiBoundaryCondition's own docstring for the three modes and the
    # independent-per-side generalization beyond real hermes-3 (task
    # #130-#134, 2026-07-13). Both default to "zero", this project's own
    # long-established default (matches real hermes-3's own default when
    # neither sheath_boundary nor phi_boundary_relax is set) -- every
    # currently-validated real FCI/stellarator example uses this.
    vorticity_phi_boundary_inner: PhiBoundaryCondition = field(default_factory=PhiBoundaryCondition)
    vorticity_phi_boundary_outer: PhiBoundaryCondition = field(default_factory=PhiBoundaryCondition)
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
    # uses. Consolidated to five production choices (task #109, 2026-07-12
    # -- see solve_phi's own docstring for the full rationale and for three
    # additional research/validation-only methods still directly callable
    # on solve_phi but not wired here): "dense" (default), "banded",
    # "chebyshev", "dense_fixed_krylov", "relax". RunConfig.validate()
    # rejects any other string when include_vorticity is set.
    #
    # "dense": the BOUT-dev-ported, hermes-3-matching discretization -- use
    # this for any hermes-3 validation. vorticity_gmres_* above are its own
    # GMRES controls when no precomputed factorization is available.
    vorticity_laplacian_method: str = "dense"
    # "banded" (task #59): the energy-functional/matrix-free discretization
    # (operators/laplacian.py's variational family), solved via a
    # precomputed banded Cholesky factorization -- exact for that
    # discretization, no per-call iterative solve at all.
    # vorticity_banded_bandwidth=None uses factorize_laplacian_variational_
    # banded's own default (2*nz, safely covering periodic-z wraparound).
    vorticity_banded_bandwidth: int | None = None
    # "chebyshev" (task #65/#78/#97): same discretization as "banded", but
    # standalone Chebyshev semi-iteration instead of an exact factorization
    # -- cheap, matrix-free, scales to large grids. Always runs until the
    # residual actually satisfies vorticity_chebyshev_tol/atol (or
    # vorticity_chebyshev_max_degree is hit), never a bare fixed degree.
    # Deliberately its own tolerance, not shared with "dense"'s GMRES
    # controls (task #104): a direct sweep on the real curved W7-X grid
    # found chebyshev's own accuracy vs "dense" is completely dominated by
    # the discretization's own ~0.94% face-averaging floor, not residual
    # precision -- tightening past ~1e-4 buys negligible accuracy for real
    # extra time, so the default here is looser than "dense"'s own.
    vorticity_chebyshev_tol: float = 1e-4
    vorticity_chebyshev_atol: float = 1e-8
    # Warm-starting "chebyshev" across rhs() calls (task #104/#110,
    # 2026-07-12, DEFAULT ON): phi is not part of State for any solve-based
    # method (unlike "relax"'s own phi1), so warm-starting needs an
    # auxiliary State field (physics/state.py::add_phi_guess,
    # physics/state.py::seed_chebyshev_warm_start seeds it once at t=0)
    # tracking the exact solve via a fast relaxation at a hardcoded
    # epsilon=100 (physics/rhs.py::_CHEBYSHEV_WARM_START_EPSILON -- task
    # #112: comfortably inside the confirmed-safe plateau found across
    # task #106/#107's sweeps (epsilon=1 to 1e4, all within ~1% of each
    # other), with two more orders of magnitude of margin from the ~0.3
    # edge where stiffness sets in than epsilon=1.0 has, at effectively
    # the same speedup -- zero rejected steps across a 1000x dt0 range and
    # a 5x trajectory-length range on the real W7-X grid), used as
    # chebyshev's own x0 each call instead of zeros.
    #
    # Cross-validated on three grids (task #108): a real net win on both
    # the large W7-X grid (~15-17% faster) and Helios (mean ratio 0.674,
    # i.e. ~33% faster) -- but a consistent ~45-53% SLOWDOWN on the small
    # MMS test grid, across the entire epsilon range tested (job 2868243).
    # The mechanism is a fixed per-call overhead (extra State field, extra
    # ddt) that a cheap/small solve can't amortize -- not a stiffness or
    # accuracy issue (zero rejected steps, identical accuracy in every
    # case). Default True since production grids are the large/expensive
    # case this helps; set False (cold start, identical to pre-task-#104
    # behavior) if profiling shows a regression on your own grid.
    vorticity_chebyshev_warm_start: bool = True
    # Both default to None (task #81): derived automatically from the exact
    # eigenvalue bounds via required_chebyshev_degree, rather than fixed
    # constants -- set explicitly here only to override that.
    vorticity_chebyshev_chunk_degree: int | None = None
    vorticity_chebyshev_max_degree: int | None = None
    # "dense_fixed_krylov" (task #99/#100): "dense"'s own equation and
    # accuracy (not the variational-family discretization "banded"/
    # "chebyshev" use), via a hand-rolled fixed-size Arnoldi/GMRES
    # (vorticity_dense_fixed_krylov_dim, no residual-based stopping) --
    # confirmed diffrax-compatible, unlike the plain GMRES-with-Chebyshev-
    # preconditioner approach that superseded (hangs under diffrax's
    # nested autodiff -- see solve_phi's "dense_preconditioned" entry).
    # Standalone on the real curved grid: closes "chebyshev"'s own ~0.94%
    # gap from "dense" to ~0.012% at dim=30/degree=20, ~35ms/call -- best
    # available accuracy/speed balance among the diffrax-safe iterative
    # methods, though newer/less battle-tested than "chebyshev"/"banded"/
    # "relax".
    vorticity_dense_fixed_krylov_degree: int = 20
    vorticity_dense_fixed_krylov_dim: int = 20
    # "relax" (task #71): a genuinely different method, not another
    # discretization of the instantaneous invert -- see physics/
    # relax_potential.py's module docstring. phi becomes a real State
    # field (physics/state.py::add_phi1), evolved via a pseudo-time
    # relaxation ddt(phi1) rather than solved exactly every rhs() call.
    # Real hermes-3 defaults (relax_potential.cxx): lambda_1=100.0,
    # lambda_2=10000.0, documented lambda_2 > lambda_1.
    vorticity_lambda_1: float = 100.0
    vorticity_lambda_2: float = 10000.0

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
        callers building a ``RunConfig`` by hand may call it too.

        Also rejects a ``vorticity_laplacian_method`` outside the five
        production choices (task #109) when ``include_vorticity`` is set --
        physics/rhs.py's dispatch has no branch for anything else and would
        otherwise silently fall through to the plain "dense" GMRES
        fallback, silently solving a different equation/discretization
        than the string says."""
        from bsting_rf.config.components import check_compatibility

        if self.include_vorticity and self.vorticity_laplacian_method not in _VALID_VORTICITY_METHODS:
            raise ValueError(
                f"vorticity_laplacian_method={self.vorticity_laplacian_method!r} is not one of "
                f"the {len(_VALID_VORTICITY_METHODS)} production choices {_VALID_VORTICITY_METHODS} "
                "(physics/vorticity.py::solve_phi supports a few more as direct, non-production "
                "validated primitives -- see its own docstring)."
            )
        for side, bc in (
            ("vorticity_phi_boundary_inner", self.vorticity_phi_boundary_inner),
            ("vorticity_phi_boundary_outer", self.vorticity_phi_boundary_outer),
        ):
            if bc.mode not in ("zero", "sheath", "relax"):
                raise ValueError(f"{side}.mode={bc.mode!r} is not one of 'zero'/'sheath'/'relax'")
            if bc.mode == "relax" and bc.relax_timescale is None:
                raise ValueError(f"{side}.mode='relax' needs relax_timescale set (got None)")
        check_compatibility(self)
