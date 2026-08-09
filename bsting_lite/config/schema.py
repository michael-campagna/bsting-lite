"""bsting_lite run configuration.

Unlike hermes-3's ``[hermes] components = ...`` string (which dynamically
selects and orders a component pipeline at runtime), bsting_lite's physics scope
is fixed and known in advance -- ``physics/rhs.py`` calls each physics term
directly. The only runtime physics on/off switches this config carries are for
drift terms, per the plan's RHS design decision.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import jax.numpy as jnp

from bsting_lite.config.normalization import Normalization
from bsting_lite.physics.boundary_x import XBoundaryCondition

_VALID_VORTICITY_METHODS = ("dense", "banded", "chebyshev", "dense_fixed_krylov", "relax")
_VALID_SOLVER_BACKENDS = ("diffrax", "custom", "backward_euler")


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
    # "diffrax" (adaptive Kvaerno5, default) | "custom" (fixed-step RK4,
    # integrate/custom_backend.py) | "backward_euler" (adaptive-step,
    # integrate/backward_euler.py -- an L-stable implicit method good for
    # driving stiff systems to a steady state with large steps, at the
    # cost of only first-order truncation-error accuracy along the way).
    # See integrate/interface.py's swappable-backend contract.
    backend: str = "diffrax"
    solver: str = "Kvaerno5"  # diffrax solver name, ignored by the other backends
    t0: float = 0.0
    t1: float = 1.0
    dt0: float = 1e-4
    rtol: float = 1e-5
    atol: float = 1e-8
    max_steps: int = 100_000
    # Method of Manufactured Solutions (real BOUT-dev's Solver::mms/
    # mms_initialise, solver.cxx -- see PARITY.md's 2026-07-16 MMS-harness
    # entry for the full research writeup). ``mms=True`` alone only means
    # "this is an MMS run" for bsting_lite's own purposes (which fields get a
    # solution=-based error diagnostic in the test harness); unlike real
    # BOUT-dev, it does NOT itself change how source= is applied -- see
    # SpeciesConfig.density_solution's docstring for why bsting_lite's
    # single-add source architecture needs no separate "add_mms_sources"
    # step. ``mms_initialise`` (defaults to ``mms``, matching the real C++
    # default) makes config/loader.py::load_initial_state seed each field
    # from its solution= expression at t=0 instead of function=.
    mms: bool = False
    mms_initialise: bool | None = None  # None -> defaults to `mms`, see above
    # integrate/backward_euler.py's opt-in Jacobi preconditioning (task
    # #187) -- see that module's own `integrate()`/`_precondition_residual`
    # docstrings for why it exists (thermal_conduction=true production runs
    # stalling for hours with the previously-unpreconditioned Newton-GMRES
    # solve) and why it's safe as an opt-in default-off flag (a residual
    # rescaling that leaves the converged root exactly unchanged). Ignored
    # by every other backend (diffrax/custom) -- no real hermes-3 analogue,
    # a bsting_lite-only extension key like `backend` itself.
    precondition: bool = False
    precondition_probes: int = 6
    # Task #200 follow-up: which preconditioner build_thermal_conduction_*
    # (physics/rhs.py) provides when `precondition=True`. "diagonal" (the
    # original task #187 estimator) discards y-neighbor coupling entirely --
    # exactly the coupling this project's own ny-resolution-scan investigation
    # (PARITY.md, task #198) found dominates the parallel thermal-conduction
    # term's stiffness. "tridiagonal" (task #200) instead solves the linearized
    # (I - dt*J) system along y directly (operators/tridiag.py's batched Thomas
    # algorithm) -- a bsting_lite-only mechanism, since real hermes-3's own
    # analogous InvertParDiv/InvertParDivCR is `#if not BOUT_USE_METRIC_3D`-
    # guarded and never compiles for FCI/stellarator grids (confirmed from
    # BOUT-dev source), so there is no real-hermes-3 option to port here.
    precondition_mode: str = "diagonal"  # "diagonal" | "tridiagonal"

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
    # neutral_mixed.cxx's own `evolve_momentum=`/`isMMS=` species-level keys
    # (task #151, 2026-07-17) -- distinct from the generic `evolve_momentum`
    # flag above (which is only ever set via a species' `type=` list, never
    # applicable to a neutral_mixed species since that list only ever
    # contains `neutral_mixed` itself). Real C++ default for evolve_momentum
    # here is `true` (unlike the generic ion/electron flag's `false`
    # default, since that one is opt-in via type=). Only meaningful when
    # neutral_mixed=True. See physics/neutral_mixed.py's own docstring.
    neutral_mixed_evolve_momentum: bool = True
    neutral_mixed_isMMS: bool = False
    # neutral_mixed.cxx's own `neutral_lmax=` (real default 0.1 m, i.e.
    # 0.1/rho_s0 normalized) -- None means "use that real default", set
    # from BOUT.inp only when a run overrides it (task #151, 2026-07-17;
    # previously hardcoded at the physics/rhs.py call site, never actually
    # parsed from a BOUT.inp file). Stored here as the raw physical value in
    # meters (not yet divided by rho_s0), matching how `neutral_lmax=` is
    # written in a real BOUT.inp -- physics/rhs.py divides by rho_s0 at the
    # call site, same as the hardcoded default already does.
    neutral_mixed_lmax: float | None = None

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
    # anomalous_diffusion_3d.cxx's/neutral_mixed.cxx's own
    # `use_finite_difference` (real default False): switches from the
    # finite-volume dagp/div_a_grad_perp_fv operator to the plain-central-
    # difference Div_a_Grad_perp_curv (operators/perpendicular.py) -- see
    # physics/anomalous_diffusion_3d.py's module docstring.
    use_finite_difference: bool = False

    # evolve_pressure.cxx's parallel heat conduction -- see
    # physics/rhs.py::_apply_thermal_conduction. kappa_coefficient=None uses
    # the real C++ default, dispatched by species type (is_electron ->
    # 3.16/sqrt(2), charge==0.0 -> 2.5 (neutral), else -> 3.9 (ion)) --
    # hermes-3 itself dispatches this by name-string (name=="e"/"i"/contains
    # "+"), but this project already partitions species this way everywhere
    # else (see rhs.py's electrons/ions/neutrals lists).
    thermal_conduction: bool = False
    kappa_coefficient: float | None = None
    # evolve_pressure.cxx's SOLPS-style flux limiter (task #188): caps the
    # Spitzer-Harm parallel heat flux against the free-streaming flux
    # (`kappa_limit_alpha * N * T * sqrt(T/AA)`), harmonic-averaging
    # kappa_par down wherever Spitzer-Harm would otherwise exceed it.
    # Matches the real C++ default exactly (`-1.0` = off, not `None`-means-
    # dispatch like kappa_coefficient above -- there's no per-species-type
    # default table for this one, just a single hardcoded literal in the
    # source). Real hermes-3's own doc comment: "Typical is 0.2 for
    # electrons, 1 for ions" -- every real FCI/stellarator example in this
    # project's reference set ships it commented-out (off) though.
    kappa_limit_alpha: float = -1.0
    # Task #214: bsting_lite-only opt-in (default False = exact hermes-3
    # parity) porting BOUT-dev's own XZMonotonicHermiteSpline (normally
    # selected globally via mesh:paralleltransform:xzinterpolation:type=
    # monotonichermitespline) to just this species' thermal_conduction
    # term's own kappa_par/T interpolation -- see
    # physics/evolve_pressure.py's docstring for the full derivation. Fixes
    # a confirmed bsting_lite-only divergence (kappa_par floor-clamped to
    # exactly 0 at one isolated point develops a kink that makes the plain
    # cubic spline overshoot to a wrong-signed neighbouring value).
    monotonic_thermal_conduction: bool = False
    dissipative: bool = False
    # Real hermes-3's `[<name>] density_floor=` (evolve_density.cxx:44,
    # `options["density_floor"].withDefault(1e-5)`) -- already a normalized
    # density, matching this field's own default. Wired from BOUT.inp task
    # #183 (2026-07-29): previously this dataclass field existed but was
    # NEVER actually parsed from any BOUT.inp section (silently dropped,
    # UnusedOptionWarning) -- found while investigating why `low_n_diffuse_
    # perp` didn't stabilize a density runaway on the orthofix ("xpoint
    # included") Helios grid: that operator's coefficient (`density_floor /
    # floor(N, 1e-3*density_floor)`) only engages once N approaches
    # density_floor, but the runaway there happens in the 0.001-0.06 range,
    # far above the 1e-5 default -- raising density_floor is a real,
    # faithful hermes-3 knob for exactly this situation, not new physics.
    density_floor: float = 1e-5

    # task #177: real hermes-3's `[<name>] low_n_diffuse_perp=` (evolve_
    # density.cxx:50, evolve_momentum.cxx:35, evolve_pressure.cxx:32) --
    # adds a strong X-Z perpendicular diffusion term to ddt(N)/ddt(NV)/
    # ddt(P) wherever this species' density approaches density_floor, "in
    # order to help prevent negative density regions" (real hermes-3's own
    # comment on the sibling low_n_diffuse flag). Real default False, same
    # here. Previously silently dropped by the loader (UnusedOptionWarning)
    # -- found investigating a real negative-density excursion at a sheath-
    # boundary-adjacent cell in a production Helios run that had explicitly
    # requested this flag (task #176). See operators/perpendicular.py::
    # div_perp_lap_fv_index for the operator itself.
    low_n_diffuse_perp: bool = False

    # task #177 follow-up: real hermes-3's `[<name>] low_p_diffuse_perp=`
    # (evolve_density.cxx:56, evolve_momentum.cxx:37, evolve_pressure.cxx:53)
    # -- sibling flag to low_n_diffuse_perp using the exact same operator,
    # but triggered by/applied via `pressure_floor / floor(P, 1e-3*
    # pressure_floor)` instead of the density-driven coefficient. Real
    # default False, same here. `pressure_floor = density_floor / Tnorm`
    # (real hermes-3's own formula, `density_floor * (1./eV)` with
    # `eV = Tnorm`; computed from `density_floor`/`normalization.Tnorm` at
    # the `rhs.py` call site, not stored as an independent field here since
    # it's fully derived, not itself a real BOUT.inp option).
    low_p_diffuse_perp: bool = False

    # task #190: NOT a real hermes-3 option -- a bsting_lite-only knob on
    # evolve_pressure.cxx:530's own "Term to force evolved P towards N*T
    # ... active when P < 0" restoring term (real hermes-3's own
    # coefficient on this term is implicitly always 1.0, matched by this
    # field's default). Confirmed via a real production-scale run that
    # raising it well above 1.0 (e.g. 20.0) can unblock a Newton/GMRES
    # step-size collapse driven by a negative-pressure excursion *elsewhere*
    # in the domain, even though the term is algebraically inert wherever
    # P >= 0 (see PARITY.md's task #190 entry) -- an opt-in stabilizer, not
    # a fix for the underlying physics causing the negative excursion.
    pressure_floor_relax_rate: float = 1.0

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
    # division -- ends up applying it. bsting_lite has no second addition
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

    # task #178 systematic audit (2026-07-28): real hermes-3's `[<neutral
    # atom species>] K_iz_multiplier=`/`R_ex_multiplier=` (amjuel_hyd_
    # ionisation.hxx:30,34) and `K_rec_multiplier=`/`R_rec_multiplier=`
    # (amjuel_hyd_recombination.hxx:32,36 -- keyed to the SAME neutral-atom
    # species section even though recombination itself runs ion->atom,
    # confirmed from source) -- scale factors on the reaction
    # rate/radiation-loss channels. `physics/amjuel_hyd_ionisation.py`/
    # `amjuel_hyd_recombination.py` already accepted these as
    # rate_multiplier/radiation_multiplier kwargs (defaulting to the real
    # C++ default of 1.0, a no-op), but `physics/rhs.py::_apply_ionisation`/
    # `_apply_recombination` never passed them through -- a silent no-op if
    # a BOUT.inp ever set them. Not used by any real FCI/stellarator
    # example. Real defaults (1.0, i.e. no scaling) match here.
    ionisation_rate_multiplier: float = 1.0
    ionisation_radiation_multiplier: float = 1.0
    recombination_rate_multiplier: float = 1.0
    recombination_radiation_multiplier: float = 1.0

    # task #178 systematic audit (2026-07-28): real hermes-3's `[<neutral
    # atom species>] K_cx_multiplier=` (hydrogen_charge_exchange.hxx:136,
    # keyed to the LHS/"Isotope1" neutral atom of the reaction -- the same
    # `n`/`nA` species physics/rhs.py's _apply_charge_exchange*/
    # _neutral_ion_pairs already resolve, for both the same-isotope and
    # cross-isotope cases). Same "already implemented in physics/hydrogen_
    # charge_exchange.py, never wired" gap as the multipliers above. Real
    # default 1.0 matches here. Not used by any real FCI/stellarator
    # example.
    charge_exchange_rate_multiplier: float = 1.0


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
    # task #178 systematic audit (2026-07-28): real hermes-3's `[collisions]
    # momentum_factor=`/`energy_factor=` (collisions.cxx:47-53) -- global
    # multipliers on top of every pair's own momfac/enfac. `physics/
    # collisions.py::collide` already accepts these (defaulting to the real
    # C++ default of 1.0, a no-op), but `physics/rhs.py::_apply_collisions`
    # never passed them through at any of its 5 collide() call sites -- a
    # silent no-op if set, and (until this fix) also missing from
    # config/loader.py's `_COLLISIONS_IGNORED_KEYS`, so setting either key
    # produced a generic "unrecognized option" warning instead of being
    # read. Not used by any real FCI/stellarator example.
    collisions_momentum_factor: float = 1.0
    collisions_energy_factor: float = 1.0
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
    # task #178 systematic audit (2026-07-28): real hermes-3's
    # `no_neutral_cx_mom_gain=` (hydrogen_charge_exchange.hxx:131, "If true,
    # ion momentum in CX is still lost but not given to the neutrals" --
    # useful for testing the impact of enabling the full neutral momentum
    # equation). In real hermes-3 this is keyed per reaction-COMPONENT-
    # instance (its own literal equation name in components=, e.g.
    # "h + h+ -> h+ + h"), which has no bsting_lite equivalent since this
    # port collapses every same-/cross-isotope reaction instance behind the
    # two include_charge_exchange*/include_charge_exchange_cross_isotope
    # flags above -- exposed here as one global toggle instead, applied to
    # both cases uniformly (a bsting_lite-specific simplification; read from
    # a dedicated `[charge_exchange] no_neutral_cx_mom_gain=` section in
    # config/loader.py, not any literal-reaction-equation section name).
    # `physics/hydrogen_charge_exchange.py` already implements this
    # correctly (both hydrogen_charge_exchange_same_isotope and
    # ..._cross_isotope), it was just never wired from config. Real default
    # False matches here. Not used by any real FCI/stellarator example.
    charge_exchange_no_neutral_cx_mom_gain: bool = False
    # recycling_fci.cxx, target-recycling branch only -- see
    # physics/recycling.py and physics/rhs.py::_apply_target_recycling.
    # Needs include_sheath_boundary_parallel=True (reads its ion boundary
    # overrides). Per-ion opt-in is SpeciesConfig.recycle_multiplier.
    include_target_recycling: bool = False
    # sheath_closure.cxx -- an alternative to sheath_boundary_parallel for
    # domains with no real parallel boundary to apply a sheath BC to (real
    # hermes-3 restricts this to ny=1 2D domains -- see sheath_closure.hxx's
    # own docstring -- but nothing in physics/sheath_closure.py's algebra
    # assumes ny=1, so it isn't enforced here). Needs include_vorticity=True
    # (reads state["fields"]["phi"]); adds its DivJsh into vorticity's own
    # optional fields["DivJextra"] term (see physics/rhs.py's
    # _compute_ddt_vorticity) instead of a parallel-boundary override.
    # connection_length has no real-hermes-3 default (options[...].as<>(),
    # not .withDefault<>()) -- config/loader.py raises if it's missing
    # while sheath_closure is enabled, rather than silently defaulting.
    include_sheath_closure: bool = False
    sheath_closure_connection_length: float = 0.0
    sheath_closure_gamma: float = 6.5  # real hermes-3 default
    sheath_closure_gamma_ions: float = 2.0  # real hermes-3 default (Stangeby)
    sheath_closure_potential_offset: float = 0.0
    sheath_closure_sinks: bool = False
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
        from bsting_lite.config.components import check_compatibility

        if self.include_sheath_closure and not self.include_vorticity:
            raise ValueError(
                "include_sheath_closure=True needs include_vorticity=True -- sheath_closure.cxx "
                "reads state['fields']['phi'], which only exists when vorticity's Laplacian "
                "solve is enabled."
            )
        if self.include_vorticity and self.vorticity_laplacian_method not in _VALID_VORTICITY_METHODS:
            raise ValueError(
                f"vorticity_laplacian_method={self.vorticity_laplacian_method!r} is not one of "
                f"the {len(_VALID_VORTICITY_METHODS)} production choices {_VALID_VORTICITY_METHODS} "
                "(physics/vorticity.py::solve_phi supports a few more as direct, non-production "
                "validated primitives -- see its own docstring)."
            )
        if self.solver.backend not in _VALID_SOLVER_BACKENDS:
            raise ValueError(
                f"solver.backend={self.solver.backend!r} is not one of {_VALID_SOLVER_BACKENDS}"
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
