"""bsting_lite run configuration.

Unlike hermes-3's ``[hermes] components = ...`` string (which dynamically
selects and orders a component pipeline at runtime), bsting_lite's physics
scope is fixed and known in advance -- ``physics/rhs.py`` calls each physics
term directly. The only runtime physics on/off switches this config carries
are for drift terms.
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
    solve. Generalizes hermes-3's ``sheath_boundary``/``phi_boundary_relax``
    (which apply symmetrically to both boundaries) by letting each side be
    configured independently via ``RunConfig.vorticity_phi_boundary_inner``/
    ``_outer``.

    - ``"zero"`` (default): Dirichlet(0) at the boundary face -- matches
      real hermes-3's default when neither ``sheath_boundary`` nor
      ``phi_boundary_relax`` is set.
    - ``"sheath"`` (hermes-3's ``sheath_boundary=true``): Dirichlet at a
      Te-dependent j=0-sheath potential, ``sheathmult * z_average(Te)`` at
      the boundary-adjacent column (``sheathmult =
      log(0.5*sqrt(1/(Me_over_Mp*pi)))``) -- see
      ``physics/vorticity.py::sheath_phi_boundary_value``.
    - ``"relax"`` (hermes-3's ``phi_boundary_relax=true``): relaxes the
      boundary value toward a Neumann-consistent target over
      ``relax_timescale``, reinterpreted here as a continuous ODE
      ``d(phi_boundary)/dt = (target - phi_boundary) / timescale`` (not a
      bit-for-bit port of the C++'s discrete-event formula) -- see
      ``physics/vorticity.py::relax_phi_boundary_ddt``.
    """

    mode: str = "zero"  # "zero" | "sheath" | "relax"
    relax_timescale: float | None = None  # normalized time; real default 1e-4s / Omega_ci


@dataclass(frozen=True)
class FixedFractionRadiationConfig:
    """One ``fixed_fraction_<curve>`` component instance
    (fixed_fraction_radiation.hxx) -- a fixed-fraction-impurity
    coronal-equilibrium radiated-power sink on the electron energy
    equation. ``curve`` is a key into
    ``physics/fixed_fraction_radiation.py::COOLING_CURVES``.
    """

    curve: str
    fraction: float
    multiplier: float = 1.0  # real C++'s R_multiplier
    name: str = ""  # for diagnostics only, matches the BOUT.inp section name


@dataclass(frozen=True)
class SolverConfig:
    # "diffrax" (adaptive Kvaerno5) | "custom" (fixed-step RK4) |
    # "backward_euler" (adaptive-step, L-stable implicit -- good for driving
    # stiff systems to steady state with large steps, first-order accurate).
    backend: str = "diffrax"
    solver: str = "Kvaerno5"  # diffrax solver name, ignored by the other backends
    t0: float = 0.0
    t1: float = 1.0
    dt0: float = 1e-4
    rtol: float = 1e-5
    atol: float = 1e-8
    max_steps: int = 100_000
    # Method of Manufactured Solutions. mms=True marks this as an MMS run
    # (drives the *_solution-based error diagnostic in the test harness);
    # it does not by itself change how source= is applied.
    # mms_initialise (defaults to mms) makes load_initial_state seed each
    # field from its solution= expression at t=0 instead of function=.
    mms: bool = False
    mms_initialise: bool | None = None  # None -> defaults to `mms`
    # Opt-in Jacobi preconditioning of the Newton-GMRES linear solve
    # (backward_euler.py only; a residual rescaling that leaves the
    # converged root unchanged). No real-hermes-3 analogue.
    precondition: bool = False
    precondition_probes: int = 6
    # Which preconditioner physics/rhs.py's thermal-conduction builder
    # provides when precondition=True. "diagonal" discards y-neighbor
    # coupling; "tridiagonal" solves the linearized (I - dt*J) system along
    # y directly (operators/tridiag.py's batched Thomas algorithm) --
    # bsting_lite-only, since hermes-3's analogous InvertParDiv/
    # InvertParDivCR never compiles for FCI/stellarator grids.
    precondition_mode: str = "diagonal"  # "diagonal" | "tridiagonal"

    def __post_init__(self):
        if self.mms_initialise is None:
            object.__setattr__(self, "mms_initialise", self.mms)


@dataclass(frozen=True)
class SpeciesConfig:
    """One species' identity and which of the fixed evolve_*/closure terms
    are active for it -- mirrors hermes-3's ``[name] type = evolve_density,
    ...`` list, resolved once here rather than dispatched at runtime.
    ``physics/rhs.py::build_rhs`` turns a tuple of these into a fixed,
    unrolled sequence of calls to the physics functions.

    Density/velocity closures are mutually exclusive with independently
    evolving them, matching hermes-3's own per-species component choice:
    set ``evolve_density`` XOR ``quasineutral``; set ``evolve_momentum``
    XOR ``zero_current``.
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
    # fixed_fraction_ions.cxx: this species' density = fixed_fraction *
    # electron density every step -- an algebraic closure, structurally
    # identical to quasineutral above. Mutually exclusive with
    # evolve_density/quasineutral on the same species.
    fixed_fraction: float | None = None

    # hermes-3's `[name] type = neutral_mixed` -- a self-contained component
    # replacing evolve_density/momentum/pressure entirely for this species
    # (see physics/neutral_mixed.py). Mutually exclusive with
    # evolve_density/momentum/pressure/quasineutral/zero_current on the
    # same species. Note: real neutral_mixed.cxx's default density_floor
    # is 1e-8, not this dataclass's generic 1e-5 -- set it explicitly for a
    # neutral_mixed species.
    neutral_mixed: bool = False
    # neutral_mixed.cxx's neutral_conduction/neutral_viscosity (real
    # default off) -- parallel+perpendicular heat conduction/viscosity for
    # the neutral fluid. Only meaningful when neutral_mixed=True.
    neutral_mixed_conduction: bool = False
    neutral_mixed_viscosity: bool = False
    # neutral_mixed.cxx's own evolve_momentum=/isMMS= species-level keys --
    # distinct from the generic evolve_momentum flag above. Real default
    # for evolve_momentum here is True (that flag is opt-in via type=; this
    # one is on by default). Only meaningful when neutral_mixed=True.
    neutral_mixed_evolve_momentum: bool = True
    neutral_mixed_isMMS: bool = False
    # neutral_mixed.cxx's neutral_lmax= (real default 0.1m). None means use
    # that default. Stored here in raw meters, matching BOUT.inp; divided
    # by rho_s0 at the physics/rhs.py call site.
    neutral_mixed_lmax: float | None = None

    anomalous_D: float | None = None
    anomalous_chi: float | None = None
    anomalous_nu: float | None = None
    # Per-species choice between anomalous_diffusion_3d.cxx (default, the
    # non-orthogonal FCI operator) and the older 2D z-averaged
    # anomalous_diffusion.cxx (tokamak-style). Same anomalous_D/chi/nu
    # numbers are interpreted differently by each -- see
    # physics/rhs.py::_apply_anomalous_diffusion.
    anomalous_diffusion_z_averaged: bool = False
    # anomalous_diffusion_3d.cxx's/neutral_mixed.cxx's use_finite_difference
    # (real default False): switches from the finite-volume dagp/
    # div_a_grad_perp_fv operator to the plain central-difference
    # Div_a_Grad_perp_curv (operators/perpendicular.py).
    use_finite_difference: bool = False

    # evolve_pressure.cxx's parallel heat conduction. kappa_coefficient=None
    # uses the real per-species-type default (electron: 3.16/sqrt(2),
    # neutral: 2.5, ion: 3.9).
    thermal_conduction: bool = False
    kappa_coefficient: float | None = None
    # evolve_pressure.cxx's SOLPS-style flux limiter: caps the Spitzer-Harm
    # parallel heat flux against the free-streaming flux
    # (kappa_limit_alpha * N * T * sqrt(T/AA)). Real default -1.0 (off).
    kappa_limit_alpha: float = -1.0
    # bsting_lite-only opt-in (default False = exact hermes-3 parity)
    # porting BOUT-dev's XZMonotonicHermiteSpline to this species'
    # thermal_conduction term's kappa_par/T interpolation -- fixes a
    # bsting_lite-only divergence where a floor-clamped kappa_par produces
    # a kink the plain cubic spline overshoots at. See
    # physics/evolve_pressure.py.
    monotonic_thermal_conduction: bool = False
    dissipative: bool = False
    # hermes-3's `[<name>] density_floor=` (evolve_density.cxx), already a
    # normalized density matching this field's default.
    density_floor: float = 1e-5

    # hermes-3's `[<name>] low_n_diffuse_perp=` -- adds a strong X-Z
    # perpendicular diffusion term to ddt(N)/ddt(NV)/ddt(P) wherever this
    # species' density approaches density_floor, to help prevent negative
    # density regions. See operators/perpendicular.py::div_perp_lap_fv_index.
    low_n_diffuse_perp: bool = False

    # Sibling flag to low_n_diffuse_perp using the same operator, but
    # triggered via pressure_floor / floor(P, 1e-3*pressure_floor) instead
    # of the density-driven coefficient (pressure_floor = density_floor /
    # Tnorm, derived at the rhs.py call site, not stored independently).
    low_p_diffuse_perp: bool = False

    # bsting_lite-only knob on evolve_pressure.cxx's "force evolved P
    # towards N*T" restoring term (active when P < 0); real hermes-3's own
    # coefficient here is implicitly always 1.0. Raising it can unblock a
    # Newton/GMRES step-size collapse driven by a negative-pressure
    # excursion elsewhere in the domain -- a stabilizer, not a physics fix.
    pressure_floor_relax_rate: float = 1.0

    # Prescribed particle/pressure source (hermes-3's `[N{name}] source=`/
    # `[P{name}] source=`) -- a genuine external physics input (fueling,
    # heating), normalized by the loader and seeded as the initial value of
    # working[name]["density_source"]/["pressure_source"] so every other
    # physics term's contribution still adds on top of it. None means no
    # prescribed source.
    density_source: float | None = None
    pressure_source: float | None = None
    # `[NV{name}] source=` -- unlike density_source/pressure_source, real
    # evolve_momentum.cxx has no source= concept in normal physics mode;
    # this is populated only via BOUT-dev's MMS-only add_mms_sources path
    # (mms=true), and always unnormalized.
    momentum_source: float | None = None

    # MMS support (hermes-3's `[N{name}]`/`[P{name}]`/`[NV{name}]`
    # `solution=`/`disable_ddt=`, and evolve_momentum.cxx's `isMMS=`).
    # *_solution is the exact manufactured solution field (same units as
    # the state variable), evaluated once at t=0 -- exact (not an
    # approximation) since every FCI/stellarator MMS test's solution= is
    # static in space. *_disable_ddt zeroes that field's own ddt at the end
    # of rhs.py's per-species finalize; net ddt is whatever
    # density_source/pressure_source ends up being from source=.
    #
    # Species-level mms= zeroes each component's own normalized copy of
    # source= so only add_mms_sources (which adds source= raw, undivided by
    # source_normalisation) ends up applying it -- the raw-vs-normalized
    # distinction is physically real and reproduced by storing an MMS
    # species' source= unnormalized (see loader.py's is_species_mms logic).
    #
    # momentum_mms (`[NV{name}] isMMS=true`) is a different mechanism: it
    # swaps evolve_momentum's advection discretization from the
    # flux-limited/dissipative FV::Div_par_fvv to the plain analytic
    # Div_par(NV*V) (operators/parallel.py::div_par_single), since the
    # limiter/dissipation terms aren't smooth enough for clean MMS
    # convergence order. See physics/evolve_momentum.py.
    density_solution: jnp.ndarray | None = None
    pressure_solution: jnp.ndarray | None = None
    momentum_solution: jnp.ndarray | None = None
    density_disable_ddt: bool = False
    pressure_disable_ddt: bool = False
    momentum_disable_ddt: bool = False
    momentum_mms: bool = False

    # X-direction (radial) boundary conditions on this species' own evolved
    # fields -- see physics/boundary_x.py. Each is (inner, outer) or None
    # to leave that field's x guard cells untouched. Applied once per
    # rhs() call, before _build_working_species reads N/NV/P.
    density_bc: tuple[XBoundaryCondition, XBoundaryCondition] | None = None
    momentum_bc: tuple[XBoundaryCondition, XBoundaryCondition] | None = None
    pressure_bc: tuple[XBoundaryCondition, XBoundaryCondition] | None = None

    # Target (parallel/y-boundary) particle recycling -- see
    # physics/recycling.py. Set on an ion species; applied to every
    # (neutral, ion) pair with matching AA. None disables recycling.
    recycle_multiplier: float | None = None
    recycle_energy_eV: float = 3.0  # real C++ default (target_recycle_energy)

    # hermes-3's `K_iz_multiplier=`/`R_ex_multiplier=`
    # (amjuel_hyd_ionisation.hxx) and `K_rec_multiplier=`/
    # `R_rec_multiplier=` (amjuel_hyd_recombination.hxx) -- scale factors on
    # the reaction rate/radiation-loss channels. Real defaults (1.0, no
    # scaling) match here.
    ionisation_rate_multiplier: float = 1.0
    ionisation_radiation_multiplier: float = 1.0
    recombination_rate_multiplier: float = 1.0
    recombination_radiation_multiplier: float = 1.0

    # hermes-3's `K_cx_multiplier=` (hydrogen_charge_exchange.hxx), keyed to
    # the neutral atom of the reaction. Real default 1.0.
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
    # docstring. Separate from `species` (above, the minimal thing State
    # needs) since this carries the full physics composition (charge, AA,
    # active terms, ...).
    species_config: tuple[SpeciesConfig, ...] = ()
    include_collisions: bool = False
    # hermes-3's `[collisions] momentum_factor=`/`energy_factor=` -- global
    # multipliers on top of every pair's own momfac/enfac. Real default 1.0.
    collisions_momentum_factor: float = 1.0
    collisions_energy_factor: float = 1.0
    include_sheath_boundary_parallel: bool = False
    include_electron_force_balance: bool = False
    include_sound_speed: bool = False
    # thermal_force.cxx -- bundles hermes-3's independently-toggled
    # electron_ion/ion_ion (both default true) behind one flag.
    include_thermal_force: bool = False
    # ion_viscosity.cxx / electron_viscosity.cxx -- parallel-only scope
    # (see physics/{ion,electron}_viscosity.py). Both need
    # include_collisions=True so collision_frequency is populated first.
    include_ion_viscosity: bool = False
    include_electron_viscosity: bool = False
    ion_viscosity_heating: bool = True  # real C++ default
    # amjuel_hyd_ionisation.cxx / amjuel_hyd_recombination.cxx /
    # hydrogen_charge_exchange.cxx (same-isotope case) -- iterates every
    # (neutral, ion) pair with matching AA (this project's proxy for "same
    # isotope").
    include_ionisation: bool = False
    include_recombination: bool = False
    include_charge_exchange: bool = False
    # hydrogen_charge_exchange.cxx, cross-isotope case (e.g. h + d+ -> h+ +
    # d) -- applied to every ordered pair of distinct-AA (neutral, ion)
    # groups. Independent of include_charge_exchange; both can be on.
    include_charge_exchange_cross_isotope: bool = False
    # hermes-3's `no_neutral_cx_mom_gain=`: ion momentum in CX is still
    # lost but not given to the neutrals. Exposed here as one global toggle
    # (bsting_lite collapses per-reaction-instance keying). Real default
    # False.
    charge_exchange_no_neutral_cx_mom_gain: bool = False
    # recycling_fci.cxx, target-recycling branch -- see
    # physics/recycling.py. Needs include_sheath_boundary_parallel=True.
    # Per-ion opt-in is SpeciesConfig.recycle_multiplier.
    include_target_recycling: bool = False
    # sheath_closure.cxx -- an alternative to sheath_boundary_parallel for
    # domains with no real parallel boundary. Needs include_vorticity=True
    # (reads state["fields"]["phi"]); adds its DivJsh into vorticity's
    # optional fields["DivJextra"] term instead of a parallel-boundary
    # override. connection_length has no real-hermes-3 default;
    # config/loader.py raises if missing while enabled.
    include_sheath_closure: bool = False
    sheath_closure_connection_length: float = 0.0
    sheath_closure_gamma: float = 6.5  # real hermes-3 default
    sheath_closure_gamma_ions: float = 2.0  # real hermes-3 default (Stangeby)
    sheath_closure_potential_offset: float = 0.0
    sheath_closure_sinks: bool = False
    # fixed_fraction_radiation.hxx -- one entry per fixed_fraction_<curve>
    # component instance, see FixedFractionRadiationConfig.
    fixed_fraction_radiation: tuple[FixedFractionRadiationConfig, ...] = ()
    # Self-consistent Phi (physics/vorticity.py) -- when True, phi is
    # solved from state["fields"]["vorticity"] every rhs() call instead of
    # being a prescribed external input; supersedes drift.enable_exb_drift's
    # "prescribed phi" mode. Fixed real hermes-3 defaults (diamagnetic=true,
    # diamagnetic_polarisation=true, exb_advection=true/simplified).
    include_vorticity: bool = False
    vorticity_average_atomic_mass: float = 1.0
    # Radial (X) boundary condition for phi's own Laplacian solve -- see
    # PhiBoundaryCondition. Both default to "zero" (matches real hermes-3's
    # default when neither sheath_boundary nor phi_boundary_relax is set).
    vorticity_phi_boundary_inner: PhiBoundaryCondition = field(default_factory=PhiBoundaryCondition)
    vorticity_phi_boundary_outer: PhiBoundaryCondition = field(default_factory=PhiBoundaryCondition)
    # operators/laplacian.py::solve_laplacian's GMRES parameters, exposed
    # here since the right values are grid-size-dependent (the default
    # tol=1e-10 is fine on small MMS grids but needs loosening on a large
    # curved grid for reasonable wall-clock time -- this project's
    # Laplacian invert has no preconditioner yet).
    vorticity_gmres_tol: float = 1e-10
    vorticity_gmres_atol: float = 1e-14
    vorticity_gmres_restart: int = 20
    vorticity_gmres_maxiter: int | None = None
    # Which Laplacian-invert discretization physics/vorticity.py::solve_phi
    # uses. Five production choices (RunConfig.validate() rejects any other
    # string when include_vorticity is set):
    #
    # "dense": the BOUT-dev-ported, hermes-3-matching discretization -- use
    # this for hermes-3 validation. vorticity_gmres_* above are its GMRES
    # controls when no precomputed factorization is available.
    vorticity_laplacian_method: str = "dense"
    # "banded": the energy-functional/matrix-free discretization
    # (operators/laplacian.py's variational family), solved via a
    # precomputed banded Cholesky factorization -- exact for that
    # discretization, no per-call iterative solve. bandwidth=None uses
    # factorize_laplacian_variational_banded's own default (2*nz).
    vorticity_banded_bandwidth: int | None = None
    # "chebyshev": same discretization as "banded", but standalone
    # Chebyshev semi-iteration -- cheap, matrix-free, scales to large
    # grids. Runs until the residual satisfies
    # vorticity_chebyshev_tol/atol (or max_degree is hit). Its tolerance is
    # looser than "dense"'s GMRES controls since chebyshev's accuracy vs
    # "dense" is dominated by the discretization's own ~0.94% face-averaging
    # floor, not residual precision.
    vorticity_chebyshev_tol: float = 1e-4
    vorticity_chebyshev_atol: float = 1e-8
    # Warm-starting "chebyshev" across rhs() calls (default on): phi isn't
    # part of State for any solve-based method, so warm-starting uses an
    # auxiliary State field (physics/state.py::add_phi_guess/
    # seed_chebyshev_warm_start) tracking the solve via a fast relaxation
    # (physics/rhs.py::_CHEBYSHEV_WARM_START_EPSILON), used as chebyshev's
    # x0 each call instead of zeros. A real net win on large production
    # grids; a consistent slowdown on small MMS test grids (fixed per-call
    # overhead a cheap solve can't amortize) -- set False there.
    vorticity_chebyshev_warm_start: bool = True
    # Both default to None: derived automatically from the exact eigenvalue
    # bounds via required_chebyshev_degree. Set explicitly only to override.
    vorticity_chebyshev_chunk_degree: int | None = None
    vorticity_chebyshev_max_degree: int | None = None
    # "dense_fixed_krylov": "dense"'s own equation and accuracy (not the
    # variational-family discretization "banded"/"chebyshev" use), via a
    # hand-rolled fixed-size Arnoldi/GMRES (vorticity_dense_fixed_krylov_dim,
    # no residual-based stopping) -- diffrax-compatible, unlike the plain
    # GMRES-with-Chebyshev-preconditioner approach it superseded (hangs
    # under diffrax's nested autodiff).
    vorticity_dense_fixed_krylov_degree: int = 20
    vorticity_dense_fixed_krylov_dim: int = 20
    # "relax": a genuinely different method, not another discretization of
    # the instantaneous invert -- see physics/relax_potential.py. phi
    # becomes a real State field (physics/state.py::add_phi1), evolved via
    # a pseudo-time relaxation ddt(phi1) rather than solved exactly every
    # rhs() call. Real hermes-3 defaults: lambda_1=100.0, lambda_2=10000.0
    # (lambda_2 > lambda_1).
    vorticity_lambda_1: float = 100.0
    vorticity_lambda_2: float = 10000.0

    def validate(self) -> None:
        """Raises ``config.components.IncompatibleComponentsError`` if this
        config has two components set that are genuinely incompatible in
        real hermes-3 (e.g. ``include_electron_force_balance`` and
        ``include_vorticity``) -- see ``config/components.py``'s
        ``INCOMPATIBLE_FLAG_PAIRS`` table. Called automatically at the end
        of ``from_bout_inp``; callers building a ``RunConfig`` by hand may
        call it too.

        Also rejects a ``vorticity_laplacian_method`` outside the five
        production choices when ``include_vorticity`` is set --
        physics/rhs.py's dispatch has no branch for anything else and would
        otherwise silently fall through to the "dense" GMRES fallback."""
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
