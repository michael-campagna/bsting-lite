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

    anomalous_D: float | None = None
    anomalous_chi: float | None = None
    anomalous_nu: float | None = None

    thermal_conduction: bool = False
    dissipative: bool = False
    density_floor: float = 1e-5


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

    @staticmethod
    def from_dict(d: dict) -> "RunConfig":
        norm = Normalization.from_reference_quantities(
            Tnorm=d["Tnorm"], Nnorm=d["Nnorm"], Bnorm=d["Bnorm"]
        )
        return RunConfig(
            grid_file=Path(d["grid_file"]),
            normalization=norm,
            drift=DriftConfig(**d.get("drift", {})),
            solver=SolverConfig(**d.get("solver", {})),
            mxg=d.get("mxg", 2),
            species=tuple(d.get("species", ())),
        )
