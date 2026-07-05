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
class RunConfig:
    grid_file: Path
    normalization: Normalization
    drift: DriftConfig = field(default_factory=DriftConfig)
    solver: SolverConfig = field(default_factory=SolverConfig)
    mxg: int = 2  # radial guard cells, matches BOUT++'s default MXG
    species: tuple[str, ...] = ()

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
