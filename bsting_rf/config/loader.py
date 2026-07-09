"""Assembles a real BOUT.inp file into a working ``RunConfig`` + initial
``State`` -- the capstone of the BOUT.inp loader: stage 1
(``expressions.py``), stage 2 (``coordinates.py``), stage 3
(``resolve.py``), stage 4 (``boundary_parser.py``), and stage 5
(``components.py``) all come together here.

Species discovery: an entry in ``[hermes] components = ...`` is treated
as a species (not a physics component) if it names its own top-level
BOUT.inp section with a ``type = ...`` key -- this is how hermes-3's own
example files structure things (a component name that's also a section
with `type=` is unambiguously a species), and avoids needing to hardcode
an exhaustive "not a component, not a reaction" exclusion list.

Scope, deliberately not more than this project's own real example files
need (see the plan file's "BOUT.inp loader" increment for the full staged
design): ``[hermes] components=``/species ``type=`` lists must be a
single line (BOUT++ itself allows spanning multiple lines with
parentheses; no real file in this project's own archive does this, so
it's not implemented -- would raise a confusing parse error rather than
silently mis-parsing if ever hit). ``anomalous_D``/``anomalous_chi``/
``anomalous_nu`` are evaluated as full spatial fields (they're genuinely
position-dependent in real examples), everything else scalar (charge, AA,
kappa_coefficient, recycle_multiplier) is evaluated as a constant
(x=y=z=t=0) and would raise if it turned out to be spatially varying --
matching how every one of these is actually used in every real example.
"""

from __future__ import annotations

import warnings
from pathlib import Path
from typing import Any

import jax.numpy as jnp

from bsting_rf.config.boundary_parser import parse_boundary_condition
from bsting_rf.config.components import (
    COMPONENT_FLAGS,
    REACTION_KIND_TO_FLAG,
    SPECIES_TYPE_FLAGS,
    SPECIES_TYPE_HANDLED_ELSEWHERE,
    classify_reaction_component,
)
from bsting_rf.config.coordinates import build_xyz_arrays
from bsting_rf.config.expressions import evaluate
from bsting_rf.config.normalization import Normalization
from bsting_rf.config.parser import load_bout_inp
from bsting_rf.config.resolve import make_resolver
from bsting_rf.config.schema import DriftConfig, RunConfig, SolverConfig, SpeciesConfig
from bsting_rf.grid.gridfile import RawGrid
from bsting_rf.physics.boundary_x import XBoundaryCondition
from bsting_rf.physics.state import State


class LoaderError(ValueError):
    pass


class UnusedOptionWarning(UserWarning):
    """A BOUT.inp option was present in a section the loader looked at,
    but isn't one this port actually consumes -- "loudly ignore anything
    we don't use" rather than silently produce a config that quietly
    diverges from what the file says. Scoped to load-time option
    *presence* checks (does the loader read this key at all); it does not
    audit every physics module's own hardcoded simplifications against
    every possible BOUT.inp option (a larger, separate task -- see each
    physics module's own docstring, e.g. ``physics/collisions.py``'s
    single ``include_collisions`` flag deliberately not respecting
    hermes-3's per-pair electron_electron/electron_ion/... toggles, or
    ``physics/vorticity.py``'s hardcoded real-C++-defaults list)."""


# Keys the loader actually reads, per section kind. Anything else present
# in a section the loader visits triggers UnusedOptionWarning, *except*
# _SAFE_TO_IGNORE_KEYS (purely cosmetic/diagnostic, never affects
# physics).
_SAFE_TO_IGNORE_KEYS = {"diagnose", "output_ddt"}

_HERMES_KNOWN_KEYS = {"components", "Tnorm", "Nnorm", "Bnorm"}
_SPECIES_KNOWN_KEYS = {
    "type", "charge", "AA", "thermal_conduction", "kappa_coefficient",
    "recycle_multiplier", "recycle_energy_eV", "anomalous_D", "anomalous_chi", "anomalous_nu",
}
_FIELD_KNOWN_KEYS = {"function", "bndry_all", "bndry_core", "bndry_xin", "bndry_xout"}
# phi_dissipation defaults true in real hermes-3, but PARITY.md's
# 2026-07-06 entry confirmed (not assumed) it is a structural no-op on
# every FCI mesh regardless of value -- unlike the other "known but
# unused" cases here, this one is safe to treat as known/recognized
# rather than warn about, since there is no value it could take that
# would change bsting_rf's physics.
_VORTICITY_KNOWN_KEYS = {"average_atomic_mass", "phi_dissipation"}
_VORT_IC_KNOWN_KEYS = {"function"}
# collisions.cxx's own per-pair toggles (electron_electron/electron_ion/
# ...) are NOT individually respected -- physics/rhs.py::_apply_collisions
# bundles them all behind one include_collisions flag (see its own
# docstring for why) -- so every key here is "known to exist, known to be
# ignored", not "consumed".
_COLLISIONS_IGNORED_KEYS = {
    "electron_electron", "electron_ion", "electron_neutral",
    "ion_ion", "ion_neutral", "neutral_neutral", "ei_multiplier", "frictional_heating",
}
# [solver] mxstep/rtol/atol map directly onto SolverConfig.max_steps/rtol/
# atol -- the three settings that actually govern diffrax's own adaptive
# stepping. `type` (pvode/cvode/...) is real but not individually
# respected: bsting_rf always uses Kvaerno5 (see integrate/diffrax_backend.py),
# the closest analog to hermes-3's own BDF/Newton CVODE. The rest are
# real CVODE/PVODE-specific knobs (preconditioning, nonlinear iteration
# caps, debug behavior) with no bsting_rf equivalent.
_SOLVER_KNOWN_KEYS = {"mxstep", "rtol", "atol"}
_SOLVER_IGNORED_KEYS = {
    "type", "debug_on_failure", "use_precon", "maxl", "max_nonlinear_iterations", "mms", "mms_initialise",
}


def _warn_unused(section: dict, section_path: str, known_keys: set[str], ignored_keys: set[str] = frozenset()) -> None:
    for key, value in section.items():
        if key in known_keys or key in _SAFE_TO_IGNORE_KEYS:
            continue
        if key in ignored_keys:
            warnings.warn(
                f"[{section_path}] {key}={value!r} is a real hermes-3 option this port "
                "doesn't individually respect (see UnusedOptionWarning's own docstring)",
                UnusedOptionWarning, stacklevel=3,
            )
            continue
        if isinstance(value, dict):
            warnings.warn(
                f"[{section_path}:{key}] entire sub-section is not read by this loader at all "
                "(no bsting_rf equivalent) -- every option in it is silently ignored",
                UnusedOptionWarning, stacklevel=3,
            )
            continue
        warnings.warn(
            f"[{section_path}] {key}={value!r} is not a recognized option -- silently ignored",
            UnusedOptionWarning, stacklevel=3,
        )


def _split_list(value: Any) -> list[str]:
    return [p.strip() for p in str(value).split(",") if p.strip()]


def _eval_scalar(value: Any, resolve=None) -> float:
    if isinstance(value, bool):
        return 1.0 if value else 0.0
    if isinstance(value, (int, float)):
        return float(value)
    result = evaluate(str(value), x=0.0, y=0.0, z=0.0, t=0.0, resolve=resolve)
    probe = evaluate(str(value), x=1.0, y=1.0, z=1.0, t=1.0, resolve=resolve)
    if float(probe) != float(result):
        raise LoaderError(f"Expected a constant scalar, got a spatially-varying expression: {value!r}")
    return float(result)


def _eval_field(value: Any, x, y, z, resolve=None) -> jnp.ndarray:
    return jnp.broadcast_to(jnp.asarray(evaluate(str(value), x=x, y=y, z=z, t=0.0, resolve=resolve)), x.shape)


def _build_bc_pair(
    section: dict, resolve
) -> tuple[XBoundaryCondition, XBoundaryCondition] | None:
    has_any = any(k in section for k in ("bndry_all", "bndry_core", "bndry_xin", "bndry_xout"))
    if not has_any:
        return None
    if "bndry_all" in section:
        default = parse_boundary_condition(str(section["bndry_all"]), resolve)
        inner = outer = default
    else:
        inner = outer = None
    if "bndry_core" in section:
        inner = parse_boundary_condition(str(section["bndry_core"]), resolve)
    elif "bndry_xin" in section:
        inner = parse_boundary_condition(str(section["bndry_xin"]), resolve)
    if "bndry_xout" in section:
        outer = parse_boundary_condition(str(section["bndry_xout"]), resolve)
    if inner is None or outer is None:
        raise LoaderError(
            "Boundary condition needs either bndry_all or both an inner "
            "(bndry_core/bndry_xin) and outer (bndry_xout) key"
        )
    return inner, outer


def _build_species_config(
    name: str, parsed: dict, normalization: Normalization, x, y, z,
) -> SpeciesConfig:
    section = parsed[name]
    resolve = make_resolver(parsed, [name], normalization=normalization)

    kwargs: dict[str, Any] = {"name": name}
    for t in _split_list(section["type"]):
        if t in SPECIES_TYPE_FLAGS:
            kwargs[SPECIES_TYPE_FLAGS[t]] = True
        elif t in SPECIES_TYPE_HANDLED_ELSEWHERE:
            continue
        else:
            raise LoaderError(f"Unknown species type entry '{t}' for species '{name}'")

    kwargs["charge"] = _eval_scalar(section["charge"], resolve)
    kwargs["AA"] = _eval_scalar(section["AA"], resolve)
    # Matches hermes-3's own identifySpeciesType(name) convention
    # (hermes_utils.hxx:33-42): name == "e" -> electron.
    kwargs["is_electron"] = name == "e"

    if "thermal_conduction" in section:
        kwargs["thermal_conduction"] = bool(section["thermal_conduction"])
    if "kappa_coefficient" in section:
        kwargs["kappa_coefficient"] = _eval_scalar(section["kappa_coefficient"], resolve)
    if "recycle_multiplier" in section:
        kwargs["recycle_multiplier"] = _eval_scalar(section["recycle_multiplier"], resolve)
    if "recycle_energy_eV" in section:
        kwargs["recycle_energy_eV"] = _eval_scalar(section["recycle_energy_eV"], resolve)

    # anomalous_diffusion_3d.cxx divides each of these by
    # diffusion_norm = rho_s0^2 * Omega_ci ([m^2/s] -> normalized) before
    # storing/using them (anomalous_diffusion_3d.cxx:17,26-29,49-58) --
    # confirmed from source, not assumed; the raw BOUT.inp expression
    # value is a physical diffusivity in m^2/s, not already normalized.
    diffusion_norm = normalization.rho_s0 ** 2 * normalization.Omega_ci
    for key, field in (("anomalous_D", "anomalous_D"), ("anomalous_chi", "anomalous_chi"), ("anomalous_nu", "anomalous_nu")):
        if key in section:
            kwargs[field] = _eval_field(section[key], x, y, z, resolve) / diffusion_norm

    for prefix, bc_field in (("N", "density_bc"), ("NV", "momentum_bc"), ("P", "pressure_bc")):
        field_section = parsed.get(f"{prefix}{name}", {})
        bc = _build_bc_pair(field_section, make_resolver(parsed, [f"{prefix}{name}"], normalization=normalization))
        if bc is not None:
            kwargs[bc_field] = bc
        _warn_unused(field_section, f"{prefix}{name}", _FIELD_KNOWN_KEYS)

    _warn_unused(section, name, _SPECIES_KNOWN_KEYS)
    return SpeciesConfig(**kwargs)


def load_run_config(
    bout_inp_path: str | Path, raw_grid: RawGrid, mxg: int = 2,
) -> RunConfig:
    """Build a real ``RunConfig`` from a BOUT.inp file -- the same file
    fed to hermes-3 itself. ``raw_grid`` is needed to evaluate any
    spatially-varying per-species coefficient (``anomalous_D`` etc.)."""
    parsed = load_bout_inp(bout_inp_path)
    hermes = parsed.get("hermes")
    if hermes is None:
        raise LoaderError("BOUT.inp has no [hermes] section")

    normalization = Normalization.from_reference_quantities(
        Tnorm=float(hermes["Tnorm"]), Nnorm=float(hermes["Nnorm"]), Bnorm=float(hermes["Bnorm"]),
    )
    x, y, z = build_xyz_arrays(raw_grid)

    component_names = _split_list(hermes["components"])
    species_names: list[str] = []
    run_flags: dict[str, Any] = {}
    diamagnetic_drift = False

    for name in component_names:
        if name in parsed and isinstance(parsed[name], dict) and "type" in parsed[name]:
            species_names.append(name)
            continue
        if name in COMPONENT_FLAGS:
            flag = COMPONENT_FLAGS[name]
            if flag == "drift.enable_diamagnetic_drift":
                diamagnetic_drift = True
            else:
                run_flags[flag] = True
            continue
        kind = classify_reaction_component(name)
        if kind is not None:
            run_flags[REACTION_KIND_TO_FLAG[kind]] = True
            continue
        raise LoaderError(
            f"Unknown hermes-3 component '{name}' in components= -- not a recognized "
            "species (no [<name>] section with type=), RunConfig flag, or reaction "
            "equation (see config/components.py)"
        )

    species_configs = tuple(
        _build_species_config(name, parsed, normalization, x, y, z) for name in species_names
    )

    _warn_unused(hermes, "hermes", _HERMES_KNOWN_KEYS)
    if "collisions" in parsed and "include_collisions" in run_flags:
        _warn_unused(parsed["collisions"], "collisions", set(), ignored_keys=_COLLISIONS_IGNORED_KEYS)

    vorticity_section = parsed.get("vorticity", {})
    if vorticity_section:
        _warn_unused(vorticity_section, "vorticity", _VORTICITY_KNOWN_KEYS)

    solver_section = parsed.get("solver", {})
    if solver_section:
        _warn_unused(solver_section, "solver", _SOLVER_KNOWN_KEYS, ignored_keys=_SOLVER_IGNORED_KEYS)
    solver_defaults = SolverConfig()
    solver = SolverConfig(
        max_steps=int(solver_section["mxstep"]) if "mxstep" in solver_section else solver_defaults.max_steps,
        rtol=float(solver_section["rtol"]) if "rtol" in solver_section else solver_defaults.rtol,
        atol=float(solver_section["atol"]) if "atol" in solver_section else solver_defaults.atol,
    )

    run_config = RunConfig(
        grid_file=Path(bout_inp_path),
        normalization=normalization,
        drift=DriftConfig(enable_diamagnetic_drift=diamagnetic_drift),
        solver=solver,
        mxg=mxg,
        species=tuple(species_names),
        species_config=species_configs,
        vorticity_average_atomic_mass=(
            _eval_scalar(vorticity_section["average_atomic_mass"])
            if "average_atomic_mass" in vorticity_section else 1.0
        ),
        **run_flags,
    )
    run_config.validate()
    return run_config


def load_initial_state(
    bout_inp_path: str | Path, raw_grid: RawGrid, run_config: RunConfig,
) -> State:
    """Evaluate every evolved field's ``function =`` initial condition
    (the same expressions hermes-3's own FieldFactory evaluates) into a
    real ``State`` pytree on ``raw_grid``'s shape."""
    parsed = load_bout_inp(bout_inp_path)
    x, y, z = build_xyz_arrays(raw_grid)

    species_state: dict[str, dict[str, jnp.ndarray]] = {}
    for sp in run_config.species_config:
        entry: dict[str, jnp.ndarray] = {}
        for prefix, field_key in (("N", "density"), ("NV", "momentum"), ("P", "pressure")):
            section_name = f"{prefix}{sp.name}"
            section = parsed.get(section_name)
            if section is None or "function" not in section:
                raise LoaderError(f"No [{section_name}] function= initial condition found")
            resolve = make_resolver(parsed, [section_name], normalization=run_config.normalization)
            entry[field_key] = _eval_field(section["function"], x, y, z, resolve)
        species_state[sp.name] = entry

    fields: dict[str, jnp.ndarray] = {}
    if run_config.include_vorticity:
        section = parsed.get("Vort")
        if section is None or "function" not in section:
            raise LoaderError("include_vorticity is set but no [Vort] function= initial condition found")
        _warn_unused(section, "Vort", _VORT_IC_KNOWN_KEYS)
        resolve = make_resolver(parsed, ["Vort"], normalization=run_config.normalization)
        fields["vorticity"] = _eval_field(section["function"], x, y, z, resolve)

    return {"species": species_state, "fields": fields}
