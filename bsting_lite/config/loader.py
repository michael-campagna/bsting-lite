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

from bsting_lite.config.boundary_parser import parse_boundary_condition
from bsting_lite.config.components import (
    COMPONENT_FLAGS,
    REACTION_KIND_TO_FLAG,
    SPECIES_TYPE_FLAGS,
    SPECIES_TYPE_HANDLED_ELSEWHERE,
    classify_reaction_component,
)
from bsting_lite.config.coordinates import build_xyz_arrays
from bsting_lite.config.expressions import evaluate
from bsting_lite.config.normalization import QE, Normalization
from bsting_lite.config.parser import load_bout_inp
from bsting_lite.config.resolve import make_resolver
from bsting_lite.config.schema import DriftConfig, RunConfig, SolverConfig, SpeciesConfig
from bsting_lite.grid.geometry import Geometry
from bsting_lite.grid.gridfile import RawGrid
from bsting_lite.physics.boundary_x import XBoundaryCondition, apply_x_boundary
from bsting_lite.physics.state import State, add_phi1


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
    "type", "charge", "AA", "thermal_conduction", "kappa_coefficient", "kappa_limit_alpha",
    "recycle_multiplier", "recycle_energy_eV", "anomalous_D", "anomalous_chi", "anomalous_nu",
    "use_finite_difference", "low_n_diffuse_perp", "low_p_diffuse_perp", "density_floor",
    "pressure_floor_relax_rate", "monotonic_thermal_conduction",
    # task #178 systematic audit (2026-07-28): amjuel_hyd_ionisation.hxx/
    # amjuel_hyd_recombination.hxx/hydrogen_charge_exchange.hxx rate/
    # radiation multipliers -- see SpeciesConfig.ionisation_rate_multiplier's
    # own docstring.
    "K_iz_multiplier", "R_ex_multiplier", "K_rec_multiplier", "R_rec_multiplier",
    "K_cx_multiplier",
    # neutral_mixed.cxx's own species-level `evolve_momentum=`/`isMMS=`/
    # `neutral_conduction=`/`neutral_viscosity=`/`neutral_lmax=` keys (task
    # #151, 2026-07-17) -- see SpeciesConfig.neutral_mixed_*'s own docstring.
    "evolve_momentum", "isMMS", "neutral_conduction", "neutral_viscosity", "neutral_lmax",
    # Real hermes-3's species-level MMS flag (evolve_density.cxx/evolve_
    # pressure.cxx/evolve_tracedensity.cxx): zeroes those components' own
    # normalized-and-added copy of source= so only Solver::add_mms_sources'
    # RAW (unnormalized) addition applies -- see the is_species_mms logic
    # just below, which reproduces that raw-vs-normalized distinction
    # directly (task #149, 2026-07-16 correction: this is NOT a pure
    # double-add guard bsting_lite's single-add architecture can ignore, as
    # first assumed -- the normalization difference itself is physically
    # significant and was silently producing a ~1e26x-too-small source).
    "mms",
}
# evolve_pressure.py always uses the p_div_v=true discretization (see its
# own module docstring for why) -- a real hermes-3 option this port
# doesn't individually respect, not an unrecognized one.
_SPECIES_IGNORED_KEYS = {"p_div_v"}
_FIELD_KNOWN_KEYS = {
    "function", "source", "bndry_all", "bndry_core", "bndry_xin", "bndry_xout",
    # MMS (see SpeciesConfig.density_solution's docstring): the exact
    # manufactured solution, and "this component's ddt doesn't drive this
    # field". "isMMS" is only real on [NV<name>] (evolve_momentum.cxx's
    # discretization swap) but harmless to accept everywhere.
    "solution", "disable_ddt", "isMMS",
    # bndry_par_all: a real BOUT-dev key (boundary_factory.cxx:292-321)
    # selecting the default parallel (Y) boundary-condition *operator*
    # (e.g. "parallel_neumann_o1", "parallel_dirichlet_o2") that BOUT++'s
    # generic Field3D::applyParallelBoundary() would use for a solver-
    # evolved field. Confirmed structurally irrelevant whenever
    # sheath_boundary_parallel is active (true for every real config this
    # project targets, since it's always in components=): sheath_boundary_
    # parallel.cxx computes explicit N/NV/P/T values at every Y-parallel
    # crossing and calls setBoundary(species["density"], fromFieldAligned
    # (Ni)) (and the momentum/pressure equivalents) to write them straight
    # into the field's guard cells, unconditionally overwriting whatever
    # the generic bndry_par_all-driven operator would have produced --
    # this project's own physics/sheath_boundary_parallel.py reproduces
    # exactly that override (its own docstrings document the double_outer/
    # is_boundary_outer masks it uses), so bsting_lite never needs to read
    # bndry_par_all's *value* at all. Known-and-intentionally-unread, like
    # [vorticity] phi_dissipation above -- not a missing/unported feature.
    "bndry_par_all",
}
_SOLUTION_KWARG = {"N": "density_solution", "P": "pressure_solution", "NV": "momentum_solution"}
_DISABLE_DDT_KWARG = {"N": "density_disable_ddt", "P": "pressure_disable_ddt", "NV": "momentum_disable_ddt"}

# real hermes-3's own source_normalisation (evolve_density.cxx:118,
# evolve_pressure.cxx:124) -- the raw `source=` expression value is
# divided by this to land in the same normalized units as ddt(N)/ddt(P).
# Only N/P have a real `source=` option; evolve_momentum.cxx has no such
# key (confirmed from source), so NV is deliberately absent here.
_SOURCE_NORM = {
    "N": lambda n: n.Nnorm * n.Omega_ci,
    "P": lambda n: QE * n.Nnorm * n.Tnorm * n.Omega_ci,
}
_SOURCE_KWARG = {"N": "density_source", "P": "pressure_source"}
# phi_dissipation defaults true in real hermes-3, but PARITY.md's
# 2026-07-06 entry confirmed (not assumed) it is a structural no-op on
# every FCI mesh regardless of value -- unlike the other "known but
# unused" cases here, this one is safe to treat as known/recognized
# rather than warn about, since there is no value it could take that
# would change bsting_lite's physics.
_VORTICITY_KNOWN_KEYS = {"average_atomic_mass", "phi_dissipation", "laplacian_method"}
_SHEATH_CLOSURE_KNOWN_KEYS = {
    "connection_length", "sheath_gamma", "sheath_gamma_ions", "potential_offset", "sinks",
}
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
# collisions.cxx:47-53 -- global momentum_factor/energy_factor multipliers,
# genuinely wired (task #178 systematic audit, 2026-07-28) -- see
# RunConfig.collisions_momentum_factor's own docstring. Unlike the per-pair
# toggles above, these ARE consumed, not just known-and-ignored.
_COLLISIONS_KNOWN_KEYS = {"momentum_factor", "energy_factor"}
# hydrogen_charge_exchange.hxx:131 -- see RunConfig.charge_exchange_
# no_neutral_cx_mom_gain's own docstring for why this lives in its own
# bsting_lite-specific `[charge_exchange]` section rather than a real
# hermes-3 section name.
_CHARGE_EXCHANGE_KNOWN_KEYS = {"no_neutral_cx_mom_gain"}
# [solver] mxstep/rtol/atol map directly onto SolverConfig.max_steps/rtol/
# atol -- the three settings that actually govern diffrax's own adaptive
# stepping. `type` (pvode/cvode/...) is real but not individually
# respected: bsting_lite always uses Kvaerno5 (see integrate/diffrax_backend.py),
# the closest analog to hermes-3's own BDF/Newton CVODE. The rest are
# real CVODE/PVODE-specific knobs (preconditioning, nonlinear iteration
# caps, debug behavior) with no bsting_lite equivalent. `backend` has no
# hermes-3 equivalent at all -- a bsting_lite-only extension key (like
# [vorticity] laplacian_method) selecting which integrate/*_backend.py
# module actually runs the timestepping; see SolverConfig.backend's own
# docstring for the valid choices.
_SOLVER_KNOWN_KEYS = {
    "mxstep", "rtol", "atol", "mms", "mms_initialise", "backend",
    "precondition", "precondition_probes", "precondition_mode",
}
_SOLVER_IGNORED_KEYS = {
    "type", "debug_on_failure", "use_precon", "maxl", "max_nonlinear_iterations",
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
                "(no bsting_lite equivalent) -- every option in it is silently ignored",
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
    section: dict, resolve,
    x: jnp.ndarray | None = None, y: jnp.ndarray | None = None, z: jnp.ndarray | None = None,
    mxg: int = 2,
) -> tuple[XBoundaryCondition, XBoundaryCondition] | None:
    has_any = any(k in section for k in ("bndry_all", "bndry_core", "bndry_xin", "bndry_xout"))
    if not has_any:
        return None

    # BOUT-dev's own generator_context.cxx::Context(BoundaryRegion*, ...)
    # evaluates the generator's x at the FACE between the near guard cell
    # and its adjacent interior cell (0.5*(GlobalX(ix) + GlobalX(ix-1))),
    # NOT at the guard cell's own x -- confirmed from source after an
    # initial (wrong) guard-cell-x version produced order~1 instead of
    # order~2 convergence on a real MMS test (task #151/#152, 2026-07-17).
    # y/z are unaffected -- Context only applies this midpoint treatment to
    # y when `bndry->by != 0` (a Y boundary), never true here since these
    # are X boundaries (by=0), so y/z stay at the near guard cell's own row.
    if x is None:
        x_in = y_in = z_in = x_out = y_out = z_out = None
    else:
        nx = x.shape[0]
        x_in = 0.5 * (x[mxg - 1] + x[mxg])
        y_in, z_in = y[mxg - 1], z[mxg - 1]
        x_out = 0.5 * (x[nx - mxg] + x[nx - mxg - 1])
        y_out, z_out = y[nx - mxg], z[nx - mxg]

    if "bndry_all" in section:
        inner = parse_boundary_condition(str(section["bndry_all"]), resolve, x_in, y_in, z_in)
        outer = parse_boundary_condition(str(section["bndry_all"]), resolve, x_out, y_out, z_out)
    else:
        inner = outer = None
    if "bndry_core" in section:
        inner = parse_boundary_condition(str(section["bndry_core"]), resolve, x_in, y_in, z_in)
    elif "bndry_xin" in section:
        inner = parse_boundary_condition(str(section["bndry_xin"]), resolve, x_in, y_in, z_in)
    if "bndry_xout" in section:
        outer = parse_boundary_condition(str(section["bndry_xout"]), resolve, x_out, y_out, z_out)
    if inner is None or outer is None:
        raise LoaderError(
            "Boundary condition needs either bndry_all or both an inner "
            "(bndry_core/bndry_xin) and outer (bndry_xout) key"
        )
    return inner, outer


def _build_species_config(
    name: str, parsed: dict, normalization: Normalization, x, y, z, mxg: int = 2,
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

    # Real hermes-3: `charge` has no explicit default anywhere in the C++,
    # but every real neutral species (neutral_mixed etc.) simply omits it
    # from its BOUT.inp section rather than writing `charge = 0.0` -- 0.0
    # is the only sensible/intended value for a neutral, and every ion/
    # electron example in this project's own archive always sets it
    # explicitly (confirmed by grepping), so defaulting a missing key to
    # 0.0 here never silently masks a real ion charge (task #151,
    # 2026-07-17 -- found via `2D-neutral-perpdiffusion-fci`'s `[h]`
    # section, which has no `charge=` key at all).
    kwargs["charge"] = _eval_scalar(section["charge"], resolve) if "charge" in section else 0.0
    kwargs["AA"] = _eval_scalar(section["AA"], resolve)
    # Matches hermes-3's own identifySpeciesType(name) convention
    # (hermes_utils.hxx:33-42): name == "e" -> electron.
    kwargs["is_electron"] = name == "e"

    if "thermal_conduction" in section:
        kwargs["thermal_conduction"] = bool(section["thermal_conduction"])
    if "kappa_coefficient" in section:
        kwargs["kappa_coefficient"] = _eval_scalar(section["kappa_coefficient"], resolve)
    if "kappa_limit_alpha" in section:
        kwargs["kappa_limit_alpha"] = _eval_scalar(section["kappa_limit_alpha"], resolve)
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
    if "use_finite_difference" in section:
        kwargs["use_finite_difference"] = bool(section["use_finite_difference"])
    if "low_n_diffuse_perp" in section:
        kwargs["low_n_diffuse_perp"] = bool(section["low_n_diffuse_perp"])
    if "low_p_diffuse_perp" in section:
        kwargs["low_p_diffuse_perp"] = bool(section["low_p_diffuse_perp"])
    if "pressure_floor_relax_rate" in section:
        kwargs["pressure_floor_relax_rate"] = _eval_scalar(section["pressure_floor_relax_rate"], resolve)
    if "monotonic_thermal_conduction" in section:
        kwargs["monotonic_thermal_conduction"] = bool(section["monotonic_thermal_conduction"])
    if "density_floor" in section:
        # evolve_density.cxx:44 -- already a normalized density (same
        # convention as this dataclass field's own 1e-5 default, which
        # matches the real C++ default exactly); no Nnorm conversion here,
        # matching how the rest of this port treats density_floor.
        kwargs["density_floor"] = _eval_scalar(section["density_floor"], resolve)
    if "K_iz_multiplier" in section:
        kwargs["ionisation_rate_multiplier"] = _eval_scalar(section["K_iz_multiplier"], resolve)
    if "R_ex_multiplier" in section:
        kwargs["ionisation_radiation_multiplier"] = _eval_scalar(section["R_ex_multiplier"], resolve)
    if "K_rec_multiplier" in section:
        kwargs["recombination_rate_multiplier"] = _eval_scalar(section["K_rec_multiplier"], resolve)
    if "R_rec_multiplier" in section:
        kwargs["recombination_radiation_multiplier"] = _eval_scalar(section["R_rec_multiplier"], resolve)
    if "K_cx_multiplier" in section:
        kwargs["charge_exchange_rate_multiplier"] = _eval_scalar(section["K_cx_multiplier"], resolve)
    if kwargs.get("neutral_mixed"):
        if "evolve_momentum" in section:
            kwargs["neutral_mixed_evolve_momentum"] = bool(section["evolve_momentum"])
        if "isMMS" in section:
            kwargs["neutral_mixed_isMMS"] = bool(section["isMMS"])
        if "neutral_conduction" in section:
            kwargs["neutral_mixed_conduction"] = bool(section["neutral_conduction"])
        if "neutral_viscosity" in section:
            kwargs["neutral_mixed_viscosity"] = bool(section["neutral_viscosity"])
        if "neutral_lmax" in section:
            kwargs["neutral_mixed_lmax"] = _eval_scalar(section["neutral_lmax"], resolve)

    # Real evolve_density.cxx/evolve_pressure.cxx: `if (isMMS) final_source
    # = 0.0;` -- their OWN normalized-and-added copy of source= is
    # suppressed specifically because Solver::add_mms_sources (solver.cxx:
    # 1562-1579) separately adds the SAME source= value completely RAW, no
    # source_normalisation division at all. bsting_lite has no second
    # addition (source is seeded into density_source/pressure_source
    # exactly once, in physics/rhs.py::_build_working_species), so mirroring
    # that raw/unnormalized behaviour means: an MMS species' source= must
    # be stored UNNORMALIZED here, not divided by _SOURCE_NORM like a real
    # physical (gas-puff/heating) source= is. Confirmed empirically (task
    # #149, 2026-07-16): dividing an MMS source by Nnorm*Omega_ci~1e26
    # produced a ~1e-31 phantom source, silently breaking the whole
    # advection/source balance the manufactured solution depends on.
    # `neutral_mixed.cxx` reads the identical concept from a DIFFERENTLY
    # NAMED key -- `isMMS`, not `mms` (confirmed from source:
    # `neutral_mixed.cxx:42`: `isMMS = options["isMMS"].withDefault(false)`,
    # vs `evolve_density.cxx:67`: `isMMS = options["mms"].withDefault
    # (false)` -- the same C++ variable name, genuinely different BOUT.inp
    # key, a real naming inconsistency in hermes-3 itself). Both gate the
    # identical raw-vs-normalized source= distinction this block implements
    # (task #151, 2026-07-17 -- found via `2D-neutral-perpdiffusion-fci`'s
    # `[h] isMMS=true` silently normalizing its manufactured source by
    # ~1e26x, same bug class as task #149, just a different key name).
    is_species_mms = bool(section.get("mms", False)) or bool(section.get("isMMS", False))
    for prefix, bc_field in (("N", "density_bc"), ("NV", "momentum_bc"), ("P", "pressure_bc")):
        field_section = parsed.get(f"{prefix}{name}", {})
        field_resolve = make_resolver(parsed, [f"{prefix}{name}"], normalization=normalization)
        bc = _build_bc_pair(field_section, field_resolve, x, y, z, mxg)
        if bc is not None:
            kwargs[bc_field] = bc
        if prefix in _SOURCE_NORM and "source" in field_section:
            raw = _eval_field(field_section["source"], x, y, z, field_resolve)
            kwargs[_SOURCE_KWARG[prefix]] = raw if is_species_mms else raw / _SOURCE_NORM[prefix](normalization)
        elif prefix == "NV" and is_species_mms and "source" in field_section:
            # No _SOURCE_NORM entry for NV at all (real evolve_momentum.cxx
            # has no source= concept in normal physics mode) -- only ever
            # reachable via the MMS-only raw-add path, so always raw.
            kwargs["momentum_source"] = _eval_field(field_section["source"], x, y, z, field_resolve)
        if "solution" in field_section:
            kwargs[_SOLUTION_KWARG[prefix]] = _eval_field(field_section["solution"], x, y, z, field_resolve)
        if "disable_ddt" in field_section:
            kwargs[_DISABLE_DDT_KWARG[prefix]] = bool(field_section["disable_ddt"])
        if prefix == "NV" and "isMMS" in field_section:
            kwargs["momentum_mms"] = bool(field_section["isMMS"])
        _warn_unused(field_section, f"{prefix}{name}", _FIELD_KNOWN_KEYS)

    _warn_unused(section, name, _SPECIES_KNOWN_KEYS, ignored_keys=_SPECIES_IGNORED_KEYS)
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
        _build_species_config(name, parsed, normalization, x, y, z, mxg) for name in species_names
    )

    _warn_unused(hermes, "hermes", _HERMES_KNOWN_KEYS)
    collisions_section = parsed.get("collisions", {})
    if collisions_section and "include_collisions" in run_flags:
        _warn_unused(collisions_section, "collisions", _COLLISIONS_KNOWN_KEYS, ignored_keys=_COLLISIONS_IGNORED_KEYS)

    charge_exchange_section = parsed.get("charge_exchange", {})
    if charge_exchange_section:
        _warn_unused(charge_exchange_section, "charge_exchange", _CHARGE_EXCHANGE_KNOWN_KEYS)

    vorticity_section = parsed.get("vorticity", {})
    if vorticity_section:
        _warn_unused(vorticity_section, "vorticity", _VORTICITY_KNOWN_KEYS)

    sheath_closure_section = parsed.get("sheath_closure", {})
    if sheath_closure_section:
        _warn_unused(sheath_closure_section, "sheath_closure", _SHEATH_CLOSURE_KNOWN_KEYS)
    if "include_sheath_closure" in run_flags and "connection_length" not in sheath_closure_section:
        raise LoaderError(
            "[sheath_closure] is missing 'connection_length' -- real hermes-3 has no default "
            "for this key (options[...].as<BoutReal>(), not .withDefault<>())"
        )

    solver_section = parsed.get("solver", {})
    if solver_section:
        _warn_unused(solver_section, "solver", _SOLVER_KNOWN_KEYS, ignored_keys=_SOLVER_IGNORED_KEYS)
    solver_defaults = SolverConfig()
    mms = bool(solver_section["mms"]) if "mms" in solver_section else solver_defaults.mms
    solver = SolverConfig(
        max_steps=int(solver_section["mxstep"]) if "mxstep" in solver_section else solver_defaults.max_steps,
        rtol=float(solver_section["rtol"]) if "rtol" in solver_section else solver_defaults.rtol,
        atol=float(solver_section["atol"]) if "atol" in solver_section else solver_defaults.atol,
        mms=mms,
        mms_initialise=bool(solver_section["mms_initialise"]) if "mms_initialise" in solver_section else mms,
        backend=str(solver_section["backend"]).strip() if "backend" in solver_section else solver_defaults.backend,
        precondition=(
            bool(solver_section["precondition"]) if "precondition" in solver_section
            else solver_defaults.precondition
        ),
        precondition_probes=(
            int(solver_section["precondition_probes"]) if "precondition_probes" in solver_section
            else solver_defaults.precondition_probes
        ),
        precondition_mode=(
            str(solver_section["precondition_mode"]).strip() if "precondition_mode" in solver_section
            else solver_defaults.precondition_mode
        ),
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
        # bsting_lite-specific: hermes-3's own [vorticity:laplacian] section
        # (type=petsc, ksptype=..., etc.) selects among BOUT++'s PETSc
        # backends, which have no bsting_lite equivalent (see cli/run.py's
        # UnusedOptionWarning for that whole sub-section) -- this is a
        # separate, bsting_lite-only key naming one of the 5 production
        # RunConfig.vorticity_laplacian_method choices (task #109) instead,
        # so any of dense/banded/chebyshev/dense_fixed_krylov/relax is
        # reachable from a real BOUT.inp file, not just the "dense" default.
        **(
            {"vorticity_laplacian_method": str(vorticity_section["laplacian_method"]).strip()}
            if "laplacian_method" in vorticity_section else {}
        ),
        **(
            {
                "sheath_closure_connection_length": (
                    _eval_scalar(sheath_closure_section["connection_length"]) / normalization.rho_s0
                ),
                "sheath_closure_gamma": (
                    _eval_scalar(sheath_closure_section["sheath_gamma"])
                    if "sheath_gamma" in sheath_closure_section else 6.5
                ),
                "sheath_closure_gamma_ions": (
                    _eval_scalar(sheath_closure_section["sheath_gamma_ions"])
                    if "sheath_gamma_ions" in sheath_closure_section else 2.0
                ),
                "sheath_closure_potential_offset": (
                    _eval_scalar(sheath_closure_section["potential_offset"])
                    if "potential_offset" in sheath_closure_section else 0.0
                ),
                "sheath_closure_sinks": (
                    bool(sheath_closure_section["sinks"]) if "sinks" in sheath_closure_section else False
                ),
            }
            if sheath_closure_section else {}
        ),
        **(
            {
                "collisions_momentum_factor": (
                    _eval_scalar(collisions_section["momentum_factor"])
                    if "momentum_factor" in collisions_section else 1.0
                ),
                "collisions_energy_factor": (
                    _eval_scalar(collisions_section["energy_factor"])
                    if "energy_factor" in collisions_section else 1.0
                ),
            }
            if collisions_section else {}
        ),
        **(
            {
                "charge_exchange_no_neutral_cx_mom_gain": bool(
                    charge_exchange_section["no_neutral_cx_mom_gain"]
                ),
            }
            if "no_neutral_cx_mom_gain" in charge_exchange_section else {}
        ),
        **run_flags,
    )
    run_config.validate()
    return run_config


def load_initial_state(
    bout_inp_path: str | Path, raw_grid: RawGrid, run_config: RunConfig, geometry: Geometry,
) -> State:
    """Evaluate every evolved field's ``function =`` initial condition
    (the same expressions hermes-3's own FieldFactory evaluates) into a
    real ``State`` pytree on ``raw_grid``'s shape.

    A missing section or missing ``function=`` defaults to an all-zero
    field -- matching real hermes-3's own ``FieldFactory`` default for an
    unspecified initial condition, not an error. In particular this means
    a species using ``quasineutral``/``zero_current`` (density/momentum
    algebraically derived from other species every ``rhs()`` call, see
    ``physics/rhs.py::_resolve_closures``) needs no ``[N{name}]``/
    ``[NV{name}]`` section at all: real hermes-3 examples using those
    closures (e.g. an electron species under `quasineutral, zero_current`)
    never define one either -- the placeholder initial value is
    immediately overwritten and never actually used.

    X guard cells of a field with a declared boundary condition
    (``SpeciesConfig.{density,momentum,pressure}_bc``) are then corrected
    via ``physics/boundary_x.py::apply_x_boundary`` -- ``FieldFactory``'s
    raw expression evaluation covers the *whole* grid including guard
    cells (just continuing the analytic function, e.g. a straight line for
    a linear ``function=``), but real BOUT++ immediately applies the
    field's own boundary condition on top of that before the model ever
    sees it (matching ``physics/boundary_x.py``'s own module docstring for
    the *transient* per-``rhs()`` case; this is the *initial* application,
    at the same point real BOUT++'s ``init()`` does it). Confirmed against
    two independent real hermes-3 references, not assumed (task #142,
    2026-07-16): both a mixed dirichlet_o2/neumann case (Helios G1600) and
    a pure-neumann case (``thermal_conduction_curved``) match hermes-3's
    own dumped t=0 guard-cell values to machine precision once this
    correction is applied, and do *not* match without it."""
    parsed = load_bout_inp(bout_inp_path)
    x, y, z = build_xyz_arrays(raw_grid)
    mxg = run_config.mxg

    species_state: dict[str, dict[str, jnp.ndarray]] = {}
    for sp in run_config.species_config:
        entry: dict[str, jnp.ndarray] = {}
        for prefix, field_key, bc, solution in (
            ("N", "density", sp.density_bc, sp.density_solution),
            ("NV", "momentum", sp.momentum_bc, sp.momentum_solution),
            ("P", "pressure", sp.pressure_bc, sp.pressure_solution),
        ):
            section_name = f"{prefix}{sp.name}"
            section = parsed.get(section_name)
            if run_config.solver.mms_initialise and solution is not None:
                # Real BOUT-dev's Solver::add(): "Load solution at t = 0"
                # (solver.cxx:169-177/232-240) -- replaces the normal
                # function=-driven IC entirely, not layered on top of it.
                value = solution
            elif section is None or "function" not in section:
                value = jnp.zeros_like(x)
            else:
                resolve = make_resolver(parsed, [section_name], normalization=run_config.normalization)
                value = _eval_field(section["function"], x, y, z, resolve)
            if bc is not None:
                inner, outer = bc
                value = apply_x_boundary(value, geometry.dx, mxg, inner, outer)
            entry[field_key] = value
        species_state[sp.name] = entry

    fields: dict[str, jnp.ndarray] = {}
    if run_config.include_vorticity:
        section = parsed.get("Vort")
        if section is None or "function" not in section:
            fields["vorticity"] = jnp.zeros_like(x)
        else:
            _warn_unused(section, "Vort", _VORT_IC_KNOWN_KEYS)
            resolve = make_resolver(parsed, ["Vort"], normalization=run_config.normalization)
            fields["vorticity"] = _eval_field(section["function"], x, y, z, resolve)

    state: State = {"species": species_state, "fields": fields}
    if run_config.include_vorticity and run_config.vorticity_laplacian_method == "relax":
        state = add_phi1(state, fields["vorticity"].shape)
    return state
