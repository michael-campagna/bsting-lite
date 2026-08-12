"""NetCDF writer producing hermes-3-style BOUT.dmp output.

Goal: a bsting_lite run directory should be readable by the same tools used
for real BSTING/hermes-3 runs -- in particular ``xhermes.open(run_dir)``
(the same directory ``BOUT.inp``/``BOUT.dmp.*.nc`` already live in, no
further nesting), which is what ``$HOME/process_outputs/read_hermes.py``
calls.

Two things confirmed empirically against a real hermes-3 dump (see
PARITY.md's io change-log) shaped this design:

- ``xhermes.open()`` always builds ``inputfilepath = <dir>/BOUT.settings``
  and hands it to ``boutdata.data.BoutOptionsFile`` -- the *same* parser
  class used for BOUT.inp (same ``[section]`` / ``key = value`` grammar; the
  ``# type: ..., doc: ..., source: ...`` trailing comments real BOUT++
  writes are not required). So a plain copy of the run's own BOUT.inp at
  ``data/BOUT.settings`` parses cleanly and gives xhermes everything it
  reads out of ``ds.attrs["options"]`` (component list, per-species
  options, etc) -- no need to reproduce BOUT++'s full resolved-option-tree
  dump with defaults/docs filled in.
- ``xhermes.load.open_hermesdataset`` auto-annotates ``units``/``conversion``
  attrs for any 4D variable it doesn't already recognise, purely from its
  name prefix ("N"/"NV"/"T"/"V"/"P"/"phi") and for the fixed set of static
  geometry names ("dx", "dy", "dz", "J", "g11", ... "g_33") -- *without*
  needing ``ds.attrs["geometry"]`` to be set to "fci"/"toroidal" (confirmed:
  a real curved-grid FCI hermes-3 dump has ``geometry == ""`` and still
  loads and unnormalises correctly). So this writer only needs to set
  ``units``/``conversion`` explicitly where that name-prefix heuristic would
  be wrong -- just "Vort" (its own name starts with "V", the velocity
  prefix) -- everything else is left unset and filled in by xhermes itself.

bsting_lite's own State/Geometry are already normalized in exactly hermes-3's
rho_s0/Cs0/Omega_ci/Nnorm/Tnorm/Bnorm scheme (this is what the parity tests
diff against hermes-3's raw dump values at machine precision), so no unit
conversion happens in this writer -- the arrays are written exactly as
computed.
"""

from __future__ import annotations

import os
import shutil
import uuid
from pathlib import Path

import jax.numpy as jnp
import jax.tree_util as jtu
import netCDF4
import numpy as np
import xarray as xr

from bsting_lite.config.normalization import MP, QE, Normalization
from bsting_lite.config.schema import RunConfig
from bsting_lite.fci.transform import FCITransform
from bsting_lite.grid.geometry import Geometry
from bsting_lite.grid.gridfile import RawGrid
from bsting_lite.physics.rhs import (
    compute_anomalous_energy_source_trajectory,
    compute_closure_species_trajectory,
    compute_phi_trajectory,
)
from bsting_lite.physics.state import State

BOUT_VERSION = 5.2  # format-compatibility marker, matches the BOUT-dev version validated against


def _scalar(value, dtype: str, **attrs) -> xr.DataArray:
    return xr.DataArray(np.asarray(value, dtype=dtype), attrs=attrs)


def _mesh_and_topology_scalars(raw_grid: RawGrid) -> dict[str, xr.DataArray]:
    """Mesh-size and (trivial, single-region) topology metadata.

    bsting_lite never domain-decomposes (NXPE=NYPE=NZPE=1) and has no
    separatrix/divertor topology (FCI/stellarator grids) -- ixseps1/2 are
    set past the last valid x index ("no separatrix anywhere in the grid"),
    and jyseps1_1/2_1/1_2/2_2 + ny_inner follow the same single-core-region
    pattern BOUT++ itself assigns to this kind of grid (confirmed against a
    real hermes-3 dump on the same grid file: jyseps1_1=-1, jyseps2_1 ==
    jyseps1_2 == ny//2, jyseps2_2 == ny-1).
    """
    nx, ny, nz, mxg = raw_grid.nx, raw_grid.ny, raw_grid.nz, raw_grid.mxg
    ny_inner = ny // 2
    src = {"source": "BoutMesh"}
    return {
        "nx": _scalar(nx, "int32", **src),
        "ny": _scalar(ny, "int32", **src),
        "nz": _scalar(nz, "int32", **src),
        "MXG": _scalar(mxg, "int32", **src),
        "MYG": _scalar(0, "int32", **src),
        "MZG": _scalar(0, "int32", **src),
        "MXSUB": _scalar(nx - 2 * mxg, "int32", **src),
        "MYSUB": _scalar(ny, "int32", **src),
        "MZSUB": _scalar(nz, "int32", **src),
        "NXPE": _scalar(1, "int32", **src),
        "NYPE": _scalar(1, "int32", **src),
        "NZPE": _scalar(1, "int32", **src),
        "MYPE": _scalar(0, "int32", **src),
        "PE_XIND": _scalar(0, "int32", **src),
        "PE_YIND": _scalar(0, "int32", **src),
        "zperiod": _scalar(1, "int32", **src),
        "ZMIN": _scalar(0.0, "float64", **src),
        "ZMAX": _scalar(1.0, "float64", **src),
        "ixseps1": _scalar(nx + 1, "int32", **src),
        "ixseps2": _scalar(nx + 1, "int32", **src),
        "jyseps1_1": _scalar(-1, "int32", **src),
        "jyseps2_1": _scalar(ny_inner, "int32", **src),
        "jyseps1_2": _scalar(ny_inner, "int32", **src),
        "jyseps2_2": _scalar(ny - 1, "int32", **src),
        "ny_inner": _scalar(ny_inner, "int32", **src),
        # Tells xbout our metric tensor is a genuine 3D (per-z-plane) field,
        # not an axisymmetric 2D one linearly extended in z -- true for any
        # FCI grid. Without this, xbout falls back to a strict nz*dz ==
        # 2*pi*(ZMAX-ZMIN) check that FCI's non-uniform dz legitimately
        # fails, and warns.
        "use_metric_3d": _scalar(1, "int32", **src),
    }


def _normalization_scalars(normalization: Normalization) -> dict[str, xr.DataArray]:
    n = normalization
    attrs_for = {
        "Tnorm": ("temperature normalisation", "temperature normalisation", "eV"),
        "Nnorm": ("Number density normalisation", "density normalisation", "m^-3"),
        "Bnorm": ("Magnetic field normalisation", "magnetic field normalisation", "T"),
        "Cs0": ("Sound speed normalisation", "velocity normalisation", "m/s"),
        "Omega_ci": ("Cyclotron frequency normalisation", "frequency normalisation", "s^-1"),
        "rho_s0": ("Gyro-radius length normalisation", "length normalisation", "m"),
    }
    out = {}
    for name, (long_name, standard_name, units) in attrs_for.items():
        out[name] = _scalar(
            getattr(n, name),
            "float64",
            conversion=np.int32(1),
            long_name=long_name,
            standard_name=standard_name,
            units=units,
            source="",
        )
    return out


def _geometry_fields(
    raw_grid: RawGrid, geometry: Geometry, transform: FCITransform | None
) -> dict[str, xr.DataArray]:
    dims = ("x", "y", "z")
    coord_attrs = {"cell_location": "CELL_CENTRE", "direction_y": "Standard", "direction_z": "Standard"}
    fields = {
        "R": (raw_grid.R, "FCI"),
        "Z": (raw_grid.Z, "FCI"),
        "Bxy": (geometry.Bxy, "Coordinates"),
        "J": (geometry.J, "Coordinates"),
        "dx": (geometry.dx, "Coordinates"),
        "dy": (geometry.dy, "Coordinates"),
        "dz": (geometry.dz, "Coordinates"),
        "g11": (geometry.g11, "Coordinates"),
        "g22": (geometry.g22, "Coordinates"),
        "g33": (geometry.g33, "Coordinates"),
        "g12": (geometry.g12, "Coordinates"),
        "g13": (geometry.g13, "Coordinates"),
        "g23": (geometry.g23, "Coordinates"),
        "g_11": (geometry.g_11, "Coordinates"),
        "g_22": (geometry.g_22, "Coordinates"),
        "g_33": (geometry.g_33, "Coordinates"),
        "g_12": (geometry.g_12, "Coordinates"),
        "g_13": (geometry.g_13, "Coordinates"),
        "g_23": (geometry.g_23, "Coordinates"),
        "G1": (geometry.G1, "Coordinates"),
        "G3": (geometry.G3, "Coordinates"),
    }
    out = {
        name: xr.DataArray(
            np.asarray(value, dtype="float64"), dims=dims, attrs={**coord_attrs, "source": source}
        )
        for name, (value, source) in fields.items()
    }
    if transform is not None:
        out["has_bndry_yup"] = xr.DataArray(
            np.asarray(transform.forward.is_boundary, dtype="float64"),
            dims=dims,
            attrs={**coord_attrs, "source": "bsting_lite"},
        )
        out["has_bndry_ydown"] = xr.DataArray(
            np.asarray(transform.backward.is_boundary, dtype="float64"),
            dims=dims,
            attrs={**coord_attrs, "source": "bsting_lite"},
        )
    return out


_FIELD_KEY_TO_PREFIX = {"density": "N", "momentum": "NV", "pressure": "P"}


def _species_fields(
    run_config: RunConfig, normalization: Normalization, trajectory: State, geometry: Geometry | None = None,
    dagp_fv_factors: dict[str, jnp.ndarray] | None = None,
) -> dict[str, xr.DataArray]:
    dims = ("t", "x", "y", "z")
    attrs_base = {"cell_location": "CELL_CENTRE", "direction_y": "Standard", "direction_z": "Standard"}
    out: dict[str, xr.DataArray] = {}

    # quasineutral/zero_current/fixed_fraction species never get their
    # derived density/velocity written back into the integrated State (no
    # ddt for a non-evolved field) -- the raw trajectory below would
    # otherwise dump a value frozen at the initial-condition placeholder for
    # every single saved snapshot. Recomputed here the same way phi is
    # (compute_phi_trajectory, above) -- see compute_closure_species_
    # trajectory's own docstring.
    closure_N = closure_V = None
    if any(sp.quasineutral or sp.zero_current or sp.fixed_fraction is not None for sp in run_config.species_config):
        closure_N, closure_V = compute_closure_species_trajectory(run_config, trajectory)

    for sp in run_config.species_config:
        entry = trajectory["species"].get(sp.name)
        if entry is None:
            continue

        arrays = {k: np.asarray(v, dtype="float64") for k, v in entry.items()}
        if closure_N is not None and (sp.quasineutral or sp.fixed_fraction is not None):
            arrays["density"] = np.asarray(closure_N[sp.name], dtype="float64")

        # zero_current: real hermes-3's own zero_current.cxx never writes
        # "NV{name}" at all -- EvolveMomentum (the component that registers
        # NV as a solver-integrated variable) is only instantiated for a
        # species with evolve_momentum, and zero_current.cxx's own
        # outputVars() writes only "V{name}". So "NV{name}" is skipped
        # entirely here for such a species, rather than inventing a
        # momentum value hermes-3 itself never produces.
        skip_momentum = closure_V is not None and sp.zero_current

        for field_key, prefix in _FIELD_KEY_TO_PREFIX.items():
            if field_key not in arrays:
                continue
            if field_key == "momentum" and skip_momentum:
                continue
            varname = f"{prefix}{sp.name}"
            out[varname] = xr.DataArray(
                arrays[field_key],
                dims=dims,
                attrs={**attrs_base, "source": "bsting_lite", "species": sp.name, "long_name": varname},
            )

        # Diagnostic-only T/V, matching hermes-3's own evolve_pressure/
        # evolve_momentum outputs -- simple algebraic quantities recomputed
        # here from the saved trajectory, not fed back into any physics.
        if "density" in arrays and "pressure" in arrays:
            N_floor = np.maximum(arrays["density"], sp.density_floor)
            T = arrays["pressure"] / N_floor
            out[f"T{sp.name}"] = xr.DataArray(
                T,
                dims=dims,
                attrs={
                    **attrs_base,
                    "source": "bsting_lite",
                    "species": sp.name,
                    "conversion": normalization.Tnorm,
                    "units": "eV",
                    "standard_name": "temperature",
                    "long_name": f"{sp.name} temperature",
                },
            )
        if skip_momentum:
            # zero_current_velocity is the real closure value itself --
            # write it directly (exactly what zero_current.cxx's own
            # outputVars() does), not re-derived through a momentum
            # round-trip (which would also introduce a spurious floor
            # mismatch: zero_current's own formula floors N at a hardcoded
            # 1e-5, not this species' possibly-different density_floor).
            V = np.asarray(closure_V[sp.name], dtype="float64")
            out[f"V{sp.name}"] = xr.DataArray(
                V,
                dims=dims,
                attrs={
                    **attrs_base,
                    "source": "bsting_lite",
                    "species": sp.name,
                    "conversion": normalization.Cs0,
                    "units": "m / s",
                    "standard_name": "velocity",
                    "long_name": f"{sp.name} parallel velocity",
                },
            )
        elif "density" in arrays and "momentum" in arrays:
            N_floor = np.maximum(arrays["density"], sp.density_floor)
            V = arrays["momentum"] / (N_floor * sp.AA)
            out[f"V{sp.name}"] = xr.DataArray(
                V,
                dims=dims,
                attrs={
                    **attrs_base,
                    "source": "bsting_lite",
                    "species": sp.name,
                    "conversion": normalization.Cs0,
                    "units": "m / s",
                    "standard_name": "velocity",
                    "long_name": f"{sp.name} parallel velocity",
                },
            )

    Nnorm_conv = normalization.Nnorm
    Cs0_conv = MP * normalization.Nnorm * normalization.Cs0
    Pnorm_conv = QE * normalization.Tnorm * normalization.Nnorm
    for name, da in list(out.items()):
        if name[:2] == "NV":
            da.attrs.update(conversion=Cs0_conv, units="kg / m^2 / s", standard_name="momentum")
        elif name[0] == "N":
            da.attrs.update(conversion=Nnorm_conv, units="m^-3", standard_name="density")
        elif name[0] == "P":
            da.attrs.update(conversion=Pnorm_conv, units="Pa", standard_name="pressure")

    vort = trajectory.get("fields", {}).get("vorticity")
    if vort is not None:
        out["Vort"] = xr.DataArray(
            np.asarray(vort, dtype="float64"),
            dims=dims,
            attrs={
                **attrs_base,
                "source": "bsting_lite",
                "conversion": normalization.Nnorm * QE,
                "units": "C m^-3",
                "standard_name": "vorticity",
                "long_name": "vorticity",
            },
        )
        # phi is never part of the integrated State pytree (see
        # physics/state.py's module docstring) -- recovered here from the
        # saved Vort/pressure trajectory via the exact same solve_phi call
        # build_rhs's rhs() uses internally (physics/rhs.py::
        # compute_phi_trajectory), not a re-derivation. Explicit attrs
        # (not left to xhermes's own name-based auto-inference) matching a
        # real hermes-3 dump's own "phi" variable exactly (confirmed
        # directly: conversion == Tnorm, units "V", source "vorticity").
        if run_config.include_vorticity and geometry is not None:
            phi = compute_phi_trajectory(geometry, run_config, trajectory)
            out["phi"] = xr.DataArray(
                np.asarray(phi, dtype="float64"),
                dims=dims,
                attrs={
                    **attrs_base,
                    "source": "vorticity",
                    "conversion": normalization.Tnorm,
                    "units": "V",
                    "standard_name": "potential",
                    "long_name": "plasma potential",
                },
            )

    # phi1 (physics/state.py::add_phi1) -- the genuinely time-integrated
    # potential state for vorticity_laplacian_method="relax" (lambda_2 *
    # phi, not the same thing as the "phi" diagnostic above, which is
    # recomputed fresh from Vort/pressure every method). Not a real
    # hermes-3 dump variable name/convention -- written purely so a
    # restart (cli/run.py's restart=true) can restore this method's
    # actual state exactly rather than re-deriving an approximation of it.
    phi1 = trajectory.get("fields", {}).get("phi1")
    if phi1 is not None:
        out["phi1"] = xr.DataArray(
            np.asarray(phi1, dtype="float64"),
            dims=dims,
            attrs={
                **attrs_base,
                "source": "bsting_lite",
                "standard_name": "phi1",
                "long_name": "relax method's time-integrated potential state (lambda_2 * phi)",
            },
        )

    # Anomalous-diffusion (+ diamagnetic-drift) contribution to
    # energy_source, per species -- see compute_anomalous_energy_source_
    # trajectory's own docstring for exactly what this does and doesn't
    # include. Gated on dagp_fv_factors being supplied (callers only pass it
    # once any species actually declares anomalous coefficients, matching
    # _apply_anomalous_diffusion's own "skip species with no D/chi/nu set"
    # guard) so a caller that never threads it through (e.g. an older test
    # fixture) gets exactly the same output as before this diagnostic
    # existed, not a crash.
    if geometry is not None and dagp_fv_factors is not None:
        anomalous_species = [
            sp for sp in run_config.species_config
            if sp.anomalous_D is not None or sp.anomalous_chi is not None or sp.anomalous_nu is not None
        ]
        if anomalous_species:
            energy_source = compute_anomalous_energy_source_trajectory(
                run_config, geometry, dagp_fv_factors, trajectory,
            )
            # Same pressure-rate-to-physical conversion as every other
            # source term in this project (config/loader.py's
            # _SOURCE_NORM["P"] = QE * Nnorm * Tnorm * Omega_ci) -- energy_
            # source has units of d(normalized pressure)/d(normalized time).
            source_rate_conv = QE * normalization.Tnorm * normalization.Nnorm * normalization.Omega_ci
            for sp in anomalous_species:
                out[f"anomalous_energy_source_{sp.name}"] = xr.DataArray(
                    np.asarray(energy_source[sp.name], dtype="float64"),
                    dims=dims,
                    attrs={
                        **attrs_base,
                        "source": "bsting_lite",
                        "species": sp.name,
                        "conversion": source_rate_conv,
                        "units": "W m^-3",
                        "standard_name": "anomalous_energy_source",
                        "long_name": (
                            f"{sp.name} anomalous-diffusion (+ diamagnetic-drift if enabled) "
                            "contribution to energy_source -- NOT the full energy_source "
                            "(excludes collisions/thermal_conduction/sheath/ionisation)"
                        ),
                    },
                )
    return out


def write_bout_dump(
    out_dir: str | Path,
    *,
    run_config: RunConfig,
    raw_grid: RawGrid,
    geometry: Geometry,
    bout_inp_path: str | Path,
    ts: np.ndarray,
    trajectory: State,
    transform: FCITransform | None = None,
    unlimited_dims: list[str] | None = None,
    dt: float | None = None,
    dagp_fv_factors: dict[str, jnp.ndarray] | None = None,
) -> Path:
    """Write a bsting_lite trajectory as a hermes-3-style ``BOUT.dmp.0.nc``
    (plus copies of BOUT.inp/BOUT.settings) directly into ``out_dir``, so
    the run directory can be opened exactly like a real BSTING/hermes-3 run,
    e.g.::

        xhermes.open(out_dir)

    ``out_dir`` is the same directory real BOUT++/hermes-3 itself treats as
    "the data directory" -- BOUT.inp and BOUT.dmp.*.nc always live side by
    side there (confirmed directly against a real run's own layout), never
    one nested inside the other. In particular this is the *same* directory
    ``cli/run.py::run()`` already reads ``BOUT.inp`` from (``bout_inp_path =
    data_dir / "BOUT.inp"``) -- writing into a freshly-created ``out_dir /
    "data"`` subfolder here would silently produce a spurious double-nested
    ``data/data/BOUT.dmp.0.nc`` instead.

    Parameters
    ----------
    ts :
        Saved output times, shape ``(nt,)``, in the same normalized time
        units the RHS itself uses (i.e. whatever ``diffrax``'s ``sol.ts``
        gives back directly -- no conversion needed).
    trajectory :
        A ``State`` pytree whose leaves have shape ``(nt, nx, ny, nz)`` --
        exactly what diffrax's ``sol.ys`` gives back when integrating with
        ``SaveAt(ts=...)``.
    transform :
        Optional; if given, ``has_bndry_yup``/``has_bndry_ydown`` are written
        from its boundary masks.
    unlimited_dims :
        Passed through to ``xr.Dataset.to_netcdf``. Pass ``["t"]`` when this
        call is meant to seed a file that ``append_bout_dump_output`` (below)
        will grow afterward -- otherwise the ``t`` dimension is written at a
        fixed size and cannot be appended to later. Left ``None`` (fixed-size
        ``t``) for the normal one-shot-writer use (tests, profiling scripts,
        and the final full-trajectory write cli/run.py no longer needs on
        every output).
    dt :
        The integrator's current adaptive step size at this write, if
        known (``None`` for a fresh t=0 write, before any step has been
        taken). Persisted as a scalar ``last_dt`` variable so
        ``load_restart_state`` can hand it back as ``dt0`` on a
        ``restart=true`` resume -- without this, every restart silently
        re-pays the entire ramp-up from ``SolverConfig.dt0`` (typically
        1e-4) even after backward_euler had already grown ``dt`` to order
        1-10 by the time the process was interrupted.
        backward_euler.py's own within-process segment loop already
        carries ``dt`` forward correctly between outputs (``integrate()``'s
        ``dt = float(carry.dt)``); this only fixes the across-process
        (restart) case.
    """
    data_dir = Path(out_dir)
    data_dir.mkdir(parents=True, exist_ok=True)

    bout_inp_path = Path(bout_inp_path)
    for target_name in ("BOUT.inp", "BOUT.settings"):
        target = data_dir / target_name
        if target.resolve() != bout_inp_path.resolve():
            shutil.copyfile(bout_inp_path, target)

    ts = np.asarray(ts, dtype="float64")
    nt = ts.shape[0]

    data_vars: dict[str, xr.DataArray] = {}
    data_vars.update(_mesh_and_topology_scalars(raw_grid))
    data_vars.update(_normalization_scalars(run_config.normalization))
    data_vars.update(_geometry_fields(raw_grid, geometry, transform))
    data_vars.update(
        _species_fields(run_config, run_config.normalization, trajectory, geometry, dagp_fv_factors)
    )

    data_vars["t_array"] = xr.DataArray(
        ts,
        dims=("t",),
        attrs={
            "conversion": 1.0 / run_config.normalization.Omega_ci,
            "units": "s",
            "standard_name": "time",
            "long_name": "Time",
            "source": "",
        },
    )
    data_vars["tt"] = _scalar(ts[-1] if nt else 0.0, "float64", source="Solver")
    data_vars["hist_hi"] = _scalar(nt - 1, "int32", source="Solver")
    # Task #212 follow-up: see this function's own `dt` param docstring.
    data_vars["last_dt"] = _scalar(
        dt if dt is not None else np.nan, "float64",
        doc="backward_euler's adaptive dt at this write, for restart=true to resume from (bsting_lite-only)",
        source="bsting_lite",
    )
    data_vars["BOUT_VERSION"] = _scalar(BOUT_VERSION, "float64", source="")
    data_vars["run_id"] = xr.DataArray(str(uuid.uuid4()), attrs={"doc": "UUID for this simulation", "source": "bsting_lite"})

    ds = xr.Dataset(data_vars=data_vars)
    dmp_path = data_dir / "BOUT.dmp.0.nc"
    # Atomic write: a run killed mid-write (walltime, OOM) would otherwise
    # leave a truncated/corrupt BOUT.dmp.0.nc if we wrote directly to the
    # final path. os.replace() is a single filesystem rename, so the
    # final path always either has the previous complete write or the
    # new complete write, never a partial one -- needed for restart=true
    # to be able to trust this file always exists in a valid state to
    # resume from.
    tmp_path = dmp_path.with_suffix(".nc.tmp")
    ds.to_netcdf(tmp_path, unlimited_dims=unlimited_dims)
    os.replace(tmp_path, dmp_path)
    return dmp_path


def append_bout_dump_output(
    dmp_path: str | Path,
    *,
    run_config: RunConfig,
    geometry: Geometry,
    t: float,
    state: State,
    dt: float | None = None,
    dagp_fv_factors: dict[str, jnp.ndarray] | None = None,
) -> None:
    """Append a single new output to an existing ``BOUT.dmp.0.nc`` (created
    by ``write_bout_dump(..., unlimited_dims=["t"])``) in O(1) time/memory,
    instead of rebuilding and atomically rewriting the entire
    trajectory-so-far from scratch -- rebuilding costs O(n) per output
    (O(n^2) total across a run), whose repeated large transient
    allocations can exhaust host memory well before a production run
    finishes.

    Only the genuinely time-dependent fields (species N/NV/P/T/V, Vort,
    phi1, phi, t_array/tt/hist_hi/last_dt) are touched -- the static
    geometry/mesh/normalization scalars written once at file creation are
    left alone.

    Not atomic the way ``write_bout_dump``'s tmp-file-then-rename is: a
    crash mid-append could in principle leave the single newest record only
    partially written while every prior output stays intact and readable
    (real hermes-3/BOUT++ itself writes its own dump incrementally the same
    way, accepting the same narrow window). ``sync()`` after every field is
    written minimizes that window rather than eliminating it.

    ``dt``: see ``write_bout_dump``'s own docstring
    for why this is persisted -- ``None`` leaves ``last_dt`` at whatever
    the file creation call wrote (harmless: only the value at the *last*
    append is ever read back by ``load_restart_state``, and cli/run.py
    always has a real ``dt`` by the time any output past t=0 exists).
    """
    dmp_path = Path(dmp_path)
    single_step_trajectory = jtu.tree_map(lambda leaf: jnp.asarray(leaf)[None], state)
    fields = _species_fields(
        run_config, run_config.normalization, single_step_trajectory, geometry, dagp_fv_factors
    )

    with netCDF4.Dataset(dmp_path, "a") as nc:
        t_idx = nc.dimensions["t"].size
        for name, da in fields.items():
            if name not in nc.variables:
                # A field that only appears once some state (e.g. Vort/phi1)
                # first exists mid-run isn't possible here -- the pytree
                # structure is fixed for the run's whole duration (see
                # physics/state.py) -- but skip defensively rather than
                # crash a long run over a variable the initial-creation call
                # (which sees the same fixed structure) should already have
                # declared.
                continue
            nc.variables[name][t_idx] = np.asarray(da.values[0], dtype="float64")
        nc.variables["t_array"][t_idx] = np.float64(t)
        nc.variables["tt"][...] = np.float64(t)
        nc.variables["hist_hi"][...] = np.int32(t_idx)
        if dt is not None and "last_dt" in nc.variables:
            # "last_dt" in nc.variables: False for a dump created by an
            # older write_bout_dump that predates this variable -- skip
            # rather than KeyError, matching the same defensive pattern
            # used for `fields` above.
            nc.variables["last_dt"][...] = np.float64(dt)
        nc.sync()


def load_restart_state(
    dump_path: str | Path, run_config: RunConfig, base_state: State,
) -> tuple[float, State, int, float | None]:
    """Read an existing bsting_lite dump (written by ``write_bout_dump``/
    ``append_bout_dump_output``) back into
    ``(t0, state0, n_existing, last_dt)`` -- just the *last* saved output,
    not the whole history -- so a ``restart=true`` run can seed the
    integrator's starting point and know how many outputs already exist
    (the append index for its own next output, via
    ``append_bout_dump_output``). ``n_existing`` is also ``ds.sizes["t"]``,
    i.e. it already counts the ``t=0`` entry.

    ``last_dt``: the adaptive step size backward_euler
    had reached by the last write, or ``None`` if the dump predates this
    field (an older bsting_lite version) or is still NaN (a dump whose only
    record is the fresh t=0 write, before any step was ever taken) -- see
    ``write_bout_dump``'s own ``dt`` param docstring for why this exists.
    Callers should use it as ``dt0`` in place of ``SolverConfig.dt0`` when
    given, falling back to the config default otherwise.

    This returns only the final state, not the entire trajectory: the
    on-disk file already *is* the full history, and every output from here
    just appends one more record onto it -- reading only the last slice via
    ``.isel(t=-1)`` (lazy: xarray only pulls that one slice off disk, not
    the whole variable) keeps a restart from a run with many prior outputs
    just as cheap as one with few.

    No separate restart-file format needed: this project's own dump
    already writes every genuinely time-integrated field (species density/
    momentum/pressure, vorticity, phi1) at full float64 precision with no
    unit conversion (see this module's own docstring) -- unlike real BOUT++,
    which needs a distinct ``BOUT.restart.<rank>.nc`` format for reasons
    (per-rank MPI decomposition, configurable dump thinning/precision,
    solver-internal history) that don't apply to bsting_lite's single-
    process, always-full-precision, warm-start-from-y architecture.

    ``base_state`` -- typically a fresh ``load_initial_state(...)`` result
    -- supplies the field set each species/the ``fields`` dict actually
    carries (which varies: a quasineutral/zero_current species has no real
    ``density``/``momentum`` state; ``phi1``/``vorticity`` only exist when
    the run config enables them), deep-copied with only the genuinely-
    evolved entries overwritten from the dump. Deliberately does *not* load
    a quasineutral/fixed_fraction species' dumped ``N<name>`` back into its
    ``density`` slot, or a zero_current species' dumped ``V<name>`` back
    into ``momentum`` (there is no ``NV<name>`` for such a species -- see
    ``_species_fields``'s own ``skip_momentum`` note): that slot is never
    read by the RHS (recomputed fresh via the closure every call) so
    loading the wrong thing there would be functionally harmless, but would
    leave ``state0`` structurally inconsistent with what a fresh cold-start
    produces for no reason. ``phi_guess`` (the chebyshev warm-start seed) is
    never restored either, matching how it's never written in the first
    place -- callers should re-run ``seed_chebyshev_warm_start`` on
    ``state0`` afterward exactly as a fresh run does.
    """
    with netCDF4.Dataset(dump_path, "r") as nc:
        if not nc.dimensions["t"].isunlimited():
            raise RuntimeError(
                f"{dump_path}: this dump's 't' dimension is fixed-size, not unlimited -- it was "
                "written by an older bsting_lite version and can't be appended to "
                "(append_bout_dump_output requires 't' to be unlimited, set at file "
                "creation). restart=true isn't supported against it; start a fresh run instead."
            )

    with xr.open_dataset(dump_path) as ds:
        n_existing = ds.sizes["t"]
        t0 = float(ds["t_array"].isel(t=-1).values)

        species_state = {}
        for sp in run_config.species_config:
            base_entry = base_state["species"].get(sp.name, {})
            entry = dict(base_entry)
            for field_key, prefix in _FIELD_KEY_TO_PREFIX.items():
                if field_key not in base_entry:
                    continue
                if field_key == "density" and (sp.quasineutral or sp.fixed_fraction is not None):
                    continue
                if field_key == "momentum" and sp.zero_current:
                    continue
                varname = f"{prefix}{sp.name}"
                if varname not in ds:
                    continue
                entry[field_key] = jnp.asarray(ds[varname].isel(t=-1).values, dtype="float64")
            species_state[sp.name] = entry

        fields = dict(base_state["fields"])
        if "vorticity" in base_state["fields"] and "Vort" in ds:
            fields["vorticity"] = jnp.asarray(ds["Vort"].isel(t=-1).values, dtype="float64")
        if "phi1" in base_state["fields"] and "phi1" in ds:
            fields["phi1"] = jnp.asarray(ds["phi1"].isel(t=-1).values, dtype="float64")

        last_dt = None
        if "last_dt" in ds:
            candidate = float(ds["last_dt"].values)
            if not np.isnan(candidate):
                last_dt = candidate

    return t0, {"species": species_state, "fields": fields}, n_existing, last_dt
