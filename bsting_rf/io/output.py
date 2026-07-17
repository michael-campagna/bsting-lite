"""NetCDF writer producing hermes-3-style BOUT.dmp output.

Goal: a bsting_rf run directory should be readable by the same tools used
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

bsting_rf's own State/Geometry are already normalized in exactly hermes-3's
rho_s0/Cs0/Omega_ci/Nnorm/Tnorm/Bnorm scheme (this is what the parity tests
diff against hermes-3's raw dump values at machine precision), so no unit
conversion happens in this writer -- the arrays are written exactly as
computed.
"""

from __future__ import annotations

import shutil
import uuid
from pathlib import Path

import numpy as np
import xarray as xr

from bsting_rf.config.normalization import MP, QE, Normalization
from bsting_rf.config.schema import RunConfig
from bsting_rf.fci.transform import FCITransform
from bsting_rf.grid.geometry import Geometry
from bsting_rf.grid.gridfile import RawGrid
from bsting_rf.physics.rhs import compute_closure_species_trajectory, compute_phi_trajectory
from bsting_rf.physics.state import State

BOUT_VERSION = 5.2  # format-compatibility marker, matches the BOUT-dev version validated against


def _scalar(value, dtype: str, **attrs) -> xr.DataArray:
    return xr.DataArray(np.asarray(value, dtype=dtype), attrs=attrs)


def _mesh_and_topology_scalars(raw_grid: RawGrid) -> dict[str, xr.DataArray]:
    """Mesh-size and (trivial, single-region) topology metadata.

    bsting_rf never domain-decomposes (NXPE=NYPE=NZPE=1) and has no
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
            attrs={**coord_attrs, "source": "bsting_rf"},
        )
        out["has_bndry_ydown"] = xr.DataArray(
            np.asarray(transform.backward.is_boundary, dtype="float64"),
            dims=dims,
            attrs={**coord_attrs, "source": "bsting_rf"},
        )
    return out


_FIELD_KEY_TO_PREFIX = {"density": "N", "momentum": "NV", "pressure": "P"}


def _species_fields(
    run_config: RunConfig, normalization: Normalization, trajectory: State, geometry: Geometry | None = None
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
        # outputVars() writes only "V{name}" (confirmed directly against a
        # real dump: bsting_runs/helios_lowres_beuler_short's Ne/Ve exist,
        # NVe does not). So "NV{name}" is skipped entirely here for such a
        # species, rather than inventing a momentum value hermes-3 itself
        # never produces (an earlier version of this function did exactly
        # that, found wrong by a user's own review, task #141 follow-up).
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
                attrs={**attrs_base, "source": "bsting_rf", "species": sp.name, "long_name": varname},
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
                    "source": "bsting_rf",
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
                    "source": "bsting_rf",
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
                    "source": "bsting_rf",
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
                "source": "bsting_rf",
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
) -> Path:
    """Write a bsting_rf trajectory as a hermes-3-style ``BOUT.dmp.0.nc``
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
    ``data/data/BOUT.dmp.0.nc`` instead (a real bug this docstring/behavior
    previously had, found 2026-07-16 from a user's own run directory).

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
    data_vars.update(_species_fields(run_config, run_config.normalization, trajectory, geometry))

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
    data_vars["BOUT_VERSION"] = _scalar(BOUT_VERSION, "float64", source="")
    data_vars["run_id"] = xr.DataArray(str(uuid.uuid4()), attrs={"doc": "UUID for this simulation", "source": "bsting_rf"})

    ds = xr.Dataset(data_vars=data_vars)
    dmp_path = data_dir / "BOUT.dmp.0.nc"
    ds.to_netcdf(dmp_path)
    return dmp_path
