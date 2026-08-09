"""Seed a new (typically higher-resolution) bsting_lite run directory with an
initial condition interpolated from a converged run at a different grid
resolution, so the new run can start with ``restart=true`` instead of
bsting_lite's usual analytic ``function=``-driven cold start.

Motivation: a converged low-resolution trajectory is a much better starting
point for a Newton-based implicit solver (backward_euler) at a much finer
resolution than the flat/analytic initial guess is -- same principle as
task #209/#210's flat-temperature initial-guess fix, one level up (across
resolutions instead of within one).

How it works
------------
Both the source and target grids share the same *physical* (x, y, z)
parametrization (x in [0, 1] radially, y and z in [0, 2*pi), both periodic)
regardless of their nx/ny/nz -- see ``config/coordinates.py::build_xyz_arrays``.
So every field is interpolated in that shared coordinate space:

1. Load the source run's last saved output (every genuinely time-integrated
   species field: density/momentum/pressure, matching the exact selection
   logic ``io/output.py::load_restart_state`` uses -- a quasineutral/
   fixed_fraction species has no density state, a zero_current species has
   no momentum state, etc.).
2. For each field, build a ``scipy.interpolate.RegularGridInterpolator`` over
   the source's 1D x/y/z coordinate vectors, with the y and z axes padded by
   one wrapped sample on each side (same technique used to fix the periodic
   mgrid phi-coordinate bug in zoidberg's field tracer -- see PARITY.md task
   #212) so the periodic seam interpolates smoothly instead of needing an
   explicit modulo at query time. x is left non-periodic; out-of-range x
   queries (there normally are none, target and source share the same core/
   edge extent) extrapolate via the interpolator's own nearest-neighbour
   fallback.
3. Evaluate at every target grid point, and write the result into the
   target run directory as a ``BOUT.dmp.0.nc`` in exactly the format
   ``write_bout_dump``/``append_bout_dump_output`` produce (unlimited ``t``
   dimension), so the target run picks it up automatically via
   ``restart=true`` -- no new loading code needed in ``cli/run.py`` itself.

Usage
-----
    python -m scripts.warm_start_interpolate \\
        --source-dir /scratch/.../low_res_run/data \\
        --target-dir /scratch/.../high_res_run/data

``--target-dir`` must already contain a ``BOUT.inp`` pointing at the target
(higher-resolution) grid file -- this script only writes the initial
``BOUT.dmp.0.nc`` there, it does not create or modify ``BOUT.inp``. After
running this script, start the actual simulation with::

    python -m bsting_lite.cli.run -d <target-dir> nout=<N> restart=true
"""

from __future__ import annotations

import argparse
import dataclasses
from pathlib import Path

import jax.numpy as jnp
import numpy as np
import xarray as xr
from scipy.interpolate import RegularGridInterpolator

from bsting_lite.config.coordinates import build_xyz_arrays
from bsting_lite.config.loader import load_bout_inp, load_initial_state, load_run_config
from bsting_lite.grid.geometry import build_geometry, normalize_geometry
from bsting_lite.grid.gridfile import load_raw_grid
from bsting_lite.fci.transform import build_fci_transform
from bsting_lite.io.output import _FIELD_KEY_TO_PREFIX, write_bout_dump


def _periodic_interpolator(coord_1d: np.ndarray, values: np.ndarray, axis: int) -> np.ndarray:
    """Pad ``values`` along ``axis`` by one wrapped sample on each side, and
    return the correspondingly-extended 1D coordinate vector.

    ``coord_1d`` is assumed to span [0, 2*pi) uniformly (bsting_lite's own
    normalized y/z convention). The padded coordinate vector extends one
    step past each end (into [-dc, 2*pi + dc)) so a RegularGridInterpolator
    built over it never needs an explicit out-of-range/modulo query for any
    physically valid target point in [0, 2*pi).
    """
    n = coord_1d.shape[0]
    dc = 2 * np.pi / n
    coord_padded = np.concatenate([[coord_1d[0] - dc], coord_1d, [coord_1d[-1] + dc]])
    values_padded = np.concatenate(
        [np.take(values, [-1], axis=axis), values, np.take(values, [0], axis=axis)], axis=axis
    )
    return coord_padded, values_padded


def interpolate_field(
    source_xyz: tuple[np.ndarray, np.ndarray, np.ndarray],
    source_field: np.ndarray,
    target_xyz: tuple[np.ndarray, np.ndarray, np.ndarray],
) -> np.ndarray:
    """Interpolate one field from the source grid's (x, y, z) onto the
    target grid's (x, y, z). x is treated as non-periodic; y and z are
    periodic over [0, 2*pi)."""
    x_lo, y_lo, z_lo = source_xyz
    y_lo_pad, field_y_pad = _periodic_interpolator(y_lo, source_field, axis=1)
    z_lo_pad, field_padded = _periodic_interpolator(z_lo, field_y_pad, axis=2)

    interp = RegularGridInterpolator(
        (x_lo, y_lo_pad, z_lo_pad), field_padded, bounds_error=False, fill_value=None
    )

    x_hi, y_hi, z_hi = target_xyz
    nx_hi, ny_hi, nz_hi = x_hi.shape[0], y_hi.shape[0], z_hi.shape[0]
    Xg, Yg, Zg = np.meshgrid(x_hi, y_hi, z_hi, indexing="ij")
    pts = np.stack([Xg.ravel(), Yg.ravel(), Zg.ravel()], axis=-1)
    out = interp(pts).reshape(nx_hi, ny_hi, nz_hi)
    return out


def _load_setup(bout_inp_path: Path):
    parsed = load_bout_inp(bout_inp_path)
    mesh_section = parsed.get("mesh") or {}
    grid_file = Path(str(mesh_section.get("file")))
    if not grid_file.is_absolute():
        grid_file = bout_inp_path.parent / grid_file
    raw_grid = load_raw_grid(grid_file)
    run_config = load_run_config(bout_inp_path, raw_grid)
    geometry = normalize_geometry(build_geometry(raw_grid, toroidal_y=True), run_config.normalization)
    transform = build_fci_transform(raw_grid)
    return raw_grid, run_config, geometry, transform, grid_file


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--source-dir", required=True, type=Path, help="Converged low(er)-resolution run's data dir")
    ap.add_argument("--target-dir", required=True, type=Path, help="New run's data dir (must already have BOUT.inp)")
    args = ap.parse_args()

    source_bout_inp = args.source_dir / "BOUT.inp"
    target_bout_inp = args.target_dir / "BOUT.inp"
    source_dmp = args.source_dir / "BOUT.dmp.0.nc"
    if not source_dmp.exists():
        raise SystemExit(f"No dump found at {source_dmp}")

    print(f"Loading source setup from {source_bout_inp}")
    src_raw_grid, src_run_config, _src_geom, _src_xform, _src_gf = _load_setup(source_bout_inp)
    print(f"Loading target setup from {target_bout_inp}")
    tgt_raw_grid, tgt_run_config, tgt_geometry, tgt_transform, _tgt_gf = _load_setup(target_bout_inp)

    print(f"source grid: nx={src_raw_grid.nx} ny={src_raw_grid.ny} nz={src_raw_grid.nz}")
    print(f"target grid: nx={tgt_raw_grid.nx} ny={tgt_raw_grid.ny} nz={tgt_raw_grid.nz}")

    src_x, src_y, src_z = build_xyz_arrays(src_raw_grid)
    src_xyz_1d = (np.asarray(src_x)[:, 0, 0], np.asarray(src_y)[0, :, 0], np.asarray(src_z)[0, 0, :])
    tgt_x, tgt_y, tgt_z = build_xyz_arrays(tgt_raw_grid)
    tgt_xyz_1d = (np.asarray(tgt_x)[:, 0, 0], np.asarray(tgt_y)[0, :, 0], np.asarray(tgt_z)[0, 0, :])

    print(f"Reading final output from {source_dmp}")
    with xr.open_dataset(source_dmp) as ds:
        t_final = float(ds["t_array"].isel(t=-1).values)
        print(f"source final t = {t_final:.6e}")

        # Fresh target-grid state as the structural template (matching
        # load_restart_state's own base_state pattern) -- this correctly
        # handles species with no density/momentum state (quasineutral,
        # zero_current, fixed_fraction) for free, since we only overwrite
        # entries the loop below actually touches.
        state0 = load_initial_state(target_bout_inp, tgt_raw_grid, tgt_run_config, tgt_geometry)

        species_state = dict(state0["species"])
        for sp in tgt_run_config.species_config:
            base_entry = dict(species_state.get(sp.name, {}))
            for field_key, prefix in _FIELD_KEY_TO_PREFIX.items():
                if field_key not in base_entry:
                    continue
                if field_key == "density" and (sp.quasineutral or sp.fixed_fraction is not None):
                    continue
                if field_key == "momentum" and sp.zero_current:
                    continue
                varname = f"{prefix}{sp.name}"
                if varname not in ds:
                    print(f"  {varname}: not in source dump, leaving target's own IC")
                    continue
                source_field = np.asarray(ds[varname].isel(t=-1).values, dtype="float64")
                print(f"  interpolating {varname}: {source_field.shape} -> "
                      f"({tgt_raw_grid.nx},{tgt_raw_grid.ny},{tgt_raw_grid.nz})")
                interpolated = interpolate_field(src_xyz_1d, source_field, tgt_xyz_1d)
                base_entry[field_key] = jnp.asarray(interpolated, dtype="float64")
            species_state[sp.name] = base_entry

        fields = dict(state0["fields"])
        for extra_name, key in (("Vort", "vorticity"), ("phi1", "phi1")):
            if key in fields and extra_name in ds:
                source_field = np.asarray(ds[extra_name].isel(t=-1).values, dtype="float64")
                print(f"  interpolating {extra_name}: {source_field.shape} -> "
                      f"({tgt_raw_grid.nx},{tgt_raw_grid.ny},{tgt_raw_grid.nz})")
                fields[key] = jnp.asarray(interpolate_field(src_xyz_1d, source_field, tgt_xyz_1d), dtype="float64")

    state_seed = {"species": species_state, "fields": fields}
    trajectory_nt1 = {
        "species": {name: {k: v[None] for k, v in entry.items()} for name, entry in species_state.items()},
        "fields": {k: v[None] for k, v in fields.items()},
    }

    args.target_dir.mkdir(parents=True, exist_ok=True)
    out_path = write_bout_dump(
        out_dir=args.target_dir,
        run_config=tgt_run_config,
        raw_grid=tgt_raw_grid,
        geometry=tgt_geometry,
        bout_inp_path=target_bout_inp,
        ts=np.asarray([t_final]),
        trajectory=trajectory_nt1,
        transform=tgt_transform,
        unlimited_dims=["t"],
    )
    print(f"\nWrote warm-start seed to {out_path}")
    print(f"Now run: python -m bsting_lite.cli.run -d {args.target_dir} nout=<N> restart=true")


if __name__ == "__main__":
    main()
