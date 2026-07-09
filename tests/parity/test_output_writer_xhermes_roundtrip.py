"""Confirms bsting_rf's io/output.py writer produces a run directory that
xhermes (via xbout's open_boutdataset) can actually open -- the same tool
$HOME/process_outputs/read_hermes.py uses on real BSTING/hermes-3 runs.

Builds a synthetic "trajectory" directly from hermes-3's own dumped fields
(3 saved timesteps of N/NV/P/Vort per species, read back out of a real
validation-run BOUT.dmp file) rather than running a real diffrax
integration -- this test is about the *output format*, not physics, so
reusing already-validated field values keeps it fast and gives an exact
round-trip check for free (write them out, read them back through xhermes,
confirm identical).
"""

from pathlib import Path

import numpy as np
import pytest
import xarray as xr

xhermes = pytest.importorskip("xhermes")

from bsting_rf.config.loader import load_run_config
from bsting_rf.fci.transform import build_fci_transform
from bsting_rf.grid.geometry import build_geometry, normalize_geometry
from bsting_rf.grid.gridfile import load_raw_grid
from bsting_rf.io.hermes3_dump import get_field
from bsting_rf.io.output import write_bout_dump

RUN_DIR = Path(__file__).parent.parent / "validation_runs" / "trajectory_all_physics_curved_with_sheath"
GRID_FILE = RUN_DIR / "W7X_smooth_fci_example_1.fci.grid.nc"
BOUT_INP = RUN_DIR / "data" / "BOUT.inp"
DMP_FILE = RUN_DIR / "data" / "BOUT.dmp.0.nc"

T_INDICES = (0, 1, 2)


def _build_trajectory(run_config):
    species = {}
    for sp in run_config.species_config:
        species[sp.name] = {
            field: np.stack(
                [get_field(DMP_FILE, f"{prefix}{sp.name}", t_index=t) for t in T_INDICES]
            )
            for field, prefix in (("density", "N"), ("momentum", "NV"), ("pressure", "P"))
        }
    fields = {}
    if run_config.include_vorticity:
        fields["vorticity"] = np.stack(
            [get_field(DMP_FILE, "Vort", t_index=t) for t in T_INDICES]
        )
    return {"species": species, "fields": fields}


@pytest.fixture(scope="module")
def written_run(tmp_path_factory):
    if not DMP_FILE.exists():
        pytest.skip(f"validation run not present: {DMP_FILE}")

    raw_grid = load_raw_grid(GRID_FILE)
    run_config = load_run_config(BOUT_INP, raw_grid)
    geometry = normalize_geometry(build_geometry(raw_grid, toroidal_y=True), run_config.normalization)
    transform = build_fci_transform(raw_grid)

    trajectory = _build_trajectory(run_config)
    with xr.open_dataset(DMP_FILE) as ds:
        ts = np.asarray(ds["t_array"].values[: len(T_INDICES)])

    out_dir = tmp_path_factory.mktemp("bout_dump_writer")
    write_bout_dump(
        out_dir,
        run_config=run_config,
        raw_grid=raw_grid,
        geometry=geometry,
        bout_inp_path=BOUT_INP,
        ts=ts,
        trajectory=trajectory,
        transform=transform,
    )
    return out_dir, raw_grid, run_config, trajectory


def test_xhermes_opens_the_written_run(written_run):
    out_dir, raw_grid, run_config, _ = written_run

    ds = xhermes.open(str(out_dir / "data"))

    assert set(ds.attrs["metadata"]["species"]) == set(run_config.species)
    for sp in run_config.species_config:
        assert f"N{sp.name}" in ds.data_vars
        assert f"NV{sp.name}" in ds.data_vars
        assert f"P{sp.name}" in ds.data_vars
    if run_config.include_vorticity:
        assert "Vort" in ds.data_vars

    # The copied BOUT.inp -> BOUT.settings should give xhermes a real
    # options tree, exactly as for a real hermes-3 run.
    assert set(ds.attrs["components"]) == {
        "h+", "e", "collisions", "vorticity", "sheath_boundary_parallel", "diamagnetic_drift_fci",
    }


def test_written_values_round_trip_exactly(written_run):
    out_dir, raw_grid, run_config, trajectory = written_run

    ds = xhermes.open(str(out_dir / "data"), unnormalise=False)
    mxg = raw_grid.mxg
    interior_x = slice(mxg, raw_grid.nx - mxg)

    for sp in run_config.species_config:
        for field, prefix in (("density", "N"), ("momentum", "NV"), ("pressure", "P")):
            mine = trajectory["species"][sp.name][field]
            theirs = ds[f"{prefix}{sp.name}"].values
            diff = np.abs(mine - theirs)[:, interior_x]
            assert diff.max() < 1e-12, f"{prefix}{sp.name}: max abs diff {diff.max():.3e}"

    if run_config.include_vorticity:
        mine = trajectory["fields"]["vorticity"]
        theirs = ds["Vort"].values
        diff = np.abs(mine - theirs)[:, interior_x]
        assert diff.max() < 1e-12, f"Vort: max abs diff {diff.max():.3e}"


def test_unnormalise_produces_physical_units(written_run):
    out_dir, raw_grid, run_config, trajectory = written_run

    ds = xhermes.open(str(out_dir / "data"), unnormalise=True)
    h_plus = next(sp for sp in run_config.species_config if sp.name == "h+")
    mxg = raw_grid.mxg
    interior_x = slice(mxg, raw_grid.nx - mxg)

    physical = ds["Nh+"].values[:, interior_x]
    expected = trajectory["species"]["h+"]["density"][:, interior_x] * run_config.normalization.Nnorm
    diff = np.abs(physical - expected)
    assert diff.max() / np.abs(expected).max() < 1e-10
