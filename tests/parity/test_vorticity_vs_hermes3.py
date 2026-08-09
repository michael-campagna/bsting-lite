"""Tier-2/3 parity check: bsting_lite's vorticity component
(physics/vorticity.py, wired into physics/rhs.py via
``config.include_vorticity``) against a real, compiled hermes-3 run -- the
piece that makes Phi genuinely self-consistent (evolved from Vort) instead
of prescribed (the earlier ExB-drift-only validation using hermes-3's
``adhoc_potential``).

Config uses every real *default* vorticity term (diamagnetic,
diamagnetic_polarisation, exb_advection+simplified) and leaves every real
default-*off* term off (viscosity, hyper, collisional_friction,
sheath_boundary, phi_boundary_relax, split_n0, damp_core_vorticity,
vort_dissipation, phi_sheath_dissipation). ``phi_dissipation`` (default
*true*, documented "[Recommended]") is turned off in this config only to
avoid needing an unrelated ``sound_speed`` component -- confirmed a genuine
no-op for FCI meshes regardless (see physics/vorticity.py's module
docstring and ``test_phi_dissipation_is_a_noop_for_fci`` below).

Real bug found in hermes-3 itself along the way: ``diagnose=true`` on
vorticity crashes when ``diamagnetic_bracketform=true`` (the FCI default)
-- ``outputVars()`` unconditionally writes the ``DivJdia`` diagnostic
whenever ``diamagnetic=true``, but ``DivJdia`` is only ever allocated in the
non-bracket-form (curvature-vector) branch. Worked around by using
``output_ddt=true`` alone (sufficient to get ``ddt(Vort)`` into the dump).
"""

from pathlib import Path

import numpy as np

from bsting_lite.config.normalization import Normalization
from bsting_lite.config.schema import RunConfig, SolverConfig, SpeciesConfig
from bsting_lite.fci.transform import build_fci_transform
from bsting_lite.grid.geometry import build_geometry, normalize_geometry
from bsting_lite.grid.gridfile import load_raw_grid
from bsting_lite.io.hermes3_dump import get_field
from bsting_lite.operators.finite_volume import build_fv_geometry
from bsting_lite.physics.rhs import build_rhs
from bsting_lite.physics.vorticity import (
    diamagnetic_vort_source,
    exb_advection_vort,
    parallel_current_vort_source,
)

RUN_DIR = Path(__file__).parent.parent / "validation_runs" / "vorticity_ny16"
GRID_FILE = RUN_DIR / "MMS_straight_slab_8_32_4_True.fci.grid.nc"
DMP_FILE = RUN_DIR / "data" / "BOUT.dmp.0.nc"

PHI_DISS_RUN_DIR = Path(__file__).parent.parent / "validation_runs" / "vorticity_phi_dissipation_ny16"
PHI_DISS_GRID_FILE = PHI_DISS_RUN_DIR / "MMS_straight_slab_8_32_4_True.fci.grid.nc"
PHI_DISS_DMP_FILE = PHI_DISS_RUN_DIR / "data" / "BOUT.dmp.0.nc"

NORMALIZATION = Normalization.from_reference_quantities(Tnorm=5.0, Nnorm=1e18, Bnorm=1.0)
AA_H, Z_H = 1.0, 1.0
AA_E, Z_E = 1.0 / 1836.0, -1.0
# pressure's looser tolerance reflects the Laplacian invert's own ~1.5e-8
# relative PETSc-convergence floor (see laplacian_ny16/vorticity_ny16
# metadata) propagating through phi into evolve_pressure's ExB/parallel
# terms -- not a wave_speed or geometry issue (density/momentum both
# achieve ~1e-9 to 1e-15 here).
TOL = {"density": 1e-9, "momentum": 1e-9, "pressure": 1e-8}


def _species_state(dmp_file, name):
    return {
        "density": get_field(dmp_file, f"N{name}", t_index=1),
        "momentum": get_field(dmp_file, f"NV{name}", t_index=1),
        "pressure": get_field(dmp_file, f"P{name}", t_index=1),
    }


def test_vorticity_matches_hermes3_via_rhs():
    if not DMP_FILE.exists():
        import pytest

        pytest.skip(f"validation run not present: {DMP_FILE}")

    raw_grid = load_raw_grid(GRID_FILE)
    geometry = normalize_geometry(build_geometry(raw_grid, toroidal_y=False), NORMALIZATION)
    transform = build_fci_transform(raw_grid)
    fv_geometry = build_fv_geometry(geometry, transform)

    config = RunConfig(
        grid_file=Path("unused"), normalization=NORMALIZATION, solver=SolverConfig(),
        species_config=(
            SpeciesConfig(name="h+", charge=Z_H, AA=AA_H,
                          evolve_density=True, evolve_momentum=True, evolve_pressure=True),
            SpeciesConfig(name="e", charge=Z_E, AA=AA_E, is_electron=True,
                          evolve_density=True, evolve_momentum=True, evolve_pressure=True),
        ),
        include_vorticity=True, vorticity_average_atomic_mass=1.0,
    )
    rhs = build_rhs(geometry, transform, fv_geometry, config)

    Vort = get_field(DMP_FILE, "Vort", t_index=1)
    state = {
        "species": {"h+": _species_state(DMP_FILE, "h+"), "e": _species_state(DMP_FILE, "e")},
        "fields": {"vorticity": Vort},
    }
    dstate = rhs(0.0, state, None)

    mxg = raw_grid.mxg
    interior_x = slice(mxg + 1, raw_grid.nx - mxg - 1)
    not_boundary = ~np.asarray(transform.forward.is_boundary) & ~np.asarray(
        transform.backward.is_boundary
    )
    mask = np.zeros((raw_grid.nx, raw_grid.ny, raw_grid.nz), dtype=bool)
    mask[interior_x] = not_boundary[interior_x]

    field_key = {"density": "N", "momentum": "NV", "pressure": "P"}
    for name in ("h+", "e"):
        for field in ("density", "momentum", "pressure"):
            mine = np.asarray(dstate["species"][name][field])
            hermes3 = get_field(DMP_FILE, f"ddt({field_key[field]}{name})", t_index=1)
            diff = np.abs(mine - hermes3)[mask]
            tol = TOL[field]
            assert diff.max() < tol, f"{name}.{field}: max abs diff {diff.max():.3e} (tolerance {tol})"

    ddt_vort_mine = np.asarray(dstate["fields"]["vorticity"])
    ddt_vort_hermes3 = get_field(DMP_FILE, "ddt(Vort)", t_index=1)
    diff = np.abs(ddt_vort_mine - ddt_vort_hermes3)[mask]
    assert diff.max() < 1e-9, f"ddt(Vort): max abs diff {diff.max():.3e} (tolerance 1e-9)"


def test_phi_dissipation_is_a_noop_for_fci():
    """``phi_dissipation`` defaults true ("[Recommended]") in real hermes-3,
    but this port's ``physics/vorticity.py`` doesn't implement it -- source
    reading (``FV::Div_par``'s FCI branch calls the plain two-field
    ``::Div_par(f_in, v_in)``, completely ignoring ``wave_speed_in``, and
    the velocity argument passed is the literal ``0.0``) says this term is
    identically zero for FCI regardless of its value. Confirmed here
    directly (not by diffing two separate hermes-3 runs at t=1, which is
    invalid -- CVODE's internal adaptive substeps make the two runs'
    trajectories diverge for unrelated reasons, contaminating any such
    diff): this run has ``phi_dissipation=true`` for real, and this port's
    ddt(Vort) formula (which never implements phi_dissipation at all) still
    matches its real ddt(Vort) to the same ~1e-12 precision as every other
    vorticity check -- i.e. the missing term contributes exactly nothing to
    this same-input comparison.
    """
    if not PHI_DISS_DMP_FILE.exists():
        import pytest

        pytest.skip(f"validation run not present: {PHI_DISS_DMP_FILE}")

    raw_grid = load_raw_grid(PHI_DISS_GRID_FILE)
    geometry = normalize_geometry(build_geometry(raw_grid, toroidal_y=False), NORMALIZATION)
    transform = build_fci_transform(raw_grid)

    Vort = get_field(PHI_DISS_DMP_FILE, "Vort", t_index=1)
    phi = get_field(PHI_DISS_DMP_FILE, "phi", t_index=1)
    Nh = get_field(PHI_DISS_DMP_FILE, "Nh+", t_index=1)
    Ne = get_field(PHI_DISS_DMP_FILE, "Ne", t_index=1)
    Ph = get_field(PHI_DISS_DMP_FILE, "Ph+", t_index=1)
    Pe = get_field(PHI_DISS_DMP_FILE, "Pe", t_index=1)
    NVh = get_field(PHI_DISS_DMP_FILE, "NVh+", t_index=1)
    NVe = get_field(PHI_DISS_DMP_FILE, "NVe", t_index=1)
    ddt_vort_hermes3 = get_field(PHI_DISS_DMP_FILE, "ddt(Vort)", t_index=1)

    Vh = NVh / (AA_H * np.maximum(Nh, 1e-5))
    Ve = NVe / (AA_E * np.maximum(Ne, 1e-5))
    ddt_vort_mine = (
        diamagnetic_vort_source(Ph, geometry) + diamagnetic_vort_source(Pe, geometry)
        + exb_advection_vort(Vort, phi, geometry)
        + parallel_current_vort_source(
            [(Z_H, Nh, Vh), (Z_E, Ne, Ve)], geometry, transform,
        )
    )
    ddt_vort_mine = np.asarray(ddt_vort_mine)

    mxg = raw_grid.mxg
    nx = raw_grid.nx
    interior_x = slice(mxg + 1, nx - mxg - 1)
    not_boundary = ~np.asarray(transform.forward.is_boundary) & ~np.asarray(
        transform.backward.is_boundary
    )
    mask = np.zeros((raw_grid.nx, raw_grid.ny, raw_grid.nz), dtype=bool)
    mask[interior_x] = not_boundary[interior_x]

    diff = np.abs(ddt_vort_mine - ddt_vort_hermes3)[mask]
    assert diff.max() < 1e-9, f"max abs diff {diff.max():.3e} (tolerance 1e-9)"
