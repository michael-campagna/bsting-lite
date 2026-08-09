"""Tier-2/3 parity check: bsting_lite's quasineutral/zero_current closures
against the real, compiled hermes-3 binary.

Both are purely algebraic (Component::transform, not finally/ddt) -- no MMS,
no time integration needed. This run (electron_closures_ny16/) just gives
h+ a plain smooth initial condition and reads hermes-3's own dumped Ne/Ve
(quasineutral/zero_current's own outputVars, populated unconditionally, not
gated behind ``diagnose``) against a direct hand-evaluation of the same
formula from Nh+/Vh+.
"""

from pathlib import Path

import numpy as np

from bsting_lite.io.hermes3_dump import get_field
from bsting_lite.physics.quasineutral import quasineutral_density
from bsting_lite.physics.zero_current import zero_current_velocity

RUN_DIR = Path(__file__).parent.parent / "validation_runs" / "electron_closures_ny16"
DMP_FILE = RUN_DIR / "data" / "BOUT.dmp.0.nc"

Z_H = 1.0
CHARGE_E = -1.0


def test_quasineutral_and_zero_current_match_hermes3():
    if not DMP_FILE.exists():
        import pytest

        pytest.skip(f"validation run not present: {DMP_FILE}")

    Nh = get_field(DMP_FILE, "Nh+", t_index=0)
    Vh = get_field(DMP_FILE, "Vh+", t_index=0)
    Ne_hermes3 = get_field(DMP_FILE, "Ne", t_index=0)
    Ve_hermes3 = get_field(DMP_FILE, "Ve", t_index=0)

    Ne_mine = np.asarray(quasineutral_density(Z_H * Nh, CHARGE_E))
    diff_Ne = np.abs(Ne_mine - Ne_hermes3)
    # Measured achieved precision is exactly 0.0 (both sides do the same
    # one-line floor(sum/charge) arithmetic) -- tolerance left non-zero only
    # to avoid brittleness against float library/ordering changes.
    assert diff_Ne.max() < 1e-12, f"quasineutral max abs diff {diff_Ne.max():.3e} (tolerance 1e-12)"

    current_other = Z_H * Nh * Vh
    Ve_mine = np.asarray(zero_current_velocity(current_other, Ne_mine, CHARGE_E))
    diff_Ve = np.abs(Ve_mine - Ve_hermes3)
    assert diff_Ve.max() < 1e-12, f"zero_current max abs diff {diff_Ve.max():.3e} (tolerance 1e-12)"
