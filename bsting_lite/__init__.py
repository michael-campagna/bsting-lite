"""bsting_lite: JAX port of hermes-3 FCI/stellarator physics.

Precision: float64 by default. During validation (matching hermes-3's
double-precision reference output) we need to tell precision loss apart from
actual bugs, so double precision is the right default for now. This is a
single global switch -- flip via the BSTING_LITE_X64 env var (e.g.
``BSTING_LITE_X64=0``) once validation has passed, to measure whether float32
is sufficient for production speed. No other code should hardcode a dtype,
so this stays a one-line change.
"""

import os

import jax

jax.config.update("jax_enable_x64", os.environ.get("BSTING_LITE_X64", "1") != "0")
