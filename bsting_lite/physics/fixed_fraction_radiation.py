"""Fixed-fraction impurity radiated power, ported from hermes-3's
``fixed_fraction_radiation.hxx`` (and the sibling ``fixed_fraction_ions.hxx``
for setting the impurity's own density). Per user decision 2026-07-13: this
is the *fixed-fraction* impurity model (impurity density = a constant
fraction of Ne, no separate transport equation for the impurity, no
charge-state resolution) -- not the full multi-charge-state ADAS species
tree (``adas_carbon.hxx``/``adas_lithium.hxx``/``adas_neon.hxx``), which
would need genuinely new species/config machinery this project doesn't have
(each impurity element becomes Z+1 separate evolved species). Real hermes-3
detachment/radiation studies commonly use exactly this simpler model.

Each "cooling curve" below is a closed-form, clamped-range polynomial fit in
log(Te[eV]) space (pre-generated from ADAS/radas by the real hermes-3
project -- these coefficients are copied verbatim from the C++, not
re-derived), giving L(Te) in W*m^3 such that radiated power density =
Ne * Ni * L(Te) (``Ni = fraction * Ne``). No external ADAS data files are
read at runtime -- unlike ``adas_reaction.cxx``'s 2D bilinear JSON lookup,
these are self-contained. ``HutchinsonCarbon`` is the older (1994,
Hutchinson) fit; the rest are 2023 radas-generated fits by Mike Kryjak that
"supersede" it per the C++'s own comment.

The real component (``FixedFractionRadiation<CoolingCurve>::transform``)
evaluates ``Ne*Ni*curve(Te)`` via ``cellAverage`` (Simpson's-rule Y-sub-cell
integration using the MC slope limiter at cell edges -- see
``operators/cell_average.py``, ported separately since it's genuinely new
machinery), not a plain pointwise evaluation -- these cooling curves are
strongly nonlinear in Te, so the sub-cell reconstruction is not a cosmetic
detail.
"""

from __future__ import annotations

import jax.numpy as jnp

from bsting_lite.config.normalization import QE
from bsting_lite.operators.cell_average import cell_average


def _polyval_ascending(coeffs: tuple[float, ...], x: jnp.ndarray) -> jnp.ndarray:
    """sum_i coeffs[i] * x**i -- ascending powers, matching the C++'s own
    ``pow(logT, n)`` loop order (not Horner's descending-power convention)."""
    result = jnp.zeros_like(x)
    xn = jnp.ones_like(x)
    for c in coeffs:
        result = result + c * xn
        xn = xn * x
    return result


def hutchinson_carbon(Te_eV: jnp.ndarray) -> jnp.ndarray:
    """Carbon in coronal equilibrium, I.H.Hutchinson Nucl. Fusion 34 (10)
    1337-1348 (1994). Real C++ default off (superseded by carbon_adas
    below), kept since it's a real, distinct, registered hermes-3
    component (``fixed_fraction_hutchinson_carbon``)."""
    return jnp.where(
        Te_eV < 0.0, 0.0,
        2e-31 * (Te_eV / 10.0) ** 3 / (1.0 + (Te_eV / 10.0) ** 4.5),
    )


_ARGON_ADAS_COEFFS = (
    -8.45410692e+01, 1.57727040e+01, -1.54264860e+01, 1.49409902e+01,
    -1.04815113e+01, 5.00924595e+00, -1.60029106e+00, 3.29455609e-01,
    -4.14036827e-02, 2.87063206e-03, -8.38888002e-05,
)


def argon_adas(Te_eV: jnp.ndarray) -> jnp.ndarray:
    logT = jnp.log(jnp.maximum(Te_eV, 1e-300))
    in_range = jnp.exp(_polyval_ascending(_ARGON_ADAS_COEFFS, logT))
    return jnp.where(Te_eV < 1.5, 1.95353412e-35, jnp.where(Te_eV <= 1500, in_range, 1.22649600e-32))


_NEON_ADAS_COEFFS = (
    -8.21475117e+01, 1.28929854e+01, -4.74266289e+01, 7.45222324e+01,
    -5.75710722e+01, 2.57375965e+01, -7.12758563e+00, 1.24287546e+00,
    -1.32943407e-01, 7.97368445e-03, -2.05487897e-04,
)


def neon_adas(Te_eV: jnp.ndarray) -> jnp.ndarray:
    logT = jnp.log(jnp.maximum(Te_eV, 1e-300))
    in_range = jnp.exp(_polyval_ascending(_NEON_ADAS_COEFFS, logT))
    return jnp.where(Te_eV < 2.0, 6.35304113e-36, jnp.where(Te_eV <= 1000, in_range, 1.17894628e-32))


_NITROGEN_ADAS_COEFFS = (
    -5.01649969e+01, -1.35749724e+02, 2.73509608e+02, -2.92109992e+02,
    1.90120639e+02, -7.95164871e+01, 2.17762218e+01, -3.88334992e+00,
    4.34730098e-01, -2.77683605e-02, 7.72720422e-04,
)


def nitrogen_adas(Te_eV: jnp.ndarray) -> jnp.ndarray:
    logT = jnp.log(jnp.maximum(Te_eV, 1e-300))
    in_range = jnp.exp(_polyval_ascending(_NITROGEN_ADAS_COEFFS, logT))
    return jnp.where(Te_eV < 2.0, 4.34835380e-34, jnp.where(Te_eV <= 500, in_range, 8.11096182e-33))


_CARBON_ADAS_COEFFS = (
    -7.87837896e+01, 1.55326376e+00, 1.65898194e+01, -3.23804546e+01,
    3.12784663e+01, -1.74826039e+01, 5.91393245e+00, -1.22974105e+00,
    1.54004499e-01, -1.06797106e-02, 3.15657594e-04,
)


def carbon_adas(Te_eV: jnp.ndarray) -> jnp.ndarray:
    logT = jnp.log(jnp.maximum(Te_eV, 1e-300))
    in_range = jnp.exp(_polyval_ascending(_CARBON_ADAS_COEFFS, logT))
    return jnp.where(Te_eV < 1.0, 6.00623928e-35, jnp.where(Te_eV <= 500, in_range, 4.53057707e-33))


def argon_simplified1(Te_eV: jnp.ndarray) -> jnp.ndarray:
    """Linear interpolation between the LHS minimum, peak, bottom of the
    RHS slope, and the final value at Te=3000eV (RHS shoulder preserved)
    -- matches the C++'s own explicit chained if/elif blocks."""
    seg01 = (1.953534e-35 * (2.50 - Te_eV) + 6.053680e-34 * (Te_eV - 0.52)) / (2.50 - 0.52)
    seg12 = (6.053680e-34 * (19.72 - Te_eV) + 2.175237e-31 * (Te_eV - 2.50)) / (19.72 - 2.50)
    seg23 = (2.175237e-31 * (59.98 - Te_eV) + 4.190918e-32 * (Te_eV - 19.72)) / (59.98 - 19.72)
    seg34 = (4.190918e-32 * (3000.00 - Te_eV) + 1.226496e-32 * (Te_eV - 59.98)) / (3000.00 - 59.98)
    return jnp.where(
        Te_eV < 0.52, 0.0,
        jnp.where(Te_eV < 2.50, seg01,
                  jnp.where(Te_eV < 19.72, seg12,
                            jnp.where(Te_eV < 59.98, seg23,
                                      jnp.where(Te_eV < 3000.00, seg34, 1.226496e-32)))),
    )


def argon_simplified2(Te_eV: jnp.ndarray) -> jnp.ndarray:
    seg01 = (1.953534e-35 * (2.50 - Te_eV) + 6.053680e-34 * (Te_eV - 0.52)) / (2.50 - 0.52)
    seg12 = (6.053680e-34 * (19.72 - Te_eV) + 2.175237e-31 * (Te_eV - 2.50)) / (19.72 - 2.50)
    seg23 = (2.175237e-31 * (59.98 - Te_eV) + 0.0 * (Te_eV - 19.72)) / (59.98 - 19.72)
    return jnp.where(
        Te_eV < 0.52, 0.0,
        jnp.where(Te_eV < 2.50, seg01,
                  jnp.where(Te_eV < 19.72, seg12,
                            jnp.where(Te_eV < 59.98, seg23, 0.0))),
    )


def argon_simplified3(Te_eV: jnp.ndarray) -> jnp.ndarray:
    seg01 = (1.953534e-35 * (2.50 - Te_eV) + 6.053680e-34 * (Te_eV - 0.52)) / (2.50 - 0.52)
    seg12 = (6.053680e-34 * (19.72 - Te_eV) + 2.175237e-31 * (Te_eV - 2.50)) / (19.72 - 2.50)
    seg23 = (2.175237e-31 * (38.02 - Te_eV) + 0.0 * (Te_eV - 19.72)) / (38.02 - 19.72)
    return jnp.where(
        Te_eV < 0.52, 0.0,
        jnp.where(Te_eV < 2.50, seg01,
                  jnp.where(Te_eV < 19.72, seg12,
                            jnp.where(Te_eV < 38.02, seg23, 0.0))),
    )


_KRYPTON_ADAS_COEFFS = (
    -2.97405917e+01, -2.25443986e+02, 4.08713640e+02, -3.86540549e+02,
    2.19566710e+02, -7.93264990e+01, 1.86185949e+01, -2.82487288e+00,
    2.67070863e-01, -1.43001273e-02, 3.31179737e-04,
)


def krypton_adas(Te_eV: jnp.ndarray) -> jnp.ndarray:
    logT = jnp.log(jnp.maximum(Te_eV, 1e-300))
    in_range = jnp.exp(_polyval_ascending(_KRYPTON_ADAS_COEFFS, logT))
    return jnp.where(Te_eV < 2.0, 8.01651285e-35, jnp.where(Te_eV <= 1500, in_range, 6.17035971e-32))


_XENON_ADAS_COEFFS = (
    3.80572137e+02, -3.05839745e+03, 9.01104594e+03, -1.55327244e+04,
    1.75819719e+04, -1.38754866e+04, 7.90608220e+03, -3.32041900e+03,
    1.03912363e+03, -2.42980719e+02, 4.22211209e+01, -5.36813849e+00,
    4.84652106e-01, -2.94023979e-02, 1.07416308e-03, -1.78510623e-05,
)


def xenon_adas(Te_eV: jnp.ndarray) -> jnp.ndarray:
    logT = jnp.log(jnp.maximum(Te_eV, 1e-300))
    in_range = jnp.exp(_polyval_ascending(_XENON_ADAS_COEFFS, logT))
    return jnp.where(Te_eV < 2.0, 1.87187135e-33, jnp.where(Te_eV <= 1300, in_range, 1.29785519e-31))


_TUNGSTEN_ADAS_COEFFS = (
    -7.24602210e+01, -2.17524363e+01, 1.90745408e+02, -7.57571067e+02,
    1.84119395e+03, -2.99842204e+03, 3.40395125e+03, -2.76328977e+03,
    1.63368844e+03, -7.11076320e+02, 2.28027010e+02, -5.30145974e+01,
    8.46066686e+00, -7.54960450e-01, -1.61054010e-02, 1.65520152e-02,
    -2.70054697e-03, 2.50286873e-04, -1.43319310e-05, 4.75258630e-07,
    -7.03012454e-09,
)


def tungsten_adas(Te_eV: jnp.ndarray) -> jnp.ndarray:
    logT = jnp.log(jnp.maximum(Te_eV, 1e-300))
    in_range = jnp.exp(_polyval_ascending(_TUNGSTEN_ADAS_COEFFS, logT))
    return jnp.where(Te_eV < 1.25, 2.09814651e-32, jnp.where(Te_eV <= 1500, in_range, 1.85078767e-31))


COOLING_CURVES = {
    "hutchinson_carbon": hutchinson_carbon,
    "carbon": carbon_adas,
    "nitrogen": nitrogen_adas,
    "neon": neon_adas,
    "argon": argon_adas,
    "argon_simplified1": argon_simplified1,
    "argon_simplified2": argon_simplified2,
    "argon_simplified3": argon_simplified3,
    "krypton": krypton_adas,
    "xenon": xenon_adas,
    "tungsten": tungsten_adas,
}


def fixed_fraction_radiated_power(
    Ne: jnp.ndarray,
    Te: jnp.ndarray,
    J: jnp.ndarray,
    curve: str,
    fraction: float,
    normalization,
    multiplier: float = 1.0,
) -> jnp.ndarray:
    """``FixedFractionRadiation<CoolingCurve>::transform``'s own radiated-
    power computation (normalized): ``Ni = fraction*Ne``, radiated power =
    ``Ne*Ni*curve(Te_eV)*multiplier``, normalized by
    ``Nnorm/(qe*Tnorm*Omega_ci)`` and evaluated via ``cell_average`` (see
    that module's docstring) rather than pointwise, since these cooling
    curves are strongly nonlinear in Te. Returns the value to SUBTRACT from
    the electron ``energy_source`` (matching the real C++'s own
    ``subtract(electrons["energy_source"], radiation)``).

    ``Ne``/``Te`` are this project's usual normalized (dimensionless)
    fields; ``Te`` is converted to eV internally via ``normalization.Tnorm``
    (matching the real C++'s own ``te * Tnorm`` inside the lambda). Real
    C++ also floors negative ne/te to a zero contribution -- replicated
    here via ``jnp.where``.
    """
    curve_fn = COOLING_CURVES[curve]
    norm_factor = normalization.Nnorm / (QE * normalization.Tnorm * normalization.Omega_ci)

    def integrand(ne: jnp.ndarray, te: jnp.ndarray) -> jnp.ndarray:
        te_eV = te * normalization.Tnorm
        ni = fraction * ne
        raw = ne * ni * curve_fn(te_eV) * multiplier * norm_factor
        return jnp.where((ne < 0.0) | (te < 0.0), 0.0, raw)

    return cell_average(integrand, J, Ne, Te)
