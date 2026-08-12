"""Reference-quantity normalization, ported from hermes-3.cxx::init().

hermes-3 non-dimensionalizes with three reference quantities (Tnorm [eV],
Nnorm [m^-3], Bnorm [T]) and derives a sound speed, ion cyclotron frequency,
and length scale from them:

    Cs0       = sqrt(qe * Tnorm / Mp)   # reference sound speed [m/s]
    Omega_ci  = qe * Bnorm / Mp         # ion cyclotron frequency [1/s]
    rho_s0    = Cs0 / Omega_ci          # length scale [m]

All evolved quantities are stored in these normalized units. See
hermes-3.cxx:183-196.
"""

from __future__ import annotations

from dataclasses import dataclass

# SI constants (hermes-3's SI::qe, SI::Mp -- bout/constants.hxx). Must
# match hermes-3's own SI::Mp value below, not the newer CODATA-2018
# proton mass (1.67262192369e-27) -- Cs0/Omega_ci/rho_s0 all derive from
# MP, so any mismatch here silently carries through every SI<->normalized
# round-trip conversion.
QE = 1.602176634e-19  # elementary charge [C]
MP = 1.672621898e-27  # proton mass [kg]


@dataclass(frozen=True)
class Normalization:
    Tnorm: float  # reference temperature [eV]
    Nnorm: float  # reference density [m^-3]
    Bnorm: float  # reference magnetic field [T]
    Cs0: float  # reference sound speed [m/s]
    Omega_ci: float  # ion cyclotron frequency [1/s]
    rho_s0: float  # length scale [m]

    @staticmethod
    def from_reference_quantities(Tnorm: float, Nnorm: float, Bnorm: float) -> "Normalization":
        Cs0 = (QE * Tnorm / MP) ** 0.5
        Omega_ci = QE * Bnorm / MP
        rho_s0 = Cs0 / Omega_ci
        return Normalization(
            Tnorm=Tnorm, Nnorm=Nnorm, Bnorm=Bnorm, Cs0=Cs0, Omega_ci=Omega_ci, rho_s0=rho_s0
        )
