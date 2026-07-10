# bsting_rf vs hermes-3 (BSTING) physics parity

**Numerical precision**: this file tracks physics *coverage* (what's ported).
For a catalog of every validation run's residual exceeding `1e-13` and its
root-cause justification, see `PRECISION_AUDIT.md`.

Running inventory of every physics component in hermes-3's `src/`, checked
against what bsting_rf actually ports and validates against a real hermes-3
run. Updated as components are added or investigated. This is the
authoritative "what's left" tracker — update it whenever a component's
status changes, don't let it drift out of sync with the code.

Status legend:
- ✅ **Ported** — implemented in bsting_rf and validated against a real
  hermes-3 run (see `tests/validation_runs/<name>/` for the exact
  config/precision achieved).
- 🟡 **Partial** — some of the component's scope is ported/validated;
  specifics noted.
- ❌ **Not ported** — no bsting_rf equivalent exists yet.
- ⏸️ **Deprioritized** — explicitly deferred by user decision (2026-07-05):
  alternative boundary-condition variants and alternative anomalous-
  diffusion variants are not worth porting unless something specific comes
  up that needs them; the FCI-relevant/default choice already has a real
  port.

## Core fluid equations

| hermes-3 component | Status | Notes |
|---|---|---|
| `evolve_density.cxx` | ✅ | `physics/evolve_density.py` |
| `evolve_momentum.cxx` | ✅ | `physics/evolve_momentum.py` |
| `evolve_pressure.cxx` | ✅ | `physics/evolve_pressure.py`; `thermal_conduction` now self-consistently wired to `collision_frequency` (task #37, 2026-07-08) via `physics/rhs.py::_apply_thermal_conduction` — see Collisions & viscosity row |
| `sound_speed.cxx` | ✅ | `physics/sound_speed.py` |
| `quasineutral.cxx` | ✅ | `physics/quasineutral.py` |
| `zero_current.cxx` | ✅ | `physics/zero_current.py` |
| `thermal_force.cxx` | ✅ | `physics/thermal_force.py`, wired into `physics/rhs.py` via `config.include_thermal_force`. Both pieces ported: electron-ion (`0.71 Z^2 n Grad_par(Te)`) and ion-ion (light/heavy trace-impurity pairs, `AA<4`/`AA>10`). Not used by any real FCI/stellarator example (its own header calls it "a quite crude approximation ... intended for initial development and testing", valid only for trace heavy ions) — ported anyway per the project's "include all the same physics" scope. Validated on the real curved `fci-example-1` grid, including a fake AA=12/Z=6 "carbon" species to exercise the ion-ion branch (`tests/validation_runs/thermal_force_curved`), momentum to ~1e-9–1e-12. |
| `evolve_energy.cxx` | ⏸️ | Investigated (2026-07-06): an *alternative conservative variable* to evolve_pressure — evolves total energy `E = P + ½mnv²` instead of `P` directly (same physics, different integrated quantity, plus an `evolve_log` option to evolve `log(E)`). Only used in non-FCI 1D shock-tube validation tests (`tests/integrated/{sod-shock,toro-N}-energy`) — never in any FCI/stellarator example. Redundant with the already-ported `evolve_pressure.cxx` for this project's scope; deprioritize pending a specific need (e.g. if a future scenario is numerically stiffer in P than in E). |
| `evolve_tracedensity.cxx` | ⏸️ | Investigated (2026-07-06): density-only evolution for a trace/tracer species (own `Div_par_mod`-based transport + low-density diffusion options, structurally close to `evolve_density.cxx`, no momentum/pressure of its own — presumably paired with another species' velocity). Not used by any real FCI/stellarator example; deprioritize pending a specific need (e.g. adding a real trace impurity species). |
| `full_velocity.cxx` | ⏸️ | Investigated (2026-07-06): a 2D neutral-gas velocity model (`NeutralFullVelocity`, viscosity/bulk-viscosity/conduction on 2D `Nn2D`/`Pn2D`/`Vn2D` fields) — explicitly guarded by `#if not BOUT_USE_METRIC_3D` in its own source, i.e. **compiled out entirely** for any build with a 3D metric, which every real FCI mesh requires (nonzero `g13` etc.). Structurally incompatible with FCI, not just unused by examples — permanently out of scope for this project, not merely deprioritized. |
| `isothermal.cxx` | ⏸️ | Investigated (2026-07-06): trivial algebraic closure — sets a species' temperature to a fixed constant (`T = const`, `P = N*T`), structurally like `quasineutral.cxx`/`zero_current.cxx`. Only used in non-FCI tokamak/linear examples (`tokamak/isothermal`, `linear/annulus-isothermal-*`). Not used by any FCI/stellarator example, but cheap to port if ever needed (a handful of lines); deprioritize pending a specific need. |

## Transport (perpendicular/cross-field)

| hermes-3 component | Status | Notes |
|---|---|---|
| `anomalous_diffusion_3d.cxx` | ✅ | `physics/anomalous_diffusion_3d.py`, the real non-orthogonal (dagp_fv) FCI operator |
| `anomalous_diffusion.cxx` | ⏸️ | Older z-averaged variant; anomalous_diffusion_3d is the one every real FCI example uses |
| `anomalous_diffusion_nonorthog.cxx` | ⏸️ | Alternate variant |
| `classical_diffusion.cxx` | ⏸️ | Investigated (2026-07-08): calls BOUT-dev's plain `FV::Div_a_Grad_perp` (`external/BOUT-dev/src/mesh/fv_ops.cxx:26-68`), which throws `"FCI does not work with FV methods in y direction"` (line 66-68) whenever called on an FCI mesh — confirmed directly from source, not assumed. hermes-3 itself cannot run this component on any of this project's real stellarator/FCI grids, so there is no way to generate a real hermes-3 reference to validate a port against. Structurally incompatible with FCI, not just unused by examples — same permanently-out-of-scope treatment as `full_velocity.cxx` above, for the same class of reason (compiled/runtime-incompatible with a 3D FCI metric). |
| `neutral_parallel_diffusion.cxx` | ❌ | Alternate/simpler neutral transport, not investigated |
| `solkit_neutral_parallel_diffusion.cxx` | ❌ | SOLKiT-style variant, not investigated |

## Neutrals

| hermes-3 component | Status | Notes |
|---|---|---|
| `neutral_mixed.cxx` | 🟡 | `physics/neutral_mixed.py` — "group-2 minimal": `neutral_conduction`, `neutral_viscosity`, `isMMS`-specific paths, `flux_limit`/`diffusion_limit`, `freeze_low_density`, low-density/low-T source terms, preconditioning all **not** ported. Core density+momentum+pressure+perp-diffusion+wall-BC physics validated to genuine machine precision (~1e-14) **on a flat straight-slab grid** (`tests/validation_runs/neutral_mixed_ny32`). **On a curved grid** (`neutral_mixed_curved`), root-caused 2026-07-09 (task #52): actual precision is ~1e-12 absolute (1.85e-12 worst case) — three orders of magnitude better than the previously-accepted, never-actually-measured `< 1e-8` bound, but not the same genuine machine precision the flat grid reaches. **Closed out 2026-07-09 (task #53)**: a direct source comparison against hermes-3's own `FCI::dagp_fv` found an exact formula match (ruling out a porting bug), so the residual is ordinary float64 non-associativity between two independent implementations, amplified by a locally large diffusion coefficient (`Dnn~558`, uniform across the domain) and, likely, this grid's own metric factors varying near the edge — not a formula/ordering mismatch like every other curved-grid bug this project has found and fixed (see `neutral_mixed_curved/metadata.json`'s `task_53_follow_up_2026_07_09`). Test tolerance tightened from `1e-8` to `5e-12` accordingly. **Wired into `physics/rhs.py::build_rhs` 2026-07-09** via `SpeciesConfig.neutral_mixed` (dispatched in `_finally_pass`, replacing evolve_density/momentum/pressure for that species) — previously only ever called standalone in its own parity tests. Validated end-to-end composed with collisions/vorticity/sheath/diamagnetic-drift/reactions/recycling (`tests/validation_runs/combined_edge_physics_curved`); that combined run's own larger ~1e-10/0.25%-relative floor is a *different*, inherited effect (compounding with collisions/reactions' own less-precise inputs), not this same intrinsic stencil floor. |
| `neutral_boundary.cxx` | ⏸️ | Alternate neutral boundary condition |
| `recycling.cxx`, `recycling_fci.cxx` | 🟡 | `physics/recycling.py`, wired via `SpeciesConfig.recycle_multiplier`/`recycle_energy_eV` + `config.include_target_recycling` (needs `include_sheath_boundary_parallel=True`). **Target-recycling branch only**: `RecyclingFCI::transform()` in the real C++ never actually computes `sol_recycle`/`pfr_recycle`/`neutral_pump` (declared, diagnosed, but dead code) — and no real FCI/stellarator example uses this component at all (confirmed by grepping every `examples/{fci,stellarator}/*/BOUT.inp`); the only real FCI-mode reference, `tests/integrated/1D-sheathtest-recycling-fci`, itself only sets `target_recycle`. Validated exactly (`~0.0`) against hermes-3's own `S{to}_target_recycle`/`E{to}_target_recycle` diagnostic channels (`tests/validation_runs/recycling_target_ny32`), plus a combined check that it composes correctly with `sheath_boundary_parallel` in the same `rhs()` call. |

## Collisions & viscosity

| hermes-3 component | Status | Notes |
|---|---|---|
| `collisions.cxx` | ✅ | `physics/collisions.py` — all 6 pairs (e-e, e-i, i-i, e-n, i-n, n-n) ported and validated (`tests/validation_runs/collisions_ny16`, `collisions_neutral_ny32`). **Updated 2026-07-06**: `physics/rhs.py::_apply_collisions` now accumulates each species' `collision_frequency` (self-collisions for e-e/ion-ion/neutral-neutral, plus every cross pair's asymmetric `nu2_contribution` — `collide()` already computed this but it was previously discarded) — needed by `ion_viscosity`/`electron_viscosity` below. **Updated 2026-07-08 (task #37)**: now also feeds `evolve_pressure`'s `thermal_conduction` self-consistently, via `physics/rhs.py::_apply_thermal_conduction` — validated to machine precision on a real curved grid (`tests/validation_runs/thermal_conduction_curved`). |
| `ion_viscosity.cxx` | 🟡 | `physics/ion_viscosity.py`, wired via `config.include_ion_viscosity`. Parallel-only scope (`perpendicular=false`, the real default) — the perpendicular stress-tensor piece needs a curvature vector (`bxcv`, a tokamak-equilibrium-grid field no real FCI/stellarator grid provides) plus a `DivJextra`/vorticity coupling and z-averaged (`DC()`) quantities that don't make sense for a genuinely 3D stellarator field; not ported. `eta_limit_alpha` flux limiter (default off) also not ported. Not used by any real FCI/stellarator example — ported anyway per "include all the same physics". Validated on the real curved `fci-example-1` grid (`tests/validation_runs/viscosity_curved`) to ~8e-9. |
| `electron_viscosity.cxx` | ✅ | `physics/electron_viscosity.py`, wired via `config.include_electron_viscosity`. Parallel-only (the whole component only has a parallel piece); `eta_limit_alpha` flux limiter (default off) not ported. Not used by any real FCI/stellarator example — ported anyway. Validated alongside `ion_viscosity.cxx` above, momentum to ~1.6e-11. |

## Drifts & potential — **current focus**

| hermes-3 component | Status | Notes |
|---|---|---|
| `diamagnetic_drift_fci.cxx` | ✅ | `physics/drifts.py::diamagnetic_drift_sources`, validated to machine precision (`tests/validation_runs/diamagnetic_drift_ny16`) |
| `diamagnetic_drift.cxx` (non-FCI) | ⏸️ | Tokamak-only variant, not relevant |
| ExB drift (built into evolve_density/momentum/pressure) | ✅ | `physics/drifts.py::exb_advection_term`/`exb_parallel_force`, validated both with a prescribed Phi (`tests/validation_runs/exb_drift_ny32`, via hermes-3's `adhoc_potential`) and self-consistently via vorticity (`tests/validation_runs/vorticity_ny16`) |
| `vorticity.cxx` — Laplacian invert (Vort → phi) | ✅ | `operators/laplacian.py`, validated to ~1.5e-8 relative (`tests/validation_runs/laplacian_ny16`) — the numerical engine. **Two swappable methods** (2026-07-09, task #55/#56): `method="dense"` (default) is this BOUT-dev-ported, non-symmetric discretization above, kept exactly as-is for hermes-3 validation; `method="variational"` is a new energy-functional/matrix-free-CG alternative (`energy_functional`/`solve_laplacian_variational`), symmetric by construction, with no large closed-over dense factorization — selected via `RunConfig.vorticity_laplacian_method`/`physics/vorticity.py::solve_phi(method=...)`. See changelog entry below for validation/benchmark results. |
| `vorticity.cxx` — own `ddt(Vort)` equation | ✅ | `physics/vorticity.py`, wired into `physics/rhs.py` via `config.include_vorticity`. Real defaults ported: diamagnetic (Arakawa-bracket form) + its species energy_source correction, ExB advection of Vort itself, parallel current from species momentum. Validated end-to-end through `build_rhs` to ~1e-9–1e-12 (`tests/validation_runs/vorticity_ny16`). `phi_dissipation` (default true) confirmed a genuine no-op for FCI meshes (`tests/validation_runs/vorticity_phi_dissipation_ny16`) — not implemented since it can't contribute. **Not ported** (real default-*off* numerical terms): viscosity, viscosity_par, hyper-viscosity, collisional_friction, vort_dissipation, phi_sheath_dissipation, damp_core_vorticity, split_n0, phi_boundary_relax, sheath_boundary (radial). Apar/Apar_flutter electromagnetic corrections also not ported — see `electromagnetic.cxx` row. |
| `polarisation_drift.cxx` | ⏸️ | Investigated (2026-07-06): an *alternative*, non-Boussinesq polarisation-current treatment (its own `phi_pol` Laplacian solve, using real per-point mass density instead of vorticity's constant `average_atomic_mass` approximation). Only used in hermes-3's own tokamak examples (`blob2d-vpol`, `tcv-x21`, `tokamak/turbulence`) — all non-FCI (`type = identity`/`shifted`). Never used in any FCI/stellarator example. Recommend deprioritizing pending a specific need. |
| `relax_potential.cxx` | ⏸️ | Investigated (2026-07-06): an *alternative numerical method* for the same Phi physics vorticity.cxx already solves directly — relaxes Phi via pseudo-time-stepping instead of a direct Laplacian invert each step (same `exb_advection`/`diamagnetic`/`diamagnetic_polarisation` options as vorticity.cxx, not new physics). Only used in one tokamak example (`tokamak/recycling-dthe-drifts`, non-FCI, `type = shifted`). Recommend deprioritizing — redundant with the already-validated direct invert unless that proves too stiff/expensive in practice (a performance concern, not a missing-physics one). |
| `electromagnetic.cxx` | ⏸️ | Investigated (2026-07-06): the Apar solve (magnetic flutter/induction) — genuinely new physics (a Helmholtz-type elliptic equation via BOUT-dev's "naulin" iterative solver, plus new Apar/Apar_flutter terms in evolve_density/momentum/vorticity, all already structurally gated behind `state["fields"].isSet("Apar")` in this port so they're inert until this lands). Only used in one tokamak example (`linear/annulus-isothermal-he-emag`, non-FCI, `type = identity`) — never in any FCI/stellarator example. Correcting an earlier mischaracterization ("permanently out of scope") to: real remaining work, but not evidenced as needed for the stellarator scope specifically, so recommend deprioritizing alongside the other two above pending a concrete need. |

**Real hermes-3 bug found**: `[vorticity] diagnose = true` crashes when `diamagnetic_bracketform = true` (the FCI default) — `outputVars()` unconditionally writes the `DivJdia` diagnostic whenever `diamagnetic = true`, but `DivJdia` is only ever allocated in the non-bracket-form (curvature-vector) branch. Worked around with `output_ddt = true` alone.
| `adhoc_potential.cxx` | N/A | Used only as a validation aid to get a real, non-solved Phi for testing ExB drift — not a real physics option users would choose |

## Boundary conditions

| hermes-3 component | Status | Notes |
|---|---|---|
| `sheath_boundary_parallel.cxx` | ✅ | `physics/sheath_boundary_parallel.py` — the FCI-native sheath BC (the **parallel**/y boundary) |
| `electron_force_balance.cxx` | ✅ | `physics/electron_force_balance.py` |
| `sheath_boundary.cxx`, `sheath_boundary_insulating.cxx`, `sheath_boundary_simple.cxx`, `sheath_closure.cxx` | ⏸️ | Non-FCI / alternate sheath models |
| `noflow_boundary.cxx` | ⏸️ | Alternate boundary condition |
| X-direction (radial/plasma-edge) boundary conditions — `dirichlet`/`dirichlet_o2`, `neumann`/`neumann_o2`, `bndry_core`/`bndry_all` on `Nh+`/`Ph+`/`NVh+` etc. | ✅ | **Found missing 2026-07-06** testing on a real curved grid, **ported same day**: `physics/boundary_x.py`, wired into `physics/rhs.py` via `SpeciesConfig.{density,momentum,pressure}_bc` (applied once per `rhs()` call, before any component reads N/NV/P — matching where BOUT++'s own Solver applies these, before the physics model runs). Scope: only `dirichlet`/`dirichlet_o2` (literal synonyms for `BoundaryDirichlet` in hermes-3's own `boundary_factory.cxx`) and `neumann`/`neumann_o2`/`neumann_O2` (synonyms for `BoundaryNeumann`) — confirmed by grepping every real `examples/{fci,stellarator}/*/BOUT.inp` that no real FCI/stellarator config ever uses anything else. Only `mxg=2` implemented. Validated directly against hermes-3's own guard-cell values (`tests/validation_runs/x_boundary_conditions_curved`, ~2e-16) and end-to-end through `build_rhs` (~1e-6–1e-9) on the real curved `fci-example-1` grid, using dirichlet_o2(1.0)-core / neumann-all — the actual `transport-emc3` boundary condition choice, not a workaround. |

## Atomic/molecular physics

| hermes-3 component | Status | Notes |
|---|---|---|
| `amjuel_hyd_ionisation.cxx` | ✅ | `physics/amjuel_hyd_ionisation.py` (+ shared machinery in `physics/amjuel_reaction.py`), wired via `config.include_ionisation`. Applies to every (neutral, ion) `SpeciesConfig` pair with matching `AA` (this project's "same isotope" proxy). Validated two ways on the real curved `fci-example-1` grid (`tests/validation_runs/atomic_reactions_curved`): each of the 4 output channels (particle/momentum/energy exchange, radiation loss) checked separately against hermes-3's own per-channel diagnostics (~1.5e-8 relative each), then the full assembled `ddt(N)/ddt(NV)/ddt(P)` checked end-to-end. |
| `amjuel_hyd_recombination.cxx` | ✅ | `physics/amjuel_hyd_recombination.py`, wired via `config.include_recombination`. Shares `electron_reaction` with ionisation (ion/atom roles swapped, `electron_heating=13.6` eV). Same validation approach and precision as ionisation above. |
| `hydrogen_charge_exchange.cxx` | 🟡 | `physics/hydrogen_charge_exchange.py`, wired via `config.include_charge_exchange`. **Same-isotope case only** (`h + h+ -> h+ + h`) — the cross-isotope case (`h + d+ -> h+ + d`) needs a second real ion/neutral species pair of a different isotope, which this project doesn't have. Validated against hermes-3's own `F`/`E`/`K` diagnostics (the same-isotope diagnostics don't separately expose the frictional-heating term, isolated by hand for the comparison) plus the full assembled ddt(). |
| `ionisation.cxx` | ⏸️ | Investigated (2026-07-06): an *alternative*, older ionisation rate model (`UpdatedRadiatedPower`/H.Willett atomic rates) — redundant with the now-ported AMJUEL-based `amjuel_hyd_ionisation.cxx`. Deprioritize. |
| `solkit_hydrogen_charge_exchange.cxx` | ⏸️ | Investigated (2026-07-06): an alternative (SOL-KiT-style) charge-exchange rate coefficient — redundant with the now-ported AMJUEL-based `hydrogen_charge_exchange.cxx`. Deprioritize. |
| `adas_reaction.cxx`, `amjuel_helium.cxx` (+ `adas_carbon`/`adas_lithium`/`adas_neon`, not separately listed) | ❌ | ADAS/AMJUEL reaction-rate databases for **impurity** species (carbon, lithium, neon, helium) — not relevant to this project's pure-hydrogen (h/h+/e) scope; would only matter if impurity seeding/radiation is ever added. |
| `radiation.cxx` | ❌ | Base class for impurity radiated-power models (consumed by the ADAS components above) — hydrogen's own radiative losses are already included via `amjuel_hyd_ionisation`/`recombination`'s radiation coefficient tables. Not relevant without impurities. |
| `snb_conduction.cxx` | ❌ | Schurtz-Nicolai-Busquet nonlocal electron heat conduction — an alternative to `evolve_pressure`'s standard (Spitzer) `thermal_conduction`, now self-consistently wired (task #37, 2026-07-08 — see Collisions & viscosity row). Not investigated further; a more advanced feature than the standard conduction path. |

Core hydrogen ionisation/recombination/charge-exchange physics (the part
relevant to a pure hydrogen plasma) is now ported. What remains
(alternative rate models, impurity-species reaction/radiation physics,
nonlocal heat conduction) depends on whether impurity seeding or
edge/divertor-detachment-style physics is ever brought into scope.

## Controllers / misc — not core physics

| hermes-3 component | Status | Notes |
|---|---|---|
| `detachment_controller.cxx`, `temperature_feedback.cxx`, `upstream_density_feedback.cxx` | ❌ | Feedback controllers for specific experiment scenarios, not fundamental physics |
| `fixed_fraction_ions.cxx` | ❌ | Simplified multi-ion-species model |
| `kmodel.cxx`, `binormal_stpm.cxx` | ❌ | Not yet investigated, purpose unclear |

## Infrastructure (not physics, no port needed as separate items)

`component.cxx`, `component_scheduler.cxx` — logic replicated directly in
`physics/rhs.py`'s fixed two-pass composition (see its module docstring).
`recalculate_metric.cxx`, `transform.cxx`, `yboundary_regions.cxx`,
`fci_gridcheck.cxx` — superseded by bsting_rf's own from-scratch
`grid/geometry.py` and `fci/transform.py`. `io/output.py` writes
hermes-3-style `BOUT.dmp.0.nc` + `BOUT.inp`/`BOUT.settings` output so a
bsting_rf run directory is directly readable by `xhermes`/`xbout` (see
2026-07-08 change log entry), including `phi` (re-solved from the saved
Vort/pressure trajectory, since it isn't part of the integrated State --
see the 2026-07-09 task #50 change log entry). `cli/run.py` (task #51)
is the end-to-end driver tying `config/loader.py` + `physics/rhs.py` +
`integrate/diffrax_backend.py` + `io/output.py` together into a single
command, `python -m bsting_rf.cli.run -d <dir>` (or `bsting-rf -d <dir>`
once installed), matching hermes-3's own `-d`/command-line-override
invocation as closely as this project's scope allows.

## Current priority order (per user direction, 2026-07-05; updated 2026-07-06)

**"Drifts and potential" is now closed out**: vorticity's `ddt(Vort)`
equation is done; `polarisation_drift.cxx`/`relax_potential.cxx`/
`electromagnetic.cxx` investigated and explicitly deprioritized (⏸️) per
user decision (2026-07-06) — none are exercised by any real FCI/stellarator
example in hermes-3, only tokamak ones.

**X-direction boundary conditions are now closed out** (found missing and
ported same day, 2026-07-06): `physics/boundary_x.py`
(`dirichlet`/`dirichlet_o2`, `neumann`/`neumann_o2`), wired into
`physics/rhs.py` via `SpeciesConfig.{density,momentum,pressure}_bc`,
validated against hermes-3's own guard-cell values and end-to-end through
`build_rhs` on the real curved `fci-example-1` grid
(`tests/validation_runs/x_boundary_conditions_curved`). Only the two
operators any real FCI/stellarator example actually uses are ported (see
the Boundary conditions table) — other BOUT-dev boundary operators
(`robin`, `constgradient`, `zerolaplace`, `free_o3`, ...) remain ⏸️
deprioritized alongside the other alternative-boundary-condition variants.

**Core fluid equations category is now fully investigated/closed out**
(2026-07-06): `thermal_force.cxx` ported and validated (see table above and
Change log); `evolve_energy.cxx`/`evolve_tracedensity.cxx`/
`full_velocity.cxx`/`isothermal.cxx` investigated and deprioritized (⏸️) —
none used by any real FCI/stellarator example, and `full_velocity.cxx` is
structurally incompatible with FCI (compiled out under `BOUT_USE_METRIC_3D`).

**Braginskii viscosity is now closed out** (2026-07-06): `ion_viscosity.cxx`
(🟡, parallel-only — `perpendicular=true` needs a curvature vector no real
FCI/stellarator grid provides plus a vorticity/`DivJextra` coupling, not
ported) and `electron_viscosity.cxx` (✅, whole component is parallel-only)
both ported and validated on the real curved grid
(`tests/validation_runs/viscosity_curved`). This also completed
`collisions.cxx`'s `collision_frequency` accumulation (self-collisions +
asymmetric cross-pair contributions), previously computed but discarded.

**Core hydrogen atomic physics is now ported** (2026-07-06):
`amjuel_hyd_ionisation.cxx` (✅), `amjuel_hyd_recombination.cxx` (✅), and
`hydrogen_charge_exchange.cxx` (🟡, same-isotope only) — see the Atomic/
molecular physics table above.

**Target recycling is now ported** (2026-07-06): `recycling_fci.cxx`'s
target-recycling branch (🟡 — see the Neutrals table above for what's out
of scope and why: `sol_recycle`/`pfr_recycle`/`neutral_pump` are dead code
in the real C++, and no real FCI/stellarator example uses this component
at all).

**Next up (not yet started, pick up here)**: choose the next tier from the
remaining ❌ rows above. Candidates:
1. Impurity-species reaction/radiation physics (`adas_reaction`,
   `amjuel_helium`, `radiation`, the `adas_{carbon,lithium,neon}`
   components) — only relevant if impurity seeding is ever brought into
   scope.
2. `neutral_parallel_diffusion.cxx`, `solkit_neutral_parallel_diffusion.cxx`
   — alternate/simpler neutral transport variants, not yet investigated.
   (`classical_diffusion.cxx` investigated 2026-07-08 and found permanently
   out of scope — see the Transport table above.)

**Testing methodology, going forward (per user direction, 2026-07-05 and
2026-07-06)**: (1) prefer a real non-orthogonal grid (e.g. `fci-example-1`'s
W7-X grid) over a flat straight-slab MMS grid for new validation runs where
practical — straight slabs still have a role for isolating one term in
isolation, but should not be the sole evidence for a component's
correctness (see Change log entries above for what this already caught);
(2) for components with multiple internal channels/terms (e.g. the atomic
reactions' particle/momentum/energy/radiation channels), validate each
channel SEPARATELY against hermes-3's own per-channel diagnostics before
checking the full assembled `ddt()` — this isolates a bug in one channel or
in the shared evolve_* baseline from masquerading as a bug somewhere else
(see the atomic-reactions Change log entry for a concrete case where a
degenerate test profile made two channels spuriously validate as "correct"
by both being near-zero).

Alternative boundary conditions and alternative anomalous-diffusion
variants remain explicitly deprioritized (⏸️) until a specific need arises.

## Change log

- **2026-07-09 (latest, task #55/#56/#57/#58): swappable energy-functional/
  matrix-free-CG Laplacian solve**. User's own proposal: minimize the
  discrete energy `H(phi) = sum sqrt(g) dx dz [ (C/2) g^ij d_i(phi)
  d_j(phi) + Omega*phi ]` via `jax.grad`, solve the zero-gradient point
  with matrix-free CG. Built as a genuinely swappable *alternative* to the
  existing dense-factorization solve (kept exactly as-is, unchanged, as
  the hermes-3 validation baseline) rather than a replacement --
  `operators/laplacian.py::energy_functional`/`solve_laplacian_
  variational`, selected via `RunConfig.vorticity_laplacian_method`
  (`"dense"` default / `"variational"`) and `physics/vorticity.py::
  solve_phi(method=...)`, threaded through `physics/rhs.py::build_rhs`/
  `compute_phi_trajectory`.

  Two real implementation issues found and fixed along the way, both
  confirmed empirically, not assumed: (1) a naive centered-difference
  (stride-2) discretization of the gradient-squared energy has an *exact*
  checkerboard null mode on z (periodic, even nz on every grid used so
  far) -- fixed by building the energy density from adjacent-cell
  (stride-1, face-centered) differences instead, the standard fix for this
  class of problem. (2) guard-cell geometry can be numerically extreme
  (confirmed: `J` ~1e10 in a guard cell vs O(1) at every interior point on
  a real test grid) -- naively averaging it onto a boundary-adjacent
  face's weight made the energy sum catastrophically ill-conditioned in a
  compilation-dependent way (same inputs, sometimes converged, sometimes
  didn't, depending on unrelated code nearby in the same script -- a real
  scare during debugging before the root cause was found). Fixed by never
  reading raw geometry at a guard-cell x-index: clamp to the nearest
  interior index first.

  **Validated against this project's own existing dense solve** (not raw
  hermes-3 -- these are two different discretizations of the same PDE, not
  expected to agree to machine precision), on two real grids
  (`tests/parity/test_laplacian_variational_vs_dense.py`): ~48% max
  relative disagreement on `vorticity_ny16`'s flat MMS grid (only 4 free
  x-points after `mxg=2` guard cells -- a very coarse grid in x), ~7.9% on
  `vorticity_curved`'s real curved W7-X grid (32 free x-points). Agreement
  improving ~6x as the grid refines (measured, not assumed) is itself
  evidence this is a genuine, shrinking discretization-difference floor,
  not a bug -- corroborated by checking the disagreement is smoothly
  spread across the whole interior-x range on the curved grid (not
  concentrated at the boundary, which would suggest the two methods'
  differing sub-grid-cell Dirichlet-boundary placement dominates the
  result -- it doesn't).

  **Benchmarked on a real A100 GPU** (`bsting_rf/cluster/
  bench_laplacian_variational.py`, via `srun -p gpu`) at the same two
  resolutions, warm/jitted per-call timing after any one-time setup:

  | grid | dense: one-time factorize | dense: per-call solve | variational: per-call solve (CG) |
  |---|---|---|---|
  | flat 8x32x4 | 1.71s | 0.088ms | 0.543ms (~6x slower) |
  | curved 36x8x128 | 1.91s | 1.04ms | 19.5ms (~19x slower) |

  **Honest finding, not the hoped-for result**: the variational method is
  *not* faster in raw per-call solve throughput -- it's slower, and the
  slowdown factor *grows* with grid size (~6x at the small grid, ~19x at
  the real curved grid), since CG needs multiple iterations per solve
  while the dense method's precomputed inverse reduces every later solve
  to a single batched matmul. Its actual value is structural, not raw
  speed: it has no large closed-over dense factorization at all (the
  dense method's one-time factorize step *is* exactly the ~2.45GB closure
  task #54 found breaks `diffrax.diffeqsolve`'s tracing at scale) --
  expected to let `diffrax` actually complete tracing/compilation on a
  production-scale grid where the dense method currently hangs/crashes,
  at the cost of a slower per-step vorticity solve during integration.
  This direct fix has not yet been confirmed by actually re-running task
  #54/#55's own failing large-grid diffrax case with `method="variational"`
  -- recommended next step before closing task #55.

- **2026-07-09 (task #51): end-to-end CLI run driver**.
  `bsting_rf/cli/run.py` -- the first genuine cold-start path in this
  project: `BOUT.inp` in, `xhermes`-readable output out, via bsting_rf's
  own `config/loader.py` + `physics/rhs.py::build_rhs` +
  `integrate/diffrax_backend.py` + `io/output.py::write_bout_dump`, no
  synthetic shortcuts. Invocation matches hermes-3's own as closely as
  this project's scope allows: `python -m bsting_rf.cli.run -d <dir>`
  (`<dir>/BOUT.inp` is the same file you'd hand to hermes-3;
  `nout=N`/`timestep=T` trailing arguments override the file the same
  way hermes-3's own command line does). A `bsting-rf` console-script
  entry point was also registered in `pyproject.toml` for after an
  editable install. Output goes to `<dir>/data/BOUT.dmp.0.nc` (a
  deliberate, minor deviation from hermes-3's fully flat `-d` layout, to
  reuse `io/output.py`'s already-validated `out_dir/data/...` convention
  unchanged rather than risk it for directory-layout purity).

  Closed a real, previously-unnoticed gap found while building this:
  `config/loader.py::load_run_config` always used `SolverConfig()`
  defaults and silently ignored `[solver]`'s `rtol`/`atol`/`mxstep`
  entirely, for every caller, not just the CLI. Fixed: these three keys
  now populate a real `SolverConfig`, with `UnusedOptionWarning` on the
  rest (`type`, `debug_on_failure`, `use_precon`, ...) matching the
  established pattern for real hermes-3 options this port doesn't
  individually respect.

  Validated as a true end-to-end run (`tests/validation_runs/
  cli_end_to_end_curved`, `tests/parity/test_cli_run.py`): fed the
  CLI `trajectory_all_physics_curved_with_sheath`'s own archived
  BOUT.inp unmodified (`nout` overridden to 2 for speed), and compared
  the written output against that run's real hermes-3 reference dump.
  First comparison attempt showed alarming ~1e-3 to 1e-1 differences --
  turned out to be a bug in the *verification script*, not the CLI: it
  compared the full array including x guard cells, when this project's
  own established convention (every other parity test) is that only
  `interior_x = slice(mxg, nx-mxg)` is meaningful there. With that mask
  applied: machine precision at t=0 (separately confirmed both the
  loaded initial condition and the loaded `anomalous_D`/`chi`/`nu`
  fields match hermes-3's own dump exactly for this file, ruling out a
  loader bug), and ~1e-6 to 1e-3 at t=0.001/0.002 -- looser than the
  original hand-tuned test's ~1e-8 to 1e-11 at the same times, because
  the CLI now genuinely uses this file's own `[solver]` tolerances
  (tighter, but different) rather than the original test's hand-picked
  settings -- the same "two valid numerical trajectories of the same
  correct RHS, different adaptive-stepping settings, expected to diverge
  somewhat" category this project's own multi-step trajectory checks
  already documented, not a new bug.

- **2026-07-09 (latest, task #54): source of the integrator scaling
  problem found**. Per user direction to find the source of task #48's
  hang/crash, bisected systematically on the same 34x60x64 grid (ny=60):
  (1) `Tsit5` (fully explicit, no Newton, no GMRES) hangs identically to
  `Kvaerno5` -- rules out Newton/GMRES specifically; (2) the same
  vorticity-enabled config on a tiny grid (8x32x4, ny=32) integrates in
  36s -- rules out vorticity alone; (3) the same large 34x60x64 grid
  **without** vorticity integrates in 28s -- rules out large-grid-size
  alone. The combination is the source: vorticity's dense per-y-plane
  Laplacian factorization (`operators/laplacian.py::
  factorize_laplacian_per_plane`'s output, the ~2.45GB of "captured
  constants" JAX warns about on every vorticity-enabled compile), closed
  over by `rhs`, causes `diffrax.diffeqsolve`'s internal loop/stepping
  machinery to blow up at this grid size -- even though a bare `rhs()`
  call with the identical closure runs in under a second. Leading
  hypothesis, not yet confirmed: `integrate/diffrax_backend.py` never
  passes an explicit `adjoint=`, so it uses diffrax's default
  `RecursiveCheckpointAdjoint` (binomial gradient-checkpointing support
  this project never actually uses, since nothing here needs gradients
  through a trajectory) -- checkpointing machinery deciding what to
  save/recompute at each step may be mishandling the large closed-over
  constant. Full bisection table and next-step candidates (thread
  geometry via diffrax's `args` instead of a closure; try
  `adjoint=diffrax.ForwardMode()`) in
  `tests/validation_runs/production_scale_profiling/
  task54_integrator_scaling_source.md`. Not fixed in this pass -- this is
  a real, currently-unresolved blocker for running vorticity at any grid
  larger than what's already validated (ny<=10), independent of physics
  correctness (unaffected).

- **2026-07-09 (latest, task #48, reduced scope): production-scale grid
  attempt found a real integrator scaling problem, not the RHS**. Per user
  direction (a minimal, few-timestep pass rather than the plan's full M4
  scope), ran bsting_rf's combined physics (h+, e, collisions, vorticity,
  sheath_boundary_parallel, diamagnetic_drift_fci) on a real 34x60x64 FCI
  grid (`eos_g2000/eos_fci_close_34_60_64.nc`, Eos equilibrium, found
  already-generated under zoidberg's own equilibria directory) -- ny=60
  is 6x the largest ny (10) this project has validated against anywhere
  before. A genuine ~260x64x256 grid appeared to already be generating in
  a separate, long-running SLURM job at the time (consistent with the
  user having `generate_grid.py` open) -- not duplicated here.

  **Finding**: the RHS pipeline itself scales cleanly -- `build_rhs`
  (including the dense per-y-plane Laplacian factorization) took 2.8s,
  and a single `rhs()` evaluation 0.3s steady-state, both unremarkable.
  The real problem is specifically in `integrate/diffrax_backend.py`'s
  Kvaerno5+GMRES implicit path: `diffrax.diffeqsolve` for even a single
  step either took 30+ minutes to compile without finishing (a second
  attempt, unbuffered and without `jax.profiler.trace`, was manually
  cancelled at that point) or crashed with `CUDA_ERROR_ILLEGAL_ADDRESS`
  during `jit_diffeqsolve` (a first attempt, wrapped in
  `jax.profiler.trace`, crashed after ~14 minutes with no timing data
  surviving since Python's default stdout buffering lost everything not
  yet flushed). Not confirmed whether these are the same underlying issue
  or two different ones (profiler-induced instability vs. a genuine
  compile/runtime blowup) -- filed as task #54 rather than chased further
  in this pass, per the user's own "minimal" scope request having already
  been substantially exceeded by the investigation itself.

  Consequences for other tasks: the M4 milestone's full scope (a real
  `jax.profiler` trace, a documented steps/second figure, a measured
  optimization) was not reached. `io/output.py`'s `phi`-writing code
  (task #50) could not be exercised at this larger scale either, since no
  trajectory was ever produced -- it remains validated only at the grids
  already used throughout this project. Full details in
  `tests/validation_runs/production_scale_profiling/metadata.json`.

- **2026-07-09 (yet later still, task #53): neutral_mixed's ~1e-12
  curved-grid floor closed out, without the planned C++ rebuild**. Per
  user direction to investigate while a production-scale grid run was in
  progress: task #52 left this flagged as a plausible-but-unproven
  floating-point-cancellation hypothesis, with the standing plan to
  confirm it via direct hermes-3 C++ instrumentation (this project's
  usual bar for calling something a real bug vs. an accepted floor). That
  turned out to be unnecessary -- a direct, line-by-line comparison of
  `operators/perpendicular.py::div_a_grad_perp_fv` against hermes-3's own
  `div_ops.cxx::FCI::dagp_fv` (`xflux`/`zflux`/the flux-divergence
  scatter-assembly) found every term matches exactly, and both
  implementations read the identical `fac_XX`/`XZ`/`ZX`/`ZZ`/`volume`
  values from the same grid file (neither side recomputes them
  independently) -- ruling out a formula/porting bug with high
  confidence, no rebuild needed.

  This also **corrected** part of task #52's own hypothesis: the residual's
  spatial pattern (flat ~2.2e-13 for x=3..23, growing to ~1e-12 for
  x=24..32) was attributed to `Dnn`'s large magnitude (~558 at the worst
  point) -- checked directly and `Dnn` is actually essentially **flat**
  across the whole domain (561.8 at x=3 to 560.4 at x=32, no jump at
  x=24). The large-`Dnn` explanation still accounts for why the *overall*
  floor is ~1e-12 rather than ~1e-16 (a large coefficient inflates flux
  magnitudes everywhere, amplifying ordinary rounding noise in the much
  smaller divergence), but not the specific x=24..32 growth -- more
  likely tied to this grid's own metric factors varying near the edge,
  consistent with the project's own earlier, independent finding
  (2026-07-06 metric-trust entry) that this class of curved production
  grid has metric terms varying by up to 100%+ near the boundary. Not
  chased further (would need `fac_XX`/`XZ`'s own x-profile directly) --
  an exact formula match plus a well-understood large-coefficient/
  large-metric-variation mechanism is a sufficient, honest explanation
  for a floor that isn't blocking anything. Full details in
  `neutral_mixed_curved/metadata.json`'s `task_53_follow_up_2026_07_09`.
  Task #53 closed; no code changes needed (the 5e-12 tolerance set in
  task #52 stands).

- **2026-07-09 (still later, task #50): `phi` added to the output
  writer**. `phi` was deliberately deferred when `io/output.py` was first
  built -- it isn't part of the integrated `State` pytree at all (see
  `physics/state.py`'s module docstring: it's recomputed inside
  `build_rhs`'s `rhs()` every call, never returned), so a saved trajectory
  never carries it. Added `physics/rhs.py::compute_phi_trajectory`, which
  recovers it after the fact by re-running the exact same `pi_hat` +
  `solve_phi` calls the RHS uses internally (same Laplacian factorization,
  just built once and applied per saved snapshot instead of per RHS call)
  -- not a re-derivation. `io/output.py::_species_fields` now writes it
  with explicit attrs matching a real hermes-3 dump's own `phi` variable
  exactly (confirmed directly: `conversion == Tnorm`, `units "V"`,
  `source "vorticity"`), the same approach already used for `Vort`.

  Extended `test_output_writer_xhermes_roundtrip.py` to check `phi`, which
  surfaced a real, previously-unknown quirk (not a bsting_rf bug): real
  hermes-3 dumps `phi` as **exactly 0.0 everywhere at t_index=0** --
  confirmed directly, the same class of "t=0 in the dump isn't the true
  initial-condition value" issue this project has already run into with
  `ddt()` (`phi` is an `outputVars()`-only diagnostic, never solved for
  the actual t=0 state, only computed starting from the first real RHS
  evaluation onward). bsting_rf's own `compute_phi_trajectory` *does*
  solve it at t=0 (there's no reason not to, and no reason to replicate
  hermes-3's placeholder), so the test now compares only at t_index>=1 --
  confirmed separately that bsting_rf's own t=0 phi is within ~0.1% of
  hermes-3's own t=1 phi (computed from the barely-evolved t=1 state),
  good independent evidence the solve itself is correct. Passes at
  1e-6 relative (this project's established Laplacian/vorticity precision
  bar -- see `laplacian_ny16`/`vorticity_ny16` -- not machine precision,
  since this is a genuine re-solve, not a pass-through value like N/NV/P/
  Vort). Full regression suite: 123 passed, 0 failed.

- **2026-07-09 (yet later, task #47): long-run trajectory stability
  check** (`trajectory_all_physics_curved_with_sheath_long`) -- task list
  item from the "what are we missing" review: the longest integrated
  trajectory checked anywhere in this project until now was 10 steps
  (t=0..0.01). Extended bsting_rf's own Kvaerno5+GMRES integration of the
  exact same `trajectory_all_physics_curved_with_sheath` config (h+, e,
  collisions, vorticity, sheath_boundary_parallel, diamagnetic_drift_fci
  on the real curved fci-example-1 grid) 1000x further, to t=10.0. This is
  deliberately **not** a hermes-3 comparison that far out -- two
  independent adaptive integrators are expected to diverge from each
  other at long times regardless of RHS correctness (already established
  in `trajectory_all_physics_curved_longer`), and running hermes-3 itself
  this many steps would cost hours given prior combined-run timings.
  Instead checked the one thing that actually matters for "does this
  blow up": boundedness and finiteness of bsting_rf's own trajectory.

  Result: no NaN/Inf at any of 100 saved snapshots. `h+`'s density and
  pressure stay essentially constant throughout (~1e-4 relative
  variation). `Vort`'s magnitude grows smoothly from ~0.042 (the original
  t=0.01 endpoint) to a peak of ~0.1995 at t~5.1, then **decreases** and
  settles into a quasi-steady oscillation around 0.14-0.16 by t=10 -- a
  physically sensible growth-then-saturation pattern (consistent with
  this run's own vorticity/diamagnetic-drift physics), not runaway
  numerical instability. The adaptive stepper needed noticeably more
  resolution during the growth/peak phase (t~2..6, most of 122 total
  steps) than during the initial near-flat period or the later settled
  oscillation -- itself a sanity-check that the step controller is
  behaving sensibly, not silently skipping real dynamics. Not pushed
  further (e.g. t1=50/100) since the growth-saturate-oscillate pattern
  already answers the actual question; a future task could extend
  further if a specific concern arises.

- **2026-07-09 (later still, task #52): neutral_mixed's curved-grid
  precision floor investigated and characterized**: per user direction to
  resolve this before moving to the next task list item, dug into why
  `combined_edge_physics_curved`'s `h` (neutral_mixed) species didn't
  reach the same machine precision as `h+`/`e`. First checked whether the
  *isolated* `neutral_mixed_curved` validation (which the combined run's
  gap traces back to) was itself at machine precision or just accepted
  under a loose, never-actually-measured `< 1e-8` bound -- it was the
  latter: actual achieved precision is ~1e-12 (1.85e-12 worst case),
  three orders of magnitude better than the bound but not the genuine
  ~1e-14 the same component reaches on a flat grid.

  Investigated properly rather than just re-recording the number:
  - Per-x-slice breakdown of the residual shows it's flat ~2.2e-13 for
    x=3..23, then grows smoothly across x=24..32 (the outer third of the
    domain) -- a smooth trend, not a spike concentrated at guard-cell-
    adjacent points the way every previously-fixed x-boundary-
    interpolation bug in this project has looked.
  - Decomposed `ddt(N)` into its two additive terms
    (`density_advection`, `density_perp`) at the worst point: both are
    comparable in magnitude to the final answer (no top-level
    catastrophic cancellation between them), but the relative error
    against hermes-3's own value is ~1.1e-7 -- only ~7 significant digits
    retained, not float64's usual ~15-16.
  - At that same point, `Dnn` (the local perpendicular diffusion
    coefficient neutral_mixed computes internally) is ~558 -- much larger
    than the O(1) `anomalous_D`/`chi`/`nu` coefficients the *same* shared
    finite-volume operator (`div_a_grad_perp_fv`, also used by
    `anomalous_diffusion_3d`) has been validated against everywhere else
    in this project.

  Leading hypothesis, evidence-based but **not proven** via the direct
  hermes-3 C++ side-by-side instrumentation every other confirmed bug in
  this project was held to before being called a formula bug: floating-
  point cancellation intrinsic to the finite-volume flux-difference
  stencil when the diffusion coefficient is large -- two mathematically-
  equivalent but differently-grouped implementations (bsting_rf's vs
  hermes-3's C++) of a divergence computed as the difference of much-
  larger face fluxes will disagree at roughly float64-epsilon scaled by
  the flux/divergence magnitude ratio, regardless of whether either
  formula is "wrong." Deliberately not chased into a full C++-rebuild-
  and-instrument cycle -- 1.85e-12 isn't blocking anything, and the
  ablation done alongside `combined_edge_physics_curved` already ruled out
  collisions/reactions/recycling as the cause of *that* run's larger
  ~1e-10/0.25%-relative floor (a different, inherited-precision effect,
  not this same intrinsic stencil floor).

  Fixed the record-keeping, not just the number: `neutral_mixed_curved/
  metadata.json` now records the actual achieved values and this
  investigation (`follow_up_2026_07_09`) instead of just the original
  loose bound; `test_neutral_mixed_curved_vs_hermes3.py`'s tolerance
  tightened from `1e-8` to `5e-12` (~5x the real worst case). This is the
  same standard every other validation run in this project is held to --
  the gap was that this one specific test had drifted from it.

- **2026-07-09 (later): first combined "edge/divertor-style" physics
  validation** (`combined_edge_physics_curved`) -- task list item #1 from
  the "what are we missing" review, the highest-value untested combination
  since no real hermes-3 FCI/stellarator example exercises it either. Built
  and ran a real hermes-3 reference combining, for the first time in this
  project, a genuine `neutral_mixed` species with `reactions` (ionisation/
  recombination/charge_exchange), `recycling_fci` (target recycling),
  `collisions`, `vorticity`, `sheath_boundary_parallel`, and
  `diamagnetic_drift_fci` all in one run, on the real curved fci-example-1
  grid. Component order (`h+, e, h, collisions, vorticity,
  sheath_boundary_parallel, diamagnetic_drift_fci, recycling_fci,
  reactions`) chosen per the same-day systematic incompatibility audit
  below and confirmed to run cleanly with no `ComponentScheduler`
  conflicts.

  Getting a real, comparable bsting_rf side required closing a genuine gap,
  not just writing a test: `physics/neutral_mixed.py::neutral_mixed()`
  existed and was validated in isolation (`neutral_mixed_ny32`,
  `neutral_mixed_curved`) but was never wired into
  `physics/rhs.py::build_rhs` -- every earlier neutral-species validation
  called it standalone, and `atomic_reactions_curved`'s own combined test
  deliberately avoided this by treating its neutral species as an ordinary
  evolved fluid instead. Wired in via a new `SpeciesConfig.neutral_mixed`
  flag (`config/schema.py`, mutually exclusive with evolve_density/
  momentum/pressure on the same species) and a dispatch branch in
  `rhs.py::_finally_pass` that calls `neutral_mixed()` instead of the ion/
  electron evolve_* trio for such a species, plus a `SPECIES_TYPE_FLAGS`
  entry (`config/components.py`) so a real `[name] type = neutral_mixed`
  BOUT.inp line resolves correctly too. `_finally_pass` now also takes
  `dagp_fv_factors` (threaded from `build_rhs`'s existing closure) since
  `neutral_mixed()` needs it for its own perpendicular-diffusion term.
  `temperature_floor_eV_normalized`/`neutral_lmax` are computed from
  `config.normalization.{Tnorm,rho_s0}` at call time (hermes-3's real
  0.1 eV / 0.1 m defaults, non-dimensionalized per-run), matching
  `test_neutral_mixed_curved_vs_hermes3.py`'s already-validated convention
  rather than the function's own Python-default values (which are
  pre-computed for a *different*, now-stale reference normalization and
  would silently be wrong for this run's Tnorm=20/Bnorm=2.5).

  One real cross-check caught during setup: bsting_rf's
  `config.include_collisions` is a single bundled flag with no per-pair
  on/off (see `_apply_collisions`'s own docstring), so matching the
  reference exactly required enabling `electron_neutral`/`ion_neutral`/
  `neutral_neutral` in the hermes-3 BOUT.inp's `[collisions]` block too --
  every earlier curved-grid combined run left these off since it had no
  real neutral species for them to apply to. Caught by reasoning about the
  mismatch *before* running the comparison (not by a failing test), and
  fixed by editing the reference's BOUT.inp and rederiving it, rather than
  weakening the check.

  `tests/parity/test_combined_edge_physics_curved.py`: full `build_rhs`
  pipeline (neutral_mixed + collisions + vorticity + sheath +
  diamagnetic-drift + ionisation + recombination + charge_exchange +
  target_recycling all active in one `rhs()` call) checked against real
  hermes-3 `ddt(N)/ddt(NV)/ddt(P)` per species and `ddt(Vort)`, at both
  real dumped snapshots (t=0 and t=0.001, the one CVODE step hermes-3
  itself took). Original changelog draft here loosely described this as
  "passes at 1e-9, within the expected combined-check range" -- **corrected
  after direct user pushback that this warranted checking, not asserting**.
  The real per-field numbers: `h+`/`e` (evolve_density/momentum/pressure)
  reach genuine machine precision, same as every other combined check on
  this grid (~1e-14 to 1e-18 absolute; ~1e-9 to 1e-13 relative) -- tightened
  to a 1e-11 tolerance accordingly. `h` (neutral_mixed) does not: ~1e-13
  absolute at t=0, growing to ~1e-10 (density/momentum) and 0.25%
  *relative* momentum error at t=0.001 -- kept at a separate, explicit 1e-9
  tolerance for this species only (not a shared, unexplained bound).

  Root-caused, not left as "acceptable combined-check noise": ablation
  (collisions off, reactions off, recycling off, one at a time, same
  dumped state) showed removing collisions or reactions makes `h`'s
  residual *much worse* (3.7e-7 to 4e-5) -- confirming both are correctly
  wired and genuinely load-bearing, not the source of the small residual.
  The real explanation is older: `neutral_mixed_curved`
  (`tests/validation_runs/neutral_mixed_curved/metadata.json`), the
  standalone validation of `physics/neutral_mixed.py` on this same curved
  grid, only ever recorded `"max_abs_diff_*": "< 1e-8"` -- the *tolerance*,
  not an actual achieved number -- and was never root-caused/tightened the
  way every other component's curved-grid floor was (see the Bxy-guard-cell
  fix entry below, which took every *other* component from a ~1e-9 floor
  to ~1e-13). `neutral_mixed` **does** reach genuine machine precision on a
  flat straight-slab grid (`neutral_mixed_ny32`: 3.3e-15, after the real
  `dissipative`/`fixflux` positional-argument fix documented there) -- so
  this is specifically a curved-grid gap, previously invisible because
  `neutral_mixed_curved`'s own test never reported (or was tightened
  against) its actual achieved number. This combined run is simply the
  first place that pre-existing gap shows up with real evidence. Filed as
  a follow-up (not chased further in this pass, to stay within this
  session's scope): root-cause `neutral_mixed`'s curved-grid floor the same
  way the Bxy fix did for evolve_density/momentum/pressure.

  Full regression suite: 123 passed, 0 failed (up from a 118-passed
  baseline -- +2 new tests here, +3 previously-deselected xhermes tests now
  counted since a prior session's work), confirming no regressions from the
  `_finally_pass` signature change or the new `SpeciesConfig` field.

  Aside, confirmed empirically while building the reference: this combined
  physics set is substantially stiffer than any earlier curved-grid
  combined run -- hermes-3's own single CVODE step (t=0 -> 0.001) took
  ~43 minutes wall time on one CPU core (995 RHS evals, vs.
  single-digit-to-low-hundreds for every earlier combined reference on the
  same grid) -- consistent with genuinely new physics interactions
  (neutral transport + reactions + recycling, now coupled to vorticity/
  drifts for the first time) rather than a run misconfiguration.

- **2026-07-09: systematic component-incompatibility audit**: per user
  direction to address every gap identified in the "what are we missing"
  review (task list, this session), rather than continue growing
  `config/components.py::INCOMPATIBLE_FLAG_PAIRS` reactively (it had
  exactly one entry, found only because a real combined run crashed).
  Grepped every ported component's real hermes-3 `.cxx`/`.hxx` source for
  `include/component.hxx`'s write-once accessors (`get<>()`/`IS_SET` mark
  a state key `final` + `final-domain`, blocking any later `set()` or
  `setBoundary()`; `getNoBoundary<>()`/`IS_SET_NOBOUNDARY` mark only
  `final-domain`, blocking a later `set()` but not `setBoundary()`) against
  every shared `state["fields"]`/`state["species"][name]` key, cross-
  referenced against `ComponentScheduler`'s two-pass transform-then-finally
  structure. Full findings recorded in `config/components.py`'s own
  comment block (kept next to the table it documents, not duplicated
  here). Headline results: no new mutually-exclusive pair was found --
  `recycling_fci`'s full-finalizing read of the recycle-source species'
  density/velocity/temperature (an ordering constraint, not a conflict)
  is already satisfied by `physics/rhs.py`'s existing fixed component
  order; `amjuel_reaction.hxx` (ionisation/recombination/charge_exchange)
  creates no write-once constraint at all; `quasineutral`/`zero_current`
  (the electron closure real hermes-3 stellarator/edge examples actually
  use, as opposed to this project's fully-evolved-electron workaround)
  touch neither `phi` nor anything electron_force_balance-adjacent, so
  there's no structural reason to expect a vorticity conflict there --
  flagged as a real coverage gap (untested, not unsafe) rather than a new
  incompatibility.

  Verified empirically alongside the audit, not just re-derived from
  source: built and ran the first-ever combined reference exercising
  `neutral_mixed` + `reactions` (ionisation/recombination/charge_exchange)
  + `recycling_fci` (target recycling) together with `collisions` +
  `vorticity` + `sheath_boundary_parallel` + `diamagnetic_drift_fci` on
  the real curved fci-example-1 grid -- see the
  `combined_edge_physics_curved` entry below for the full result. The
  component order chosen for that run (`h+, e, h, collisions, vorticity,
  sheath_boundary_parallel, diamagnetic_drift_fci, recycling_fci,
  reactions`) is exactly what this audit predicts is safe, and no real
  hermes-3 FCI/stellarator example combines this set to check against --
  confirmed directly by grepping every `examples/{fci,stellarator}/*/
  BOUT.inp` in this hermes-3 checkout (`transport-emc3` is the closest,
  but is only `h+, e, collisions, sheath_boundary_parallel,
  electron_force_balance` -- no neutrals, no reactions, no recycling, no
  vorticity).

- **2026-07-08 (yet later still): `io/output.py`, a hermes-3-compatible
  output writer** so bsting_rf run directories can be read by the same
  `xhermes`/`xbout` tooling used for real BSTING/hermes-3 runs (e.g.
  `$HOME/process_outputs/read_hermes.py`). Two things confirmed by direct
  testing against a real hermes-3 dump before writing any code: (1)
  `xhermes.open()` always parses `data/BOUT.settings` via
  `boutdata.data.BoutOptionsFile` — the *same* parser class used for
  BOUT.inp (identical `[section]`/`key = value` grammar) — so a plain copy
  of the run's own BOUT.inp at `data/BOUT.settings` works fine; there is no
  need to reproduce BOUT++'s full resolved-option-tree dump with its
  `# type: ..., doc: ..., source: ...` comments. (2) `xhermes.load.
  open_hermesdataset` auto-annotates `units`/`conversion` attrs on any 4D
  field it doesn't already recognize, purely from name prefix
  ("N"/"NV"/"T"/"V"/"P"/"phi") and on a fixed set of static geometry names
  ("dx", "g11", "J", ...) — without needing `ds.attrs["geometry"]` set to
  "fci" (a real curved-grid FCI dump has `geometry == ""` and still loads
  and unnormalises correctly). So the writer only sets `units`/`conversion`
  explicitly where that name-prefix heuristic would misfire — just `Vort`
  (its own name starts with "V", the velocity prefix) — everything else is
  left unset and filled in by xhermes itself. Also found and fixed one real
  gap this way: without an explicit `use_metric_3d=1` mesh scalar, xbout
  falls back to a strict `nz*dz == 2*pi*(ZMAX-ZMIN)` toroidal-domain-size
  check that FCI's non-uniform-in-y `dz` legitimately fails, producing a
  spurious warning on every load (confirmed absent on a real hermes-3 FCI
  dump, which sets `use_metric_3d=1` explicitly for exactly this reason).
  Validated three ways: (a) a full round-trip test
  (`tests/parity/test_output_writer_xhermes_roundtrip.py`) that writes 3
  timesteps taken directly from a real hermes-3 dump, reopens via
  `xhermes.open()`, and confirms both the raw (normalized) and unnormalised
  (physical-unit) values match to machine/near-machine precision; (b) the
  real `$HOME/process_outputs/read_hermes.py` script run as a subprocess
  against a writer-produced directory — confirmed it opens and prints
  coordinates correctly; (c) a separate direct check with `xhermes.
  open(..., chunks=None)` (eager loading) confirming full plotting-style
  field access (`.isel(t=...).sel(y=...,z=...)`) works end-to-end.
  **Not a bug in this writer**: `read_hermes.py`'s own plotting functions
  raise `FileNotFoundError` under pytest's default *lazy* dask+h5py loading
  because the script's own `os.chdir()` into `processed_outputs/` happens
  before the lazy arrays are computed, invalidating their relative dump
  path — reproduced identically against the *real*, unmodified hermes-3
  validation-run dump, so this is a pre-existing quirk of the script/xbout's
  lazy backend, not something introduced here. Per explicit user
  instruction, `read_hermes.py` itself was not modified or touched.
  Deliberately out of scope for this pass: `phi` (would require re-running
  the Laplacian solve, not just writing already-computed trajectory data)
  and hermes-3's cvode/PETSc/build-flag diagnostic scalars (`cvode_*`,
  `has_*`, `wtime*`) — meaningless for a diffrax-based integrator, so not
  fabricated.
- **2026-07-08 (correction): the "confirmed FieldFactory product bug" was
  a misdiagnosis, not a real hermes-3 bug**: several archived BOUT.inp
  files (`diamagnetic_drift_ny16`, `anomalous_diffusion_3d_ny16`,
  `exb_drift_ny32`, others) carry a comment claiming a "confirmed
  FieldFactory bug where a product of x/z-varying trig terms evaluates to
  exactly 0 everywhere," and work around it by using sums instead.
  Investigated while scoping the BOUT.inp loader's expression parser
  (which needs to know whether this is real hermes-3 behavior to
  replicate). It is not: reproduced the exact failing expression
  (`sin(0.9*x)*sin(2.0*z)`-style) on the exact archived grid file those
  tests used (`diamagnetic_drift_ny16`'s
  `MMS_straight_slab_8_32_4_True.fci.grid.nc`, `nz=4`) via a real
  hermes-3 run, and found the real cause: on that specific 4-point
  z-grid, `z = 2*pi*k/4 = k*pi/2` for `k=0..3`, so
  `sin(2.0*z) = sin(k*pi) = 0` (to floating-point epsilon) at *every*
  grid point, for any integer `k` -- a numerical aliasing artifact of
  that one coefficient choice (`2.0`) on that one coarse grid, unrelated
  to multiplication vs addition. Confirmed the same coefficient behaves
  completely normally at `nz=8/16/128`, and that a genuine product
  expression (`sin(0.9*x)*cos(z)`) evaluates correctly (nonzero, properly
  varying) on the real curved production grid (`fci-example-1`,
  `nz=128`). The archived BOUT.inp files themselves are left unmodified
  (permanent historical record, per the record-keeping convention --
  their sum-form workaround is harmless, just unnecessary), but
  `config/expressions.py` (the new BOUT.inp loader's expression parser)
  does *not* special-case products in any way, since there is nothing to
  replicate.

- **2026-07-08 (later still): real BOUT.inp → RunConfig loader, full
  FieldFactory fidelity**: per user direction that as more (potentially
  mutually incompatible) physics is ported, bsting_rf's input should be
  "the same BOUT.inp that is fed to BSTING," not a hand-transcribed Python
  `RunConfig` -- every validation run in this project until now used the
  latter. Investigating found `config/parser.py::parse_bout_inp` (already
  existing, structural `[section]`/`key=value` parsing) was never actually
  wired to `RunConfig` construction anywhere, and `RunConfig.from_dict`
  was stale/dead code (unused, missing most of `RunConfig`'s own fields) --
  removed. Per user decision, built full FieldFactory expression fidelity
  (not just component/species selection), staged as:

  1. **`config/expressions.py`** -- a mechanical (token-by-token, not
     precedence-table-derived) port of BOUT-dev's `ExpressionParser`
     (`external/BOUT-dev/src/sys/expressionparser.cxx`) + built-in
     generator registry (`field_factory.cxx`). Grammar confirmed from
     source, not guessed: binary op precedence table, reserved-character
     set, number/identifier lexing (including backtick-quoted identifiers
     and implicit multiplication, e.g. `2x` = `2*x`), and every confirmed-
     used function (`sin cos tan acos asin atan sinh cosh tanh exp log
     sqrt abs erf gauss H fmod min max clamp power round where`).
     Deliberately reproduces BOUT-dev's own unary-minus quirk (`2*-3`
     parses as `(2*0)-3 = -3`, not the "obvious" `-6`) rather than a
     tidier reimplementation, since full fidelity means matching BOUT.inp's
     actual behaviour. `sum()`, `[context=value]` blocks, `{param}`
     syntax, `ballooning()`/`mixmode()`/`tanhhat()` explicitly out of
     scope (tokamak-topology/PRNG/profile functions, unused by any real
     FCI/stellarator example) -- raise a clear error rather than silently
     mis-parsing.
  2. **`config/coordinates.py`** -- the `x`/`y`/`z`/`t` binding every
     expression needs, **empirically verified** (not just derived from
     reading `generator_context.cxx`/`boutmesh.cxx` source) against a real
     hermes-3 run on the actual W7-X grid this project uses
     (`tests/validation_runs/xyz_coordinates_curved`): `[Nh+]`/`[NVh+]`/
     `[Ph+]` set to `function = x`/`y`/`z`, dumped, and compared directly.
     `x`/`y` match hermes-3 exactly at every interior point; `z` matches
     everywhere. Guard cells: `x` does not match a linear extrapolation
     (hermes-3 reflects about the boundary instead) -- already the exact
     region every parity test's mask excludes, so harmless; `y`'s guard
     cells wrap periodically, and the *same* interior formula taken modulo
     `2*pi` was confirmed to reproduce them exactly too (implemented, a
     real improvement).
  3. **`config/resolve.py`** -- cross-reference resolution (`section:key`,
     backtick-quoted, and bare same-or-ancestor-section lookups), mirroring
     `ExpressionParser::resolve()`/`FieldFactory::findOption()` exactly
     (`field_factory.cxx`:314-410) including `findOption`'s own
     parent-chain walk-up for bare names (not just "current section").
     `units:*` (from `Normalization`) and `mesh:*` (any grid-file
     variable) resolve too. Found and fixed a real bug in this project's
     own new code during unit testing: the infinite-recursion guard
     originally keyed on the *caller's* section + raw name string, which
     never actually caught a cycle spanning multiple sections (each hop
     produces a different key); fixed to key on the *resolved location*
     instead (where the value physically lives), matching how hermes-3's
     own cache/lookup-stack is keyed.
  4. **`config/boundary_parser.py`** -- `dirichlet`/`dirichlet_o2`/
     `neumann`/`neumann_o2`/`neumann_O2` + optional `(value)` (itself a
     full expression) into `physics/boundary_x.py::XBoundaryCondition`,
     matching that module's own already-established scope exactly (same
     two operators, scalar-only value -- a genuinely spatially-varying
     boundary value is out of scope and raises a clear error, since
     `apply_x_boundary` has no code path to receive one).
  5. **`config/components.py`** -- a plain lookup table (not a dynamic-
     dispatch mechanism) from hermes-3 component/species-type names to
     `RunConfig`/`SpeciesConfig` fields, including a regex classifier for
     the AMJUEL/hydrogen reaction-equation component names (e.g.
     `"h + e -> h+ + 2e"` -> ionisation), confirmed against this project's
     own real `atomic_reactions_curved` BOUT.inp. Also
     `RunConfig.validate()` (`INCOMPATIBLE_FLAG_PAIRS`): a small,
     data-driven table of known-incompatible component pairs, seeded with
     `electron_force_balance`+`vorticity` -- this is what directly serves
     "make sure the RHS composition adjusts correctly as more physics is
     added": a newly-discovered incompatibility is a one-line table entry
     from now on, not a new mechanism.
  6. **`config/loader.py`** -- `load_run_config`/`load_initial_state`
     assemble stages 1-5 into a real, working `RunConfig` + initial
     `State` from a BOUT.inp path. Species are discovered from
     `[hermes] components=` by checking which entries name their own
     section with a `type=` key -- no hardcoded species-name list needed.

  **Capstone end-to-end validation**
  (`tests/parity/test_bout_inp_loader_end_to_end.py`,
  `tests/validation_runs/thermal_conduction_curved/
  bout_inp_loader_metadata.json`): loaded task #37's own real archived
  BOUT.inp (unmodified, the same file already fed to hermes-3) through
  the new loader with **zero hand-written Python `RunConfig`** --
  species discovery, `type=`/`charge`/`AA` (including `AA = 1.0 / 1836.0`
  as a genuine expression, not a plain float) parsing, `thermal_conduction`,
  and `include_collisions` all came from the BOUT.inp text alone. Two
  checks both pass: (1) the loader's evaluated `function=` initial
  conditions match hermes-3's own t=0 dump exactly at every interior
  point (x guard cells differ, per the already-documented coordinates.py
  limitation -- masked, same as every other test); (2) feeding that state
  through `build_rhs` (built from the *loaded* `RunConfig`) reproduces
  hermes-3's own `ddt()` diagnostics to the same genuine machine precision
  every hand-configured parity test in this project already achieves.

  **Follow-up, not yet done**: this end-to-end check exercises species
  discovery + collisions + thermal_conduction; `anomalous_D`/`chi`/`nu`
  field evaluation, boundary-condition parsing, `[Vort]` initial
  conditions, and `diamagnetic_drift_fci`/`sheath_boundary_parallel`
  component mapping are each unit-tested individually (stages 1-5) but not
  yet combined in one real end-to-end BOUT.inp run -- a natural next step
  is rerunning this same pair of checks against
  `trajectory_all_physics_curved_with_sheath`'s real BOUT.inp, which
  exercises all of them at once.

- **2026-07-08 (later still, task #37): thermal_conduction self-consistently
  wired to collision_frequency**: per user direction to start on the
  remaining physics gaps, `evolve_pressure.cxx`'s parallel heat conduction
  term (`kappa_par = kappa_coefficient * Pfloor * tau / AA`,
  `tau = 1/collision_frequency`) is now computed from real
  collision physics (`physics/rhs.py::_apply_thermal_conduction`, run
  after `_apply_collisions`) instead of only accepting a precomputed
  `kappa_par` from an external source. `kappa_coefficient` defaults per
  species type (`is_electron` -> `3.16/sqrt(2)`, `charge==0.0` -> `2.5`
  (neutral), else -> `3.9` (ion) — the equivalent of hermes-3's own
  name-string-based `identifySpeciesType` dispatch, adapted to this
  project's existing charge/`is_electron` partition) with an optional
  per-species override (`SpeciesConfig.kappa_coefficient`).
  `evolve_pressure.py` itself needed no change to its core formula —
  `kappa_par` support already existed there from when the component was
  first ported, gated on a value that was, until now, always supplied
  externally (e.g. read from a hermes-3 dump for validation).

  First attempt naively applied `ion_viscosity.py`'s separately-
  interpolated-factors fix (needed there because `eta/Bxy` combines a
  fresh temporary with `Bxy`, a geometry field carrying real precomputed
  parallel slices) to `kappa_par`'s `Pfloor`/`tau` factors too, on the
  assumption it would generalize. It didn't: a small (~8.7e-11 to ~1.1e-8),
  not-boundary-localized residual remained. Root-caused via direct
  hermes-3 C++ instrumentation of `EvolvePressure::finally()` (reverted
  after, `git diff` confirmed clean): `collision_frequency` (and hence
  `tau`) is itself a fresh temporary built the same `rhs()` call, with no
  precomputed parallel slices of its own — hermes-3's own
  `kappa_par.yup()`/`.ydown()` are a plain, on-demand FCI interpolation of
  the whole *combined* `kappa_par` field, confirmed by comparing three
  candidate interpolation strategies against hermes-3's own printed
  slice values at a real curved-grid point: the naive combined-field
  interpolation matched to the last printed digit; the separately-
  interpolated-factors version did not. Reverted to the naive approach —
  genuine machine precision on the first re-test.

  Along the way, caught and fixed a bug in the *debugging harness itself*
  (not a physics bug): `io/hermes3_dump.py::get_field()` strips the
  y-guard row from a dumped array (returns `ny=8`, not the mesh's full
  `LocalNy=10`), so a raw C++ `Field3D` index and a `get_field()`-derived
  array index differ by one in `y` — an early debug comparison used
  mismatched indices between the two and produced a spurious ~2% apparent
  `collision_frequency` discrepancy that was actually just two different
  grid points being compared. Worth remembering for any future direct-
  C++-instrumentation debugging session that picks a grid index from a
  Python-side `get_field()` array.

  Validated on the real curved `fci-example-1` grid, both species
  (exercising the electron and ion `kappa_coefficient` branches in one
  run), `ddt(P)` to genuine machine precision at 3 real snapshots
  (`tests/validation_runs/thermal_conduction_curved`).

- **2026-07-08 (first multi-step trajectory check, task #36)**: per user
  direction ("let's move on to the multi-step trajectory... it should be
  possible to do both" RHS-per-snapshot and integrated-trajectory checks
  simultaneously), built `tests/validation_runs/trajectory_all_physics_curved`
  (fci-example-1's W7-X grid, `components = h+, e, collisions,
  diamagnetic_drift_fci, vorticity`, h+'s anomalous_diffusion_3d,
  `nout=2` -> t=0, 0.001, 0.002) and its parity test
  (`tests/parity/test_trajectory_all_physics_curved.py`), the first
  validation run in this project combining collisions, diamagnetic drift,
  anomalous diffusion, and vorticity simultaneously on a real curved grid.

  Getting the BOUT.inp to even *run* surfaced two hermes-3
  component-compatibility constraints never exercised by any earlier
  validation run in this project (every prior test used vorticity XOR
  {electron_force_balance, sheath_boundary_parallel}, never both):
  1. `electron_force_balance` and `vorticity` are genuinely mutually
     exclusive in real hermes-3 -- `electron_force_balance.cxx` throws if
     `state["fields"]["phi"]` is already set, since it's an *alternative*
     closure for the parallel electric field, not a supplement to
     vorticity's self-consistent phi solve. Not a bug to fix -- electrons
     here fully evolve their own N/NV/P instead, so no closure component
     is needed.
  2. `sheath_boundary_parallel` and `vorticity` hit a real
     `ComponentScheduler` "already used" write-once conflict over
     `state["fields"]["phi"]` (`sheath_boundary_parallel.cxx` ~line 341)
     with this run's component order. Left out of this first combined run
     rather than chased down further at the time. **Correction (2026-07-08,
     later entry below)**: this was NOT "regardless of listed order" as
     first assumed -- it was purely a component-list-order bug (sheath
     listed before vorticity); listing vorticity first resolves it
     completely, with no architectural conflict at all. See the later
     entry for the full mechanism and
     `trajectory_all_physics_curved_with_sheath` for the corrected,
     working combined run.
  3. `diamagnetic_drift_fci` was originally ordered before
     `electron_force_balance`/`sheath_boundary_parallel` and hit two more
     "already used"/"already set" `ComponentScheduler` errors (reading
     density's boundary value before `sheath_boundary_parallel` sets it;
     writing `momentum_source` after `electron_force_balance` already
     consumed it) -- resolved by reordering, moot once (1)/(2) removed
     those components from this run's final component list.

  With a working reference run in hand, two checks were built, per the
  user's request to do both simultaneously:
  - **`test_rhs_matches_hermes3_at_each_snapshot`**: feeds hermes-3's own
    real evolved state at each of t_index=0,1,2 into bsting_rf's rhs() and
    compares ddt(N/NV/P/Vort) against hermes-3's own ddt() diagnostics at
    that same snapshot -- isolates RHS correctness from integrator
    differences, so (unlike a real trajectory comparison) this CAN be held
    to genuine machine precision. **Passes at the same ~1e-12 to 1e-18 bars
    as `test_vorticity_curved_vs_hermes3.py` at every one of the three
    snapshots** -- confirms the RHS stays correct as the state evolves
    away from the initial condition, not just at t=0.
  - **`test_integrated_trajectory_tracks_hermes3`**: starts from hermes-3's
    t=0 state, integrates forward with bsting_rf's own diffrax integrator
    to real times t=0.001/0.002, and compares against hermes-3's dumped
    state there. Two real findings:
    - `Kvaerno5` (this project's default implicit solver, matching
      hermes-3's own BDF/Newton CVODE) tries a *dense* Newton linear solve
      by default at this problem's real size (`neq=229376`) -- confirmed
      (not assumed) infeasible: a single step attempted a ~22TB
      allocation. Worked around by using `Tsit5` (explicit, adaptive) for
      this first short trajectory instead. A matrix-free/Krylov linear
      solver for the implicit path is real follow-up work for
      `integrate/diffrax_backend.py`, needed before Kvaerno5 is usable at
      production grid sizes.
    - Result with Tsit5 (rtol=1e-8, atol=1e-12, dt0 down to 1e-6):
      density/pressure/vorticity max abs diff ~1e-9 to 1e-12 at both
      t=0.001 and t=0.002; momentum ~6.5e-9 to 2.7e-8 (h+) and similar for
      e (e's *relative* error looks larger, ~1e-3, only because electron
      momentum's absolute scale is tiny -- AA_e = 1/1836). This is
      substantially closer than the "qualitative only" bar the project
      plan sets for integrator-vs-integrator comparisons (Kvaerno5-vs-
      CVODE was flagged as expected to diverge more) -- a good sign for
      RHS correctness, though only two short steps have been checked so
      far.
    - **GPU vs CPU, unprompted but decisive**: this same test took over
      25 minutes on a CPU-only node without finishing (JIT-tracing/
      compiling the full adaptive-step loop, no GPU), and 44.7 seconds on
      a real GPU node (`srun -p gpu --gres=gpu:1`, confirmed `CudaDevice`)
      -- the CPU run was left running per user direction ("no need to
      kill this job... might as well keep it running, since we're on a
      cluster") but the GPU path is what actually produced the numbers
      above. This is the first real GPU exercise of `build_rhs` combined
      with an actual multi-step `diffrax.diffeqsolve` (not just a single
      RHS evaluation) -- confirms the existing GPU pipeline
      (`bsting_rf_gpu_setup` memory, `cluster/run_gpu.sbatch`) extends
      cleanly to genuine trajectory integration, which will matter a lot
      once GPU speed optimization (the plan's M4 milestone) starts.

- **2026-07-08 (later): Kvaerno5 fixed at production grid size; trajectory
  check extended to 10 steps**: per user direction to explain and fix the
  Kvaerno5 dense-solve limitation flagged above while also testing longer
  trajectories. Root cause confirmed precisely: `Kvaerno5`'s Newton
  iteration goes through diffrax's default `root_finder`, `VeryChord`,
  which uses `lineax.AutoLinearSolver` for the per-iteration linear solve
  -- that picks a *dense* direct solve, materializing and factorizing the
  full `neq x neq` Jacobian (`neq=258048` here), which is what actually
  attempted the ~22TB allocation. Not a bsting_rf physics bug -- purely
  the wrong linear-algebra strategy for a state this large (hermes-3's own
  SUNDIALS CVODE never forms a dense Jacobian either, for the same
  reason). Fixed in `integrate/diffrax_backend.py`: `Kvaerno5` is now
  built with `root_finder=optimistix.Newton(..., linear_solver=
  lineax.GMRES(...))` -- GMRES only ever needs Jacobian-vector products,
  available matrix-free via autodiff, so the Jacobian is never
  materialized. One real wrinkle along the way: `VeryChord` (diffrax's
  default root_finder) caches the Jacobian/linear-solver state across
  Newton iterations as a "chord" optimization, but that cached state isn't
  a valid pytree when the linear solver is GMRES in this diffrax 0.7.2 /
  lineax 0.1.1 pairing -- raised a `TypeError` on a tiny 8x4x8 test grid
  (`tests/unit/test_integrate_plumbing.py`), caught before it ever reached
  the real grid. Switched to `optimistix.Newton` as the root finder
  instead, which recomputes the matrix-free Jacobian-vector product each
  iteration rather than caching it -- passes on both the small grid and
  the real production grid.

  Verified at full problem size on a GPU node (`neq=258048`): a second,
  unrelated OOM appeared after the GMRES fix -- a SLURM `srun` host-memory
  cgroup limit (default 7.5GB) hit at ~7.6GB actual usage. A mundane
  resource request, not an algorithmic wall (unlike the dense-solve
  ~22TB attempt, which is infeasible on any hardware) -- fixed with
  `--mem=32G`.

  With Kvaerno5 now usable, extended the multi-step trajectory check from
  2 to 10 real hermes-3 output steps (`tests/validation_runs/
  trajectory_all_physics_curved_longer`, t=0..0.01, otherwise identical
  BOUT.inp) and its parity test
  (`tests/parity/test_trajectory_all_physics_curved_longer.py`):
  - **RHS-only check, all 11 snapshots**: still genuine machine precision
    (same ~1e-13/1e-12 bars), confirming RHS correctness doesn't decay
    running 5x further from the initial condition.
  - **Integrated-trajectory check, now via the fixed Kvaerno5+GMRES
    instead of the short run's Tsit5 workaround**: max abs diff grows
    smoothly and monotonically from ~1e-9 (t=0.001) to ~1e-7 (t=0.01) for
    density/pressure/vorticity, and ~1e-8 to ~1e-6 for momentum --
    consistent with the expected slow divergence of two independent
    adaptive integrators (bsting_rf's GMRES-Newton Kvaerno5 vs hermes-3's
    BDF-Newton CVODE), not a blowup or a growing-error red flag.
    `e.momentum`'s *relative* error spikes as high as ~44% at some steps
    purely because `e.momentum` itself crosses near-zero at those times;
    its absolute error stays ~1e-7, negligible next to every other field.
    Whole 10-step trajectory: 81s wall time on GPU (JIT compile + all 10
    steps).

  This closes out the Kvaerno5/matrix-free-linear-solver follow-up noted
  in the entry above. Remaining follow-up, unrelated to this fix: add
  `sheath_boundary_parallel` back into the combined run once its
  `vorticity`-ordering conflict is resolved.

- **2026-07-08 (even later): sheath_boundary_parallel/vorticity "conflict"
  was a component-order bug, not an incompatibility**: per user direction
  to investigate the ordering conflict left open above, rather than assume
  it's architectural. Read `include/component.hxx` (hermes-3's write-once
  Options tracking: `set()`/`setBoundary()`/`setCheck()`, which mark/check
  `"final"` and `"final-domain"` attributes on an `Options` node) alongside
  `vorticity.cxx` and `sheath_boundary_parallel.cxx` line by line:
  - `Vorticity::transform()` (vorticity.cxx:713) calls plain `set()` on
    `fields["phi"]` -- `set()` only *checks* prior finality via
    `setCheck()`; it doesn't mark anything final itself.
  - `SheathBoundaryParallel::transform()` reads phi via
    `IS_SET_NOBOUNDARY`/`getNoBoundary` (sheath_boundary_parallel.cxx:132,
    341), which marks only `"final-domain"`, then calls `setBoundary(phi)`
    (line 345), which only checks `"final"` (not `"final-domain"`) --
    unaffected by that marking.
  - `Vorticity::finally()` (vorticity.cxx:720) is the *only* call that
    marks BOTH attributes, via a plain `get<Field3D>()` -- but
    `ComponentScheduler::transform()` runs every component's `transform()`
    before any `finally()` (confirmed in `component_scheduler.cxx`), so
    this always happens strictly after sheath's `setBoundary()` call, no
    matter the listed order between the two components.
  - Conclusion: listing `vorticity` **before** `sheath_boundary_parallel`
    should avoid the conflict entirely. The original failure ("Setting
    value of phi but it has already been used in
    sheath_boundary_parallel.cxx:341") makes sense as the *reverse* order:
    sheath's `IS_SET_NOBOUNDARY` read marks `"final-domain"` first, then
    vorticity's plain `set()` throws, since `setCheck()` checks BOTH
    attributes.

  Verified empirically, not just re-derived from source: reordered to
  `h+, e, collisions, vorticity, sheath_boundary_parallel,
  diamagnetic_drift_fci` (`diamagnetic_drift_fci` still needs to come
  *after* sheath -- already established separately: it reads species
  density via `IS_SET`/`GET_VALUE`, marking both attributes, which would
  block sheath's later `setBoundary(density)` if reversed) and reran the
  full combined-physics reference on
  `tests/validation_runs/trajectory_all_physics_curved_with_sheath`
  (10 steps, t=0..0.01). Runs cleanly, no `ComponentScheduler` errors.

  A first pass at checking the dump showed an alarming `ddt(Vort)` value
  of ~9e11 at an x=0 guard cell, at t=0 only. Initially characterized
  (wrongly, hand-wavily) as "the same kind of guard-cell artifact" as a
  ~6.5e11 value in the sheath-free `trajectory_all_physics_curved_longer`
  run -- **the user correctly pushed back**: "if it isn't present in
  hermes-3, it shouldn't show up here" -- prompting an actual
  investigation instead of an assumption.

  Root cause, found by instrumenting hermes-3's own `Vorticity::transform`/
  `finally` directly (printing `ddt(Vort)` after each additive term, at the
  exact blown-up grid index, gated to the first RHS call; reverted after,
  `git diff` confirmed clean) -- **confirmed genuinely uninitialized
  memory, not a computed value of any kind**:
  - The blow-up traced to exactly one term: the diamagnetic bracket,
    `bracket(logB, P, BRACKET_ARAKAWA)` (vorticity.cxx:670). The parallel
    current term (`Div_par(jpar)`), also instrumented, was confirmed
    well-behaved at the same points (`J`/`g_22` there are themselves huge,
    ~1e11, but cancel cleanly in `Div_par`'s `sqrt(g_22)*Grad_par(f*J/
    sqrt(g_22))/J` form).
  - `bracket(..., BRACKET_ARAKAWA)`'s result field is allocated via
    `emptyFrom()` (BOUT-dev `include/bout/field.hxx:186`), documented
    verbatim as "a data array that is allocated but not initialised".
  - Its Arakawa-scheme kernel (BOUT-dev `src/mesh/difops.cxx:1012`,
    `BOUT_FOR(j2D, result.getRegion2D("RGN_NOBNDRY"))`) only ever writes
    the non-boundary region -- guard cells are never touched.
  - `vorticity.cxx` adds this straight into `ddt(Vort)` with no masking,
    so whatever bit pattern was already sitting in that memory slot is
    what gets dumped. Only visible at t=0 because that's the first time
    in the process's lifetime this exact `Field3D` shape is allocated
    (a "cold" memory page); later RHS calls reuse a recycled buffer
    holding smaller, smoothly-varying leftovers from other legitimate
    computations, not because anything becomes more "correct".

  This *is* genuinely present in hermes-3 -- confirmed by reading
  `ddt(Vort)` out of hermes-3's own C++ object directly, not via the
  dumped NetCDF -- but it is uninitialized memory, not a computed
  diagnostic value in any physical sense. hermes-3 itself defines no
  answer for `ddt(Vort)` at these guard cells (its own kernel explicitly
  skips them), so there is nothing there for bsting_rf to reproduce, and
  excluding them via `mask` is the only correct comparison, not a
  convenient dodge. At the masked interior, `ddt(Vort)` at t=0 is
  bit-identical between the sheath and no-sheath runs (same initial
  condition, unaffected by a component that only touches boundaries),
  confirming `sheath_boundary_parallel`'s real physical effect stays
  confined to the boundary-adjacent region, exactly as expected -- never
  a real physics conflict with vorticity.

  Both trajectory checks pass on this new run
  (`tests/parity/test_trajectory_all_physics_curved_with_sheath.py`):
  - RHS-only, all 11 snapshots: genuine machine precision, same bars as
    every other snapshot check.
  - Integrated trajectory (Kvaerno5+GMRES), 10 steps: max abs diff grows
    smoothly from ~1e-8/1e-11 (t=0.001) to ~1e-5/1e-9 (t=0.01) -- somewhat
    larger than the sheath-free run's ~1e-9 to ~1e-7 (sheath boundary
    conditions add extra numerical stiffness the two independent
    integrators handle slightly differently near the boundary) but still
    far below the sanity bound and tiny relative to field magnitudes.
    84.89s wall time on GPU.

  This closes out the sheath_boundary_parallel follow-up. This combined
  run (collisions + diamagnetic drift + anomalous diffusion + vorticity +
  sheath boundary) is now the most complete real-hermes-3 reference this
  project has validated against.

- **2026-07-07 (vorticity verified on a real curved grid; two genuine bugs
  found and fixed)**: per user direction ("we have no comprehensive tests
  that include vorticity on a curved geometry... let's verify"), built
  `tests/validation_runs/vorticity_curved` (fci-example-1's W7-X grid,
  `components = h+, e, vorticity`, every real default vorticity term on)
  and its parity test. Found and fixed the G1/G3 Christoffel-term
  normalization bug (documented in `grid/geometry.py::normalize_geometry`)
  and replaced the GMRES-per-call Laplacian solve with a one-time dense
  per-y-plane factorization (`operators/laplacian.py::
  factorize_laplacian_per_plane`) — both already reflected in this file's
  earlier entries and `grid/geometry.py`'s own docstring. The remaining,
  much harder problem: pressure's `ddt(P)` disagreed with hermes-3 by
  ~2.5e-3 absolute (dominant relative to its own ~8e-4 scale), worst near
  the x-boundaries, present but nonzero even at the domain center. Two
  independent, genuine bugs were compounding here, both invisible on every
  flat-grid test in this project used until now:
  1. **`operators/perpendicular.py::bracket_std`**: this project's port of
     BOUT-dev's `bracket()` default case (`BRACKET_STD`) used a plain
     central difference to combine the metric-derived velocity with the
     second field's gradient. Reading BOUT-dev source
     (`deriv_store.hxx`/`index_derivs.cxx`) directly found this is wrong:
     `b0xGrad_dot_Grad`'s `VDDX`/`VDDZ` calls default to method `"U1"` --
     first-order upwind (`vc>=0 ? vc*(f.c-f.m) : vc*(f.p-f.c)`), a
     direction-dependent *one-sided* difference, not a central one. Fixed
     `bracket_std` to replicate this exactly (the upwind branch selection
     depends only on the sign of the first field's own derivative, which
     is still a plain central difference via `DDX`/`DDZ`'s own default
     `"C2"` method -- only the *combination* step was wrong). Verified
     directly against hermes-3's own internal `bracket(logB,phi)` value
     via C++ instrumentation at multiple points on multiple y-planes,
     including a large-magnitude (~1.775e-3) near-x-boundary one: matches
     to ~1e-5 relative. On a flat/straight-slab grid `logB` is ~constant,
     making this whole term (and thus this bug) negligible regardless of
     which difference scheme is used -- why it was invisible until now.
  2. **`physics/vorticity.py::diamagnetic_energy_source`** (the deeper,
     more interesting bug): even with (1) fixed, the array-wide pressure
     residual barely changed. An initial diagnosis wrongly blamed
     `ComponentScheduler` ordering (theorizing that `Vorticity::finally()`,
     listed last in `components = h+, e, vorticity`, writes
     `species["energy_source"]` too late for `EvolvePressure::finally()`
     to read it) -- **this was wrong**, caught by direct user challenge
     ("did you not replicate hermes-3 two pass method for updating
     quantities?"). Verified the real mechanism instead, via a
     `DEBUG_CALL_COUNT` probe in `hermes-3.cxx::Hermes::rhs()` plus
     write/read prints in `vorticity.cxx`/`evolve_pressure.cxx`:
     `ComponentScheduler::transform()` runs two fully separate loops --
     *every* component's `transform()`, then *every* component's
     `finally()` -- and the diamagnetic `energy_source` write lives inside
     `Vorticity::transform()`, not `finally()`, so it is always visible to
     species' `finally()` reads within the same `rhs()` call, regardless
     of listed order. The real bug: BOUT-dev's `bracket(f, g)` (default
     `BRACKET_STD` case) already returns `bracket_factor * bracket_std(f,
     g)` internally, but hermes-3's own source line is `P * 2.0 *
     bracket(logB, phi) * bracket_factor` -- an *explicit* second
     multiplication -- so the real total scaling is `bracket_factor**2`,
     not `bracket_factor`. This project's Python only applied
     `bracket_factor` once, making the term ~1/bracket_factor (~1e7x, at
     the grid point checked) too large. Fixed by squaring it; verified the
     resulting `energy_source` value against hermes-3's own internal value
     to 5 significant figures.
  With both fixes, `h+`/`e` pressure's max abs diff dropped from ~2.5e-3
  to genuine machine precision (~1e-15 to 1e-18 relative) -- density and
  momentum were already there. Test tolerances tightened accordingly
  (`tests/parity/test_vorticity_curved_vs_hermes3.py`).

  A **third, independent bug**, in `physics/vorticity.py::
  parallel_current_vort_source`, was found afterward: `ddt(Vort)` itself
  still disagreed with hermes-3 at ~1.2e-6 relative (2.2e-9 absolute,
  525/29133 masked points over 1e-6 relative) even with density, momentum,
  and pressure all at machine precision -- per the user's explicit
  standard ("1e-9 is not machine precision... verified they give the same
  output to machine precision"), this was not acceptable and was tracked
  down by direct, systematic cross-checking of every relevant C++ function
  (`fci.cxx`, `hermite_spline_xz.cxx`, `evolve_density.cxx`,
  `evolve_momentum.cxx`) rather than assumption. Root cause: hermes-3's
  real `species["momentum"]` (what `Vorticity::finally()` actually reads
  to build `jpar = sum (Z/A)*NV`) is *not* the solver's raw evolved NV --
  `EvolveMomentum::transform()` reconstructs `NV = AA * N * V` (line
  ~140), where `N` is the *already density-floored* state density
  (`evolve_density.cxx`: `set(species["density"], floor(N, 0.0))`) and `V
  = NV_solver / (AA*Nlim)`. Crucially, BOUT-dev's `floor(f, 0.0)`
  (`field.hxx`) floors a field's *own already-FCI-interpolated parallel
  slices* directly (`result.ydown(i)[d] < f -> f`) -- it does not
  re-interpolate an already-floored centre field, and interpolation does
  not commute with flooring/multiplication in general. Confirmed by
  instrumenting `evolve_density.cxx`/`evolve_momentum.cxx` at the worst
  grid point: the *raw* FCI-interpolated `N.ydown()` was `-1.012...` (an
  ordinary Hermite-spline undershoot near low density, nothing pathological),
  clipped to exactly `0.0` by `floor()`, then propagated through `NV =
  AA*N*V`'s parallel-slice product (BOUT-dev's `Field3D operator*`
  computes `result.ydown(i) = lhs.ydown(i) * rhs.ydown(i)` whenever both
  operands have slices) to give `NV.ydown()` *exactly* `0.0` -- which the
  previous implementation (FCI-interpolating the raw solver NV directly)
  did not reproduce. Fixed by reconstructing `jpar`'s parallel slices the
  same way hermes-3 does: `floor(interpolate(N), 0.0) * interpolate(V)`
  per species, rather than `interpolate(N*V)` directly. `ddt(Vort)` now
  matches at ~1.4e-17 absolute / ~1.7e-11 relative (0 of 29133 masked
  points exceeding 1e-10 relative) -- genuine machine precision. All four
  tolerances in `test_vorticity_curved_vs_hermes3.py` tightened to
  1e-12/1e-13 accordingly (from the earlier 1e-7/1e-8, which had been
  masking this ~1e-6 residual).

  Both wrong-then-right diagnoses above share a lesson worth remembering:
  a discrepancy that looks like a **cross-component ordering** issue (data
  "computed but not read") is more likely, in this codebase's real
  component set, to be a **parallel-slice reconstruction** issue --
  hermes-3 frequently rebuilds a state field as an arithmetic expression
  of *other* already-communicated fields (`NV = AA*N*V`, `Sp`'s pressure
  terms, etc.), and BOUT-dev's Field3D arithmetic operators only propagate
  parallel slices when *every* operand already has them, computed
  elementwise per-slice -- which does not commute with flooring or with
  interpolating the reconstructed field directly. Check
  `component_scheduler.cxx`'s actual two-pass order with a call-counter
  probe before assuming an ordering bug; check whether a state field is a
  raw solver variable vs. a `transform()`-reconstructed expression before
  assuming a formula bug.

- **2026-07-06 (target recycling)**: per user direction, ported
  `recycling_fci.cxx`'s target-recycling branch only -- see the Neutrals
  table above for why the `sol_recycle`/`pfr_recycle`/`neutral_pump`
  branches are out of scope (dead code in the real C++; also unused by any
  real FCI/stellarator example). `physics/recycling.py::
  target_recycling_source` directly reuses `_apply_sheath_boundary`'s
  `ion_boundary_values` output (`Nlim_up/down_bndry`, `V_up/down_bndry`)
  as the sheath-consistent "next" density/velocity recycling needs at each
  ion's own parallel-boundary points -- confirmed from source that this is
  exactly what real hermes-3 does too (`sheath_boundary_parallel.cxx`
  calls `setBoundary(species["density"/"velocity"], ...)`, and
  `recycling_fci.cxx` runs after it in the same `rhs()` call's `transform()`
  pass, reading those same values back via `pnt.ynext()`). Wired into
  `physics/rhs.py` via `SpeciesConfig.recycle_multiplier`/
  `recycle_energy_eV` (set on the ion) + `config.include_target_recycling`,
  applied to every (neutral, ion) pair with matching AA (same convention
  as ionisation/recombination/charge_exchange). Validated exactly
  (`~0.0`) against hermes-3's own `S{to}_target_recycle`/
  `E{to}_target_recycle` diagnostic channels on a new run extending
  `sheath_boundary_parallel_ny32_v2` with a third, `disable_ddt`-pinned
  neutral species (`tests/validation_runs/recycling_target_ny32`), plus a
  combined check that adding recycling doesn't disturb the already-exact
  sheath momentum equation. Deliberately does not compare hermes-3's own
  `ddt(Nh)`/`ddt(Ph)` -- confirmed from source
  (`evolve_density.cxx`/`evolve_pressure.cxx`) that a `disable_ddt`
  species has its `ddt()` forced to exactly `0.0` *after* the real physics
  computation, so the dump reflects a solver-level override, not the
  actual recycling-inclusive derivative bsting_rf (no `disable_ddt`
  concept) correctly returns -- the per-channel diagnostic comparison is
  unaffected by this and is the primary validation.

- **2026-07-06 (sheath_boundary_parallel_ny32_v2's non-boundary floor
  explained, not fixable)**: per user direction, root-caused the last
  open item from `PRECISION_AUDIT.md`: `2.75e-8` at non-boundary points
  (the sheath BC formula itself is exact, `~5.3e-23`). An initial
  instrumentation attempt (dumping `EvolveMomentum`'s own
  `V`/`NV`/`NV_solver` members) wrongly concluded hermes-3's real
  `V.yup()` is built from a pre-reconstruction `NV_solver` that's `0.0`
  for h+ — this was a bug in the debugging itself (unnamespaced debug
  keys in `outputVars()` let the electron species instance overwrite h+'s
  values in the shared `Options state` tree). After fixing the
  instrumentation to be species-namespaced, h+'s own `NV_solver` and
  reconstructed `NV` agreed exactly at that point, disproving the
  original claim. Re-testing directly against the user's question ("is
  the problem that you don't have access to the correct thing to pass
  into your function?") found the real explanation: hermes-3's own
  dumped `V.yup()` was identical to `V` at *every* point sampled along a
  y-column, even on this straight/untwisted slab grid where the correct
  `yup()` value is `V` shifted to `y+1` (bsting_rf's own `yup(V)`
  correctly reproduces that shift bit-for-bit at every point checked).
  So whatever parallel-slice cache `V.yup()` reads from at
  `outputVars()`-time has already reverted to BOUT++'s `Field3D` trivial
  self-fallback — it simply isn't the value `Div_par_fvv` used inside
  `finally()`. Confirmed: not a formula disagreement, but no access to
  the correct intermediate value from a single dumped snapshot — **not
  further diagnosable this way, and not a bsting_rf-fixable
  discrepancy**. A separate fix attempt (interpolating `NV`/`Nlim`
  separately before dividing, matching the `ion_viscosity` fix below) had
  zero effect on this residual and regressed `x_boundary_conditions_curved`
  (`~1e-13` → `~5.8e-8`), so it was reverted — see `evolve_momentum.py`'s
  own note and `PRECISION_AUDIT.md` category 5.

- **2026-07-06 (ion/electron viscosity's curved-grid residual root-caused
  and fixed)**: per user direction, found and fixed a third precision
  bug, surfaced only after the two below it were fixed:
  `viscosity_curved`'s `h+_momentum` residual (`2.27e-10`). Root cause:
  BOUT-dev's `Field3D::operator/`/`operator*` propagate parallel slices as
  `(a/b).yup() = a.yup() / b.yup()` (dividing/multiplying the operands'
  *separately interpolated* slices), not by interpolating the combined
  quotient/product field — but `ion_viscosity.py`/`electron_viscosity.py`
  were doing the latter (`k = eta/Bxy`, `f = sqrt(Bxy)*V`, interpolated as
  single combined fields). FCI interpolation doesn't commute with
  division/multiplication on a curved grid, so this is a real, if small,
  formula mismatch. Found via direct hermes-3 instrumentation (dumping
  `eta`/`tau`/`div_Pi_cipar` plus the operator's own geometry inputs),
  which proved `eta`/`tau`/geometry all bit-identical, isolating the bug
  to the interpolation step itself. Fixed by adding
  `k_up`/`k_down`/`f_up`/`f_down` override parameters to
  `operators/finite_volume.py::div_par_k_grad_par_mod` and computing them
  as separately-interpolated factors in both viscosity modules — see
  `PRECISION_AUDIT.md` category 8. Result: genuine machine precision
  (`~1e-18`–`1e-21`, down from `2.27e-10`); `test_viscosity_vs_hermes3.py`
  tolerances tightened from `5e-10` to `1e-11`.

- **2026-07-06 (curved-grid ~1e-9 floor root-caused and fixed)**: per user
  direction, found and fixed the root cause of the pervasive ~1e-9 `ddt()`
  floor seen across every real curved-grid validation run (previously
  tracked as an open item in `PRECISION_AUDIT.md`). `hermes-3.cxx`
  explicitly reapplies `coord->Bxy.applyBoundary("neumann_o2")` to `Bxy`'s
  x guard cells every run, but bsting_rf was trusting the grid file's own
  (Zoidberg-written) `Bxy` guard cells unconditionally — confirmed these
  differ by up to `0.046` (not a rounding-level difference) on the real
  curved grid. Since `Bxy`'s x guard cells feed `cellarea_yup/ydown` (via
  `By_cell_yhigh/ylow`, which uses `Bxy.yup()/ydown()`), every flux
  computation whose FCI stencil reached an x guard cell silently used a
  wrong cell-face area. Found by, with explicit user sign-off, temporarily
  instrumenting hermes-3's C++ (`evolve_density.cxx`/`evolve_momentum.cxx`)
  to dump `N.yup()`/`ydown()`/`V.yup()`/`ydown()` directly and compare
  against bsting_rf's own computation on identical input — this proved
  `N`/`V`'s interpolation matches to `6.7e-16` even at guard-touching
  points, isolating the bug to `Bxy` specifically once N/V were cleared.
  hermes-3/BOUT-dev sources were restored to their original state
  (`git diff` clean) and recompiled afterward — see
  `PRECISION_AUDIT.md`'s category 1 for the full investigation, including
  eight other hypotheses individually re-derived from source and ruled out
  first. **Fix**: `grid/geometry.py::_bxy_with_x_boundary` reapplies
  `neumann_o2(0.0)` to `Bxy` (gated to `mxg == 2`, this project's only real
  guard width). **Result**: every affected curved-grid run now matches
  hermes-3 to genuine machine precision (`2.9e-17`–`2.6e-13`, down from the
  `4.3e-13`–`1.8e-9` floor) — tolerances tightened from `1e-8` to `1e-11`
  in `test_thermal_force_vs_hermes3.py`, `test_boundary_x_vs_hermes3.py`,
  `test_rhs_vs_hermes3_curved_grid.py` accordingly.
  Also found and fixed, along the way, a genuine (if numerically inert on
  every grid checked so far) off-by-one in `fci/transform.py`'s upper
  x-boundary clamp (`corner >= hi` should be `corner >= xend`, one cell
  lower, matching BOUT-dev's own `hermite_spline_xz.cxx` check exactly).

- **2026-07-06 (atomic/molecular physics: hydrogen ionisation,
  recombination, charge exchange)**: per user direction, ported the core
  hydrogen atomic-reaction physics: `physics/amjuel_reaction.py` (shared
  double log-polynomial rate-fit evaluation + electron-driven reaction
  bookkeeping, `AmjuelReaction::{evaluate,electron_reaction}`),
  `physics/amjuel_hyd_ionisation.py`, `physics/amjuel_hyd_recombination.py`
  (both thin wrappers over the shared machinery plus their own AMJUEL
  coefficient tables), and `physics/hydrogen_charge_exchange.py`
  (same-isotope case only — a genuinely separate, non-electron-driven rate
  law). Wired into `physics/rhs.py` via `config.include_{ionisation,
  recombination,charge_exchange}`, applied to every `(neutral, ion)`
  `SpeciesConfig` pair with matching `AA`. None of these components are
  used by any real FCI/stellarator example in hermes-3 — ported anyway per
  the project's "include all the same physics" scope.

  Followed an explicit user methodology directive: validate each
  component's individual output channels separately against hermes-3's own
  per-channel diagnostics (every one of these components already exposes
  `S`/`F`/`E`/`R`- or `F`/`E`/`K`-style diagnostics precisely because
  hermes-3 itself decomposes them this way) *before* checking the full
  assembled `ddt()`, so a bug in one channel or in the pre-existing
  evolve_* baseline precision floor can't be conflated with a bug
  elsewhere. This caught a real methodological trap during development,
  not a port bug: the first charge-exchange test config gave "h" the same
  profile shape as "h+" just rescaled by a constant, making their
  velocities and temperatures nearly degenerate — this made the momentum/
  energy transfer channels (which depend on the *difference* between the
  two species) spuriously validate near-zero (~1e-22, pure floating noise)
  against an equally near-zero hermes-3 reference, while the rate-
  coefficient channel (depends on the *sum*) validated fine regardless,
  masking that the difference-dependent channels weren't actually being
  tested at all. Fixed by using genuinely independent profile shapes.
  Final precision: every isolated channel ~1.5e-8 relative; the full
  combined `ddt(N)/ddt(NV)/ddt(P)` for h/h+/e together matches the same
  pre-existing baseline floor seen throughout this grid's other validation
  runs (`tests/validation_runs/atomic_reactions_curved`).

- **2026-07-06 (Braginskii viscosity)**: per user direction,
  `physics/electron_viscosity.py` and `physics/ion_viscosity.py` ported
  (parallel-only scope — see the Collisions & viscosity table above for
  what's excluded and why) and wired into `physics/rhs.py` via
  `config.include_{electron,ion}_viscosity`. Required first completing a
  real gap: `_apply_collisions` computed each collision pair's frequency
  but never accumulated it into a per-species `collision_frequency` (both
  viscosity components need `tau = 1/collision_frequency`) — added
  self-collision terms (e-e, ion-ion, neutral-neutral, previously entirely
  absent) and wired up `collide()`'s already-computed but previously
  discarded `nu2_contribution` (the asymmetric `m_a n_a nu_ab = m_b n_b
  nu_ba` cross-pair term) for every pair type. Validated together on the
  real curved `fci-example-1` grid
  (`tests/validation_runs/viscosity_curved`): momentum (what viscosity
  contributes to) matches to ~1.6e-11–7.8e-9, density/pressure to ~1e-9.

- **2026-07-06 (parallel-metric root cause fixed)**: per user direction,
  root-caused the ~6e-6/1.2e-6 `ddt(P)` residual left open by the
  thermal_force entry below. Isolated it (via a `p_div_v=false` hermes-3
  run, whose alternate formula avoids the single-argument `Div_par(V)`
  entirely and matched to ~3e-9/7e-10) to
  `operators/parallel.py::div_par_single`: it computed `g_22`/`J` *at the
  field-line landing point* by FCI-interpolating the base-plane `g_22`/`J`
  fields, but real hermes-3 never does this — confirmed from BOUT-dev's
  `fci.cxx::load_parallel_metric_components`, whose own comment states
  parallel metric slices "must NOT be calculated by interpolation ...
  Instead, these yup/ydown fields are calculated by mapping coordinate
  points, and calculating metrics on the mapped points" — i.e. read
  directly from the grid file's own `forward_`/`backward_
  {g11,g13,g22,g33,g_11,g_13,g_22,g_33}` fields (the metric Zoidberg itself
  computed at the landing point), not interpolated from the base plane.
  On a shear-free straight slab `g_22` barely varies along `y`, so the two
  methods coincidentally agreed; on a real curved grid they diverge
  measurably. Fixed: `grid/gridfile.py::load_parallel_metric_fields` reads
  the forward/backward metric fields (all-or-nothing); `grid/geometry.py`
  exposes them as `Geometry.g_22_up/down`/`J_up/down`; `evolve_pressure.py`
  and `finite_volume.py::build_fv_geometry` now prefer these over
  FCI-interpolating the base-plane fields themselves, falling back to that
  interpolation only when a grid file lacks the forward/backward metric
  (see `tests/validation_runs/evolve_pressure_divpar_v_isolation_curved`).
  Result: pressure now matches to machine precision (~1.8e-9/~4.3e-10) on
  every affected curved-grid run; tolerances tightened from 1e-5 to 1e-8
  throughout. (Also fixed an unrelated segfault surfaced while adding this:
  `grid/gridfile.py::load_raw_grid` was opening 2-3 concurrent nested
  `xr.open_dataset` handles onto the same file; now sequential.)
  **Follow-up same day**: trusting the forward/backward metric
  unconditionally regressed several straight-slab parity tests (this
  project's own synthetic MMS test grids, generated via
  `scripts/gen_test_grid.py`'s Zoidberg wrapper, not zoidberg-w7x, turn out
  to carry `forward_g_11`/etc. values that don't reproduce previously
  machine-precision results when trusted — one grid's `forward_g_11` is
  *exactly* 4x its own base `g_11` everywhere, clean but wrong; another's
  is off by ~44x with no clean pattern; root cause in that grid-generation
  path not pinned down). Rather than a fragile numeric tolerance on the
  metric values, `load_parallel_metric_fields` now gates on a physically
  meaningful property instead: every straight-slab grid checked has
  `g_13 == 0` exactly (purely orthogonal, no real shear for a landing-point
  metric to meaningfully differ over), while the one real curved grid
  checked has `g_13` nonzero everywhere — only trust the forward/backward
  metric when the grid is genuinely non-orthogonal. Also applied the same
  `g_22_up`/`J_up` fix to `physics/vorticity.py::parallel_current_vort_source`,
  which had the identical pattern. All 54 tests pass with this refinement.

- **2026-07-06 (thermal_force + core fluid equations investigated)**: per
  user direction, investigated every remaining "not investigated" row in
  the Core fluid equations category and ported `thermal_force.cxx`.
  `physics/thermal_force.py` implements both pieces (electron-ion:
  `0.71 Z^2 n Grad_par(Te)`; ion-ion: Stangeby's light/heavy trace-impurity
  coefficient, `AA<4`/`AA>10`), wired into `physics/rhs.py` via
  `config.include_thermal_force`. Validated on the real curved
  `fci-example-1` grid using a fake AA=12/Z=6 "carbon" species (not
  otherwise used anywhere in this project) specifically to exercise the
  ion-ion branch alongside h+/e's electron-ion branch in the same run
  (`tests/validation_runs/thermal_force_curved`) — momentum (the field
  thermal_force actually contributes to) matches to ~1e-9–1e-12 for all
  three species. `evolve_energy.cxx`, `evolve_tracedensity.cxx`,
  `full_velocity.cxx`, `isothermal.cxx` investigated and deprioritized (⏸️)
  — none used by any real FCI/stellarator example; `full_velocity.cxx` is
  structurally incompatible with FCI (compiled out under
  `BOUT_USE_METRIC_3D`, which every real FCI mesh needs for its 3D metric).
  **Correction to `rhs_combined_fci_example_1_curved`'s metadata**: its
  "remaining_residual" note wrongly attributed a ~6e-6/1.2e-6 pressure
  residual to collisions' transcendental-function evaluation differences —
  `thermal_force_curved` (no collisions component at all) shows the
  identical residual, so that explanation is wrong and retracted; the real
  cause is somewhere in `evolve_pressure`'s `p_div_v`/`Div_par(V)`
  work-done term on this specific curved grid (not yet further
  root-caused; non-uniform `dy` was ruled out). Harmless — well within
  tolerance, doesn't affect momentum/density.

- **2026-07-06 (x-direction boundary conditions)**: per user direction,
  ported the gap found earlier the same day (see the validation-methodology
  entry below): `physics/boundary_x.py` implements `BoundaryDirichlet`/
  `BoundaryNeumann`'s `CELL_CENTRE` formulas from BOUT-dev's
  `boundary_standard.cxx` (transcribed directly, not re-derived), wired
  into `physics/rhs.py::build_rhs` via new `SpeciesConfig.{density,
  momentum,pressure}_bc` fields (each `(inner, outer)` or `None` to leave
  that field's x guard cells untouched — every existing test defaults to
  `None`, so this is fully additive, no regressions). Applied once per
  `rhs()` call before any component reads N/NV/P, matching where BOUT++'s
  own `Solver` sets these on its state fields (before the physics model
  ever runs), not inside `evolve_density`/etc. themselves. Validated two
  ways on the real curved `fci-example-1` grid, using the actual
  `transport-emc3` boundary choice (`dirichlet_o2(1.0)` core /
  `neumann` all) rather than the earlier `neumann`-everywhere workaround:
  (1) `apply_x_boundary`'s guard-cell output matches hermes-3's own dumped
  guard cells to ~2e-16 (float64 machine precision), and (2) the full
  `build_rhs` pipeline matches hermes-3's real `ddt()` to ~1e-6–1e-9 using
  the *full* interior mask (previously needed one extra excluded layer near
  the x edge as a workaround). Scope: only `dirichlet`/`dirichlet_o2` and
  `neumann`/`neumann_o2`/`neumann_O2` — confirmed the only two boundary
  operators any real FCI/stellarator example uses; both pairs are literal
  synonyms for the same two classes in hermes-3's own
  `boundary_factory.cxx`. Only `mxg == 2` implemented (this project's only
  guard width so far).

- **2026-07-06 (validation methodology overhaul)**: User correctly rejected
  the earlier "chord-approximated g_22" and "geometry-precision floor"
  explanations for every non-machine-precision parity result — investigated
  each from scratch instead of assuming the prior write-up was right. Two
  real, previously-misdiagnosed bugs found and fixed:
  1. **`physics/rhs.py::_finally_pass`**: whenever a run has no
     `sound_speed` component, hermes-3's `evolve_{density,momentum,
     pressure}.cxx` all fall back to a **per-species** `fastest_wave =
     sqrt(T / AA)` (own temperature/mass), not zero. bsting_rf was passing
     `wave_speed=0` in that case, silently dropping `Div_par_fvv`/
     `Div_par_mod`'s numerical-dissipation term. This — not geometry — was
     the entire source of `evolve_momentum_ny16`'s long-standing ~5.2e-6
     residual; fixed, now 4.0e-13 (machine precision). Every other
     no-sound-speed parity test tightened to ~1e-9 accordingly
     (`test_rhs_vs_hermes3.py`, `test_exb_drift_vs_hermes3.py`,
     `test_collisions_neutral_vs_hermes3.py`, `test_vorticity_vs_hermes3.py`).
  2. **`tests/parity/test_evolve_density_vs_hermes3.py`**: this test read
     hermes-3's own `SNh+` diagnostic as the density source, but `SNh+` is
     *exactly zero* in that dump (only populated when `tracking` is
     enabled) — exactly the same pitfall `SNVh+` already had in the
     momentum MMS test, just never revisited here. The test was silently
     comparing against a run missing its entire manufactured source term.
     Found by decomposing the ~2.24e-5 residual: it was *exactly*
     `-2.2847e-5 * cos(y_cell)` at every point — the literal, un-added
     `[Nh+] source` term from the BOUT.inp, not a numerical-precision
     effect at all. Fixed the same way as momentum's MMS source (evaluate
     the literal formula at cell-centre y); now 1.7e-13.

  Also acted on the user's second directive — stop validating exclusively
  on flat/orthogonal straight-slab MMS grids — by running `build_rhs`
  end-to-end against hermes-3's own `tests/integrated/fci-example-1`
  (zoidberg-w7x `W7-X_smooth.nc`, real curved geometry, nonzero `g13`) for
  the first time (`rhs_combined_fci_example_1_curved`). This surfaced one
  more real, previously-invisible port bug and one real coverage gap:
  3. **`fci/transform.py::_corner_and_fraction`**: the x-domain-boundary
     flag was computed from the *floored* corner index
     (`floor(t_prime) >= hi`) rather than the raw `t_prime` value, unlike
     hermes-3's own `fci.cxx` (`xt_prime[i] < xstart or xt_prime[i] >
     xend`, checked on the unfloored value). Every straight-slab grid used
     until now never had a field line leave the domain in x at all, so
     this was invisible; on the curved grid, ~5% of interior points were
     wrongly treated as ordinary FCI-interpolation points instead of real
     sheath/wall boundary crossings. Fixed.
  4. **New gap found, not yet ported**: x-direction (radial/plasma-edge)
     boundary conditions on evolved fields — see the new row in the
     Boundary conditions table. On a real curved grid, FCI's stencil for
     interior points can reach into x guard cells (field lines shear
     across x); with BOUT++'s `dirichlet(0)` default there, N=0 in a guard
     cell propagated NaN/huge values into interior `ddt()` through that
     stencil (an initial, alarming ~40-unit-scale mismatch that turned out
     to be this, not a physics bug). Worked around for validation purposes
     with `bndry_all = neumann` (matching `transport-emc3`'s own real
     config); the underlying feature itself remains unported.

  With both real fixes applied and boundary conditions set sensibly,
  `build_rhs` (density/momentum/pressure + collisions +
  sheath_boundary_parallel + electron_force_balance) matches hermes-3 on
  this real non-orthogonal grid to ~1e-6–1e-9
  (`tests/validation_runs/rhs_combined_fci_example_1_curved/metadata.json`)
  — also newly confirming the metric-trust policy (below) gives the exact
  same answer as hermes-3's own `calcCovariant()` fallback on a real grid,
  not just synthetic ones. Every future validation run should prefer a
  non-orthogonal grid over a straight slab where practical; straight slabs
  remain useful for isolating single terms (e.g. turning off curvature
  cross-terms deliberately) but must not be the *only* evidence for a
  component's correctness.

- **2026-07-06 (later)**: `grid/geometry.py::build_geometry` now trusts a
  grid file's own metric tensor (`g11/g13/g22/g33/g_11/g_13/g_22/g_33`)
  directly whenever all eight are present (`grid/gridfile.py::
  load_grid_metric_fields`), falling back to the from-scratch R/Z-embedding
  recomputation only when they're not — matching how `Bxy`/`dagp_fv_*` are
  already trusted. Applies automatically everywhere (`RawGrid` carries the
  loaded metric; no call-site changes needed). **Correction to an earlier
  claim**: on every grid this project's test suite actually uses (straight
  slabs), the self-computed metric turned out to already be bit-identical
  to Zoidberg's own — confirmed by direct diffing, not assumed — so this
  change measurably improves *nothing* in the existing validated precision
  numbers; the earlier explanation attributing evolve_momentum's ~5e-6
  floor to chord-approximated `g_22` was wrong. (**Further correction,
  same day**: the follow-up guess in this same entry — that the floor came
  from the MMS test's hand-derived analytic source formula — was *also*
  wrong; the real cause, found by actually testing it rather than guessing
  again, was the missing per-species `fastest_wave` fallback documented in
  the entry above this one.) The real justification for this metric-trust
  change: on a genuine curved production grid (`helios_test_4`), the
  self-computed metric disagreed with Zoidberg's own by up to ~4% in
  `g_22` and >100% in `g_11` — a real, substantial liability invisible on
  flat test grids. (Later cross-checked directly on `fci-example-1`'s real
  W7-X grid too: file-trusted and calcCovariant-inverted values agree to
  ~1e-13 relative there as well.)
- **2026-07-06**: vorticity's own `ddt(Vort)` equation ported and validated
  (diamagnetic bracket term + species energy_source correction, ExB
  advection of Vort, parallel current); ExB drift upgraded from
  prescribed-Phi-only to self-consistent. `polarisation_drift.cxx`,
  `relax_potential.cxx`, `electromagnetic.cxx` remain to investigate.
- **2026-07-05**: initial inventory created; collisions' neutral branches
  (electron-neutral/ion-neutral/neutral-neutral) completed; Laplacian
  invert (`operators/laplacian.py`) implemented and validated, unblocking
  vorticity work.
