# Parity testing pipeline

Per-function/per-component validation against the real, compiled hermes-3
binary -- checked *as each piece is built*, not deferred to a full
end-to-end simulation comparison (which would almost certainly disagree, at
which point isolating *which* ported function is wrong is much harder).

## Pattern

1. **Pick (or make) a hermes-3 test case that isolates the thing being
   validated.** hermes-3's own `tests/integrated/*-fci/` directory already
   has several MMS (manufactured-solution) cases named after the exact
   component they isolate -- e.g. `1D-density-fci` fixes pressure and
   momentum (`disable_ddt = true`) and evolves only density, `1D-sheathtest-fci`
   isolates the sheath boundary, etc. Check there before writing a new
   config from scratch.
2. **Run the real hermes-3 binary** (`/home/mc9352/hermes-3/build/hermes-3`,
   already compiled) on that case at a small resolution, via `srun` (the
   login node's `mpirun`/hydra bootstrap doesn't work directly -- use
   `srun -n1 -p serial --time=00:03:00 <binary> -d <datadir>`). Use a small
   `nout` (1-2 steps) -- we only need the first RHS evaluation, not a full
   run. Archive the run under `tests/validation_runs/<name>/` per that
   directory's README (grid file, BOUT.inp, dump, all copied in).
3. **Load the same grid file through bsting_rf's own pipeline**
   (`grid.gridfile.load_raw_grid` + `grid.geometry.build_geometry` +
   `fci.transform.build_fci_transform`) -- same grid, independently computed
   geometry.
4. **Load hermes-3's own field values at t=0** from the dump
   (`io.hermes3_dump.get_field`) for whatever the ported function needs as
   input (e.g. density, velocity, source) -- use hermes-3's *actual computed
   values*, not a hand-derived analytic profile, so there's no risk of
   subtly mismatching its initial condition.
5. **Run the bsting_rf function on those same values**, compare against
   hermes-3's own `ddt(...)` (or whatever intermediate output is relevant)
   at t=0 from the dump.
6. **Restrict the comparison to points where both sides agree on what
   "correct" means.** Guard cells and unported boundary treatment
   (sheath BC etc.) will genuinely disagree until those pieces are ported
   too -- don't compare there yet; note it in the test so the gap is
   tracked, not silently masked.

## Why t=0 (first RHS evaluation) rather than a multi-step trajectory

Comparing the very first RHS evaluation isolates "is the ported physics
right" from "does the time integrator match CVODE closely enough" -- two
different concerns that are much easier to debug separately. Multi-step
trajectory agreement is a *later*, looser check (expected to diverge
somewhat even with fully correct physics, since diffrax's Kvaerno5 and
CVODE's BDF take different steps) -- see the plan's Validation strategy
section.
