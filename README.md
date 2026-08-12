# bsting-lite

A JAX port of [hermes-3](https://github.com/boutproject/hermes-3)'s FCI/stellarator
plasma physics for single-GPU (or CPU) execution. It reads the same `BOUT.inp` +
grid-file format hermes-3 itself uses and produces the same `BOUT.dmp.0.nc`
output format, readable with `xhermes`.

## Install

Requires Python >= 3.10.

```bash
pip install -e .
```

This installs the runtime dependencies (`jax`, `diffrax`, `equinox`, `netCDF4`,
`xarray`, `h5netcdf`, `numpy`) and the `bsting-lite` console script.

By default JAX runs on CPU. For GPU execution, install the CUDA build instead:

```bash
pip install "jax[cuda12]"
```

Then confirm a GPU is visible:

```bash
python3 -c "import jax; print(jax.devices())"
```

To also run the test suite, install the dev extra:

```bash
pip install -e ".[dev]"
```

## Running the test suite

```bash
pytest tests/unit
```

This is the fully self-contained suite — no external data, always green.

```bash
pytest tests/parity
```

`tests/parity/` validates ported physics against archived reference output
from the real, compiled hermes-3 binary. Most of that reference data lives
under `tests/validation_runs/`, which is not checked into version control
(large one-off run archives) — without it, most parity tests report
`skipped` rather than failing outright, though a few will error with a
`FileNotFoundError` instead of skipping cleanly. `tests/hermes3_examples/`
(smaller, self-contained reference cases) *is* checked in, so parity tests
that only depend on it will run and pass without any extra setup.

Both suites run on CPU by default. `jax_enable_x64` is on by default (see
`bsting_lite/__init__.py`); set `BSTING_LITE_X64=0` to disable it if needed.

## Running bsting-lite

```bash
python -m bsting_lite.cli.run -d <run_directory>
```

or, equivalently, via the installed console script:

```bash
bsting-lite -d <run_directory>
```

`<run_directory>/BOUT.inp` is the same file you'd hand to hermes-3 itself:
`[mesh] file = ...` points at the grid (netCDF), `[hermes] components = ...`
selects the physics, and `nout`/`timestep` at the top level set the run
length. Output is written to `<run_directory>/BOUT.dmp.0.nc`, openable with
`xhermes.open("<run_directory>")`.

Trailing `key=value` arguments override `nout`/`timestep` (and a few other
settings — see `bsting_lite/cli/run.py`'s `_RECOGNIZED_OVERRIDES`) from the
command line:

```bash
bsting-lite -d <run_directory> nout=5 timestep=0.01
```

### Try it

`tests/hermes3_examples/transport-emc3/` is a complete, self-contained
example (`BOUT.inp` + grid file already included) — a real production-scale
stellarator (W7-X) grid with a wide physics combo, not a toy problem, so the
first call includes a real JIT compile and Laplacian solve. Expect this to
take a few minutes on CPU (much faster on GPU):

```bash
cp -r tests/hermes3_examples/transport-emc3 /tmp/bsting-demo
bsting-lite -d /tmp/bsting-demo nout=1
```

### Resuming a run

```bash
bsting-lite -d <run_directory> nout=5 restart=true
```

resumes from that directory's own existing `BOUT.dmp.0.nc` rather than
re-evaluating `BOUT.inp`'s initial conditions. `nout` on a restart means
"how many more outputs to write from here."
