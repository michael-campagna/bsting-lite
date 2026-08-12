# bsting-lite

A JAX port of BSTING ([hermes-3](https://github.com/boutproject/hermes-3) fci branch) for single-GPU execution. It reads the same `BOUT.inp` +
grid-file format as hermes-3, and produces output files in the same format as hermes-3.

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
You should see something like '[CudaDevice(id=0)]'. If it mentions something to do with CPUs,
you may have to troubleshoot.

To also run the test suite, install the dev extra:

```bash
pip install -e ".[dev]"
```

## Running the test suite

```bash
pytest tests/unit
```

This test suite is self-contained. It runs on CPU by default. `jax_enable_x64` is on by default (see
`bsting_lite/__init__.py`); set `BSTING_LITE_X64=0` to disable it if needed.

## Running bsting-lite

```bash
python -m bsting_lite.cli.run -d <run_directory>
```

or, equivalently, via the installed console script:

```bash
bsting-lite -d <run_directory>
```

`<run_directory>/BOUT.inp` is the same file you'd hand to hermes-3:
`[mesh] file = ...` points at the grid (netCDF), `[hermes] components = ...`
selects the physics, and `nout`/`timestep` at the top level set the run
length. Output is written to `<run_directory>/BOUT.dmp.0.nc`, openable with
`xhermes.open("<run_directory>")`. See the hermes-3 documentation (add link!) for more information.

Trailing `key=value` arguments override `nout`/`timestep` (and a few other
settings — see `bsting_lite/cli/run.py`'s `_RECOGNIZED_OVERRIDES`) from the
command line:

```bash
bsting-lite -d <run_directory> nout=5 timestep=0.01
```

### Example

`tests/hermes3_examples/transport-emc3/` is a self-contained
example (`BOUT.inp` + grid file already included). It runs bsting-lite on a sample
W7-X grid with many physics components enabled.

```bash
cp -r tests/hermes3_examples/transport-emc3 /tmp/bsting-demo
bsting-lite -d /tmp/bsting-demo nout=1
```

### Resuming a run

```bash
bsting-lite -d <run_directory> nout=5 restart=true
```

resumes from that directory's own existing `BOUT.dmp.0.nc` rather than
re-evaluating `BOUT.inp`'s initial conditions. `nout` on a restart
is the number of additional outputs.
