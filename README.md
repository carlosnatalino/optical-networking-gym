# Optical Networking Gym
An Open-Source Toolkit for Benchmarking Resource Assignment Problems in Optical Networks

## Installation

Python 3.11 to 3.15 is supported. CI runs the build, the lint and type checks
and the test suite on each of these versions, on Linux. On Python 3.15 the
optional dependency groups need the HDF5 library to be installed first, see
[below](#python-315-and-the-hdf5-library).

We recommend [uv](https://docs.astral.sh/uv/) for environment management:

```bash
uv venv --python 3.13 .venv
source .venv/bin/activate
uv pip install -e ".[dev]"
```

Build the Cython extensions in place and run the tests in one command:

```bash
DEBUG=1 python setup.py build_ext --inplace && coverage run -m pytest && coverage report
```

Alternatively, using Python's built-in *venv* module and pip:

```bash
python -m venv .venv
source .venv/bin/activate
pip install -e .
```

### Optional dependency groups

- `dev`: test and quality tooling (`pytest`, `coverage`, `mypy`, `ruff`, `Cython`, `setuptools`).
- `research`: plotting and notebook tooling (`matplotlib`, `jupyterlab`, `pandas`).

Both groups also install `xarray`, `h5netcdf` and `h5py`, which the netCDF QoT
dataset example (`examples/JOCN_Benchmark_2024/generate_dataset.py`) and its
tests use.

Install both with:

```bash
uv pip install -e ".[dev,research]"
```

### Python 3.15 and the HDF5 library

`h5py` does not publish wheels for Python 3.15 yet
([h5py/h5py#2993](https://github.com/h5py/h5py/issues/2993)). On Python 3.15,
installing the `dev` or `research` group therefore builds `h5py` from source,
which needs the HDF5 library and its headers on the machine before the install
command runs:

- Debian/Ubuntu: `sudo apt-get install libhdf5-dev` (this is what the Python
  3.15 CI job does).
- macOS: the Homebrew formula `hdf5` should work, because the `h5py` build
  looks for the library under the Homebrew prefix, but this is untested.

Without it the install stops with `Unable to load dependency HDF5`. The package
itself and its runtime dependencies (`gymnasium`, `networkx`, `numpy`) need
nothing extra on Python 3.15, and on Python 3.11 to 3.14 both groups install
from wheels. This section can go once `h5py` ships Python 3.15 wheels.

## Quickstart

```bash
python examples/quickstart/basic_first_fit.py
```

See `examples/INVENTORY.md` for the full list of examples, and `DEVELOPMENT.md`
for the development workflow (build, tests, lint, type check).

## Memory use

The request-analysis cache is bounded by `ScenarioConfig.request_buffer_limit`
(default `8` analyses, least recently used evicted first; `-1` is unlimited, as
in 0.3.0 and earlier, and `0` disables it). An analysis takes about 0.2–0.3 MB
on nobel-eu with 320 slots and the cache is never hit in a plain step loop, so
an unbounded cache grew by that much at every arrival. Results do not depend on
the limit. The opt-in `capture_traffic_table` and `capture_step_trace` buffers
stay unbounded and grow with every arrival. See
[docs/docs/get_started.md](docs/docs/get_started.md#9-memory-use-of-long-simulations).

Loops that do not build the observation (e.g. a heuristic that reads the
valid start slots and evaluates the QoT itself) can set
`analysis_detail="resources"` with `enable_observation=False`: the request
analysis then skips the fragmentation, link and route metrics, which cuts
the step time by about 40% on nobel-eu with the same decisions. See
[docs/docs/get_started.md](docs/docs/get_started.md#10-faster-loops-without-observation).

## Physical layer

The QoT engine supports a heterogeneous physical layer (per-span fibre loss,
amplifier NF, lumped losses and gain ripple) and runtime updates of the span
parameters during a simulation, e.g. to model network aging
(`env.update_spans([SpanUpdate(link_id, span_index, attenuation_db_per_km=...,
noise_figure_db=...)])`), keeping the traffic state. See
[docs/docs/physical_layer.md](docs/docs/physical_layer.md) and
`examples/heuristics/network_aging.py`.

## Development

See [DEVELOPMENT.md](DEVELOPMENT.md).

We recommend the use of VSCode with the extension `ktnrg45.vscode-cython` to enable code completion and highlighting in `.pyx` (Cython) files.

# Contributing

Contributions from the community are welcome.
To start the process, open an issue in GitHub.
Then, we can discuss the functionality, and if the feature you are interested in is of the interest of the maintainers.
After that, we can accept pull requests.

# Maintainers

- Carlos Natalino <carlos.natalino@chalmers.se>
