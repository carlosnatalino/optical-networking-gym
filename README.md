# Optical Networking Gym
An Open-Source Toolkit for Benchmarking Resource Assignment Problems in Optical Networks

## Installation

Python 3.11 to 3.14 is supported. CI runs the build, the lint and type checks
and the test suite on each of these versions, on Linux.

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

Install both with:

```bash
uv pip install -e ".[dev,research]"
```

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

## Multi-band networks

A scenario with a band plan simulates a C+L or C+L+S network
(`BandPlan.c_l()`, `BandPlan.c_l_s()`, `BandPlan.c_l_s_wide()`, or your own):
lightpaths stay inside one band, and the QoT model includes inter-channel
stimulated Raman scattering, frequency-dependent fibre parameters, and noise
figure and launch power per band. The presets `nobel_eu_multiband_c`, `_cl`,
`_cls` and `_cls_wide` are ready to use:

```python
from optical_networking_gym import make_env

env = make_env(scenario="nobel_eu_multiband_cl")
```

See [docs/docs/multiband.md](docs/docs/multiband.md) for the model, its
validation and its limitations, and `examples/multiband/` for the GSNR profile of
a line, blocking versus load, and the kernel benchmark.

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

# License

Optical Networking Gym is licensed under the [MIT License](LICENSE).

Material that comes from [GNPy](https://github.com/Telecominfraproject/oopt-gnpy)
keeps GNPy's BSD 3-Clause License, reproduced in
[`tests/data/gnpy/LICENSE-gnpy`](tests/data/gnpy/LICENSE-gnpy):

- the example equipment files under `tests/data/gnpy/` (test data, unmodified
  copies);
- the amplifier noise-figure models in
  `src/optical_networking_gym/network/equipment.py`, which are ported from GNPy;
- `examples/topologies/coronet_tapi_topology_context.json`, which is GNPy's
  CORONET CONUS example topology converted to a T-API topology context.
