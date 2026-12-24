# Examples Inventory

What actually ships under `examples/`:

## Getting started

- `quickstart/basic_first_fit.py`: first-path canonical API example
  (`make_env` + first-fit heuristic over one episode).
- `basic_first_fit.py`: compatibility entry point for the quickstart example.
- `env_test.py`: visual smoke report of a short episode.
- `create_topology.py`: build a `TopologyModel` from a topology file
  (`.xml`, `.txt`, or T-API `.json`) or built-in name and pickle it under
  `examples/results/`.
- `topologies/coronet_tapi_topology_context.json`: CORONET CONUS as a T-API
  topology context, exported by TwinLight.

## Heuristics

- `heuristics/masked_first_fit.py`, `heuristics/masked_random.py`: policies
  driven by the action mask.
- `heuristics/runtime_first_fit.py`, `heuristics/runtime_random.py`: policies
  driven by the runtime heuristic context.
- `heuristics/disruption_aware_first_fit.py`: compare plain first-fit with a
  first-fit that rejects requests whose admission would push established
  services below their QoT threshold (the simulator only measures
  disruptions; admission is the policy's decision).
- `heuristics/load_sweep.py`: sweep episode blocking across loads and policies.
- `heuristics/network_aging.py`: first-fit episode on nobel-eu whose spans
  age every 250 requests (`env.update_spans`), with the disruptions it causes.
- `heuristics/static_first_fit_trace.py`: replay a captured traffic table and
  write a step trace.
- `load_sweep.py`, `static_first_fit_trace.py`: compatibility wrappers for the
  scripts above.

## Multi-core fibres

- `multicore/crosstalk_profile.py`: crosstalk and GSNR versus the length of a line, for
  several fibres, types of core and numbers of lit neighbours (CSV, and a figure with
  matplotlib).
- `multicore/load_sweep.py`: blocking and its cause, utilisation and fragmentation per
  core, exposure to crosstalk, crosstalk and GSNR margin at establishment, disruptions,
  formats and time per request versus load, for any combination of scenarios, fibres,
  crosstalk levels, loading modes, core policies and core switching, with parallel
  workers (CSV).
- `multicore/kernel_benchmark.py`: time of the crosstalk against that of the NLI, of a
  link refresh, and of a request with a growing number of cores (CSV).

## Benchmarks and research

- `JOCN_Benchmark_2024/`: reproduction of the JOCN 2024 benchmark scenario
  (`graph_load.py`, `graph_margin.py`, `graph_launch_power.py`, `plots.ipynb`,
  `README.md`).
- `legacy_benchmark/osnr_margin_sweep.py` (+ analysis notebook): OSNR margin
  sweep matching the legacy benchmark setup.

## Analysis and tooling

- `analysis/debug_profiling.py`, `debug_profiling.py`: local profiling helpers.
- `rl/random_policy.py` and `rl/README.md`: RL smoke/example material.

## Outputs

- Generated outputs are written under `examples/**/results/` and are gitignored.
