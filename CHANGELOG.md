# Changelog

## Unreleased

### Added

- Multi-band networks (C+L, C+L+S and custom plans). `ScenarioConfig.band_plan`
  takes a `BandPlan`: bands on one uniform slot grid, separated by guard gaps that
  are never allocated, each with its noise figure, launch-power offset and tilt.
  A band plan selects a new QoT model with inter-channel stimulated Raman
  scattering (solved numerically once per link state) and frequency-dependent
  loss, dispersion and nonlinearity (`FibreModel`, `RamanGainSpectrum`), with the
  CFM2 or no modulation-format correction. The NLI kernel extends the closed form
  used so far with two moments of the power profile; this reduction was derived
  for this project and is validated against CFM5, the UCL closed form, a numerical
  integration, published split-step results and GNPy (`docs/docs/multiband.md`,
  `optical/reference_models.py`). Further options: `link_loading="full"`
  (noise-loaded links, GSNR independent of the traffic),
  `loading_channel_bandwidth`, `launch_power_reference_bandwidth` (constant power
  density) and `fibre`. Unsupported options (`nli_interferer_psd="cut"`, the
  `"egn_xci"` correction, gain ripple, the O and E bands) raise `ValueError`.
  Scenarios without a band plan give bit-identical results.
- `MultibandQoTEngine` and `make_qot_engine(config, topology)`, which returns the
  engine a scenario needs. `QoTEngine` refuses a scenario with a band plan.
- Presets `nobel_eu_multiband_c`, `nobel_eu_multiband_cl`,
  `nobel_eu_multiband_cls` and `nobel_eu_multiband_cls_wide`. `build_scenario`
  derives the slot grid from a `band_plan` override.
- Band-aware first fit, `select_band_first_fit_action` and
  `select_band_first_fit_decision`, registered as `band_first_fit` (C, L, S),
  `band_first_fit_lcs`, `band_first_fit_slc` and `band_first_fit_best_gsnr`. With
  `mask_mode=RESOURCE_ONLY` it evaluates the GSNR lazily, through the new
  `QoTEngine.first_feasible_start`.
- `spectrum_metrics(state)`: utilisation and fragmentation of the network and of
  every band. Guard gaps count neither as occupied nor as free, and band
  boundaries do not count as fragmentation, here and in the request analysis.
- `examples/multiband/`: `gsnr_profile.py`, `load_sweep.py` and
  `kernel_benchmark.py`.
- `TopologyModel.from_file` reads `.json` files as a T-API topology context
  (`tapi-topology:topology-context`, optionally wrapped in
  `tapi-common:context`). Each ROADM becomes a node (named without the
  `roadm ` prefix), and the two unidirectional fibre links between a ROADM
  pair become one undirected link. Its length comes from the
  `propagation-delay` (ns × c / 1.47), averaged over the two directions.
  Transceivers and their zero-delay links are ignored. Span length,
  attenuation and noise figure take the usual `from_file` defaults. Only the
  first topology of the context is read. Duplicate ROADM names, a missing
  topology context, or links to unknown nodes raise `ValueError`.
  `resolve_topology` (and so `make_env(topology_name=..., topology_dir=...)`)
  also looks for `<name>.json`, and `examples/create_topology.py` accepts
  T-API files. New example topology
  `examples/topologies/coronet_tapi_topology_context.json` (CORONET CONUS,
  75 ROADMs, 99 links). Closes #3.

### Changed

- The project is now licensed under the MIT License. Until now the repository
  contradicted itself: `LICENSE` held the GPLv3 text and `pyproject.toml`
  declared `GPLv3`, while `docs/docs/get_started.md` said MIT. `LICENSE` is
  now the MIT text and the README has a License section. MIT applies from
  this change onwards; revisions obtained before it remain available under
  GPLv3. Material that comes from GNPy keeps GNPy's BSD 3-Clause License
  (`tests/data/gnpy/LICENSE-gnpy`, now also shipped in the sdist and the
  wheel): the example equipment files under `tests/data/gnpy/`, the amplifier
  noise-figure models ported in `network/equipment.py`, and the CORONET CONUS
  example topology. Because the wheel contains that ported code, the package
  metadata says `License-Expression: MIT AND BSD-3-Clause`: MIT for the
  project, BSD-3-Clause for the GNPy material.
- Building needs setuptools 77.0.1 or newer (it was 68), in
  `build-system.requires` and in the `dev` extra. `pyproject.toml` now gives
  the licence as an SPDX expression with `license-files` (PEP 639), in place
  of the `license = {text = ...}` table. setuptools has deprecated the table
  and warned on every build that such builds are no longer supported after
  2027-02-18. An older setuptools rejects the new form (`project.license must
  be valid exactly by one definition`), so a development environment created
  earlier with an older setuptools needs `uv pip install -e ".[dev]"` once
  more before `python setup.py build_ext --inplace`.
- The supported Python versions are now stated: 3.11 to 3.14, the versions CI
  tests. `pyproject.toml` lists them as trove classifiers, and the README,
  `DEVELOPMENT.md` and `docs/docs/get_started.md` (which said "Python 3.8 or
  higher") say the same. `requires-python` stays `>=3.11`, without an upper
  bound, so installation on a newer Python is not refused.

## 0.4.0

### Added

- `ScenarioConfig.analysis_detail` (`"full"` by default, or `"resources"`,
  also a `make_env` argument). `"resources"` builds a lean request analysis:
  paths, formats, required slots, resource-valid starts and, with
  `RESOURCE_AND_QOT`, the QoT arrays, while the fragmentation damage, link
  metrics, route cuts/RSS and free-run statistics are zero-filled (same shapes
  and dtypes). It requires `enable_observation=False`; the fragmentation terms
  of `StepTransition` and of the reward are then 0. A build that asks for
  inspection (`Observation.build_snapshot`) stays full. On nobel-eu
  (`jocn_benchmark`, `RESOURCE_ONLY`, no observation or mask, a heuristic
  that evaluates the QoT itself) a step takes 0.47 ms instead of 0.82 ms
  (−43%), with the same valid starts, slot counts, decisions and GSNRs.
- `QoTEngine.summarize_candidates_at(state=, service_id=, path=, candidates=,
  launch_power=None)` evaluates several `(modulation, service_slot_start,
  service_num_slots)` candidates of one route with a single preparation of
  the route's interferers. Each result is bit-identical to
  `summarize_candidate_at`. On a loaded nobel-eu network a candidate costs
  15 µs instead of 26 µs when the 6 formats of a route are evaluated together.
- `examples/heuristics/network_aging.py`: an episode whose spans age at
  regular intervals through `env.update_spans`, refreshing the established
  lightpaths. Documentation of `analysis_detail` (`get_started.md`, README) and
  of `summarize_candidate_at` / `summarize_candidates_at` (`physical_layer.md`).

### Changed

- The request-analysis cache is bounded: new `ScenarioConfig.request_buffer_limit`
  (default `8`; `-1` = unlimited, the behaviour of 0.3.0 and earlier; `0`
  disables the cache), accepted by `build_scenario` overrides and `make_env`.
  The `RequestAnalysisEngine` evicts the least recently used analysis first and
  reports `cache_size` and `cache_evictions`. The cache key holds the
  allocation version, so a normal step loop never hits it, and each entry takes
  about 0.2–0.3 MB on nobel-eu with 320 slots: the unbounded cache grew to
  about 0.9 GB after 3,000 arrivals and 8.7 GB after 120,000. With the default
  the memory stays flat (about 75 MB over 12,000 arrivals with the
  `jocn_benchmark` defaults). This changes memory use only: results are
  bit-identical for every limit, and the field is not part of
  `runtime_structure_key()`. The opt-in capture buffers
  (`capture_traffic_table`, `capture_step_trace`) remain unbounded, as
  documented.
- The slot width has one source of truth, `frequency_slot_bandwidth` (Hz).
  `ScenarioConfig.channel_width` now defaults to `None` and is derived as
  `frequency_slot_bandwidth / 1e9`; an explicit value must match it
  (`rel_tol=1e-9`), else `ValueError`. Before, setting only
  `frequency_slot_bandwidth=6.25e9` silently computed slot counts for 12.5 GHz
  slots (a 100 Gb/s 16QAM request got 2 slots instead of 4) while the grid and
  the QoT used 6.25 GHz. `bandwidth` must likewise equal
  `num_spectrum_resources × frequency_slot_bandwidth` when given.
  `build_scenario` re-derives both when an override changes the grid (so
  `num_spectrum_resources` overrides of the presets stay valid), and the
  presets, `build_nobel_eu_graph_load_scenario` (which hard-coded
  `bandwidth=4e12` for any slot count) and `make_env` no longer pass them.
  A `dataclasses.replace` that changes the grid carries the resolved values
  over and now raises; pass `channel_width=None, bandwidth=None` with it.
  Results of every consistent configuration (all presets) are unchanged.
  New "Spectral grid and channel width" section in
  `docs/docs/physical_layer.md` documents the width semantics of the slot
  count, the QoT signal bandwidth, the per-channel launch power and the
  `nli_interferer_psd="cut"` approximation.
- The request analysis selects the format window directly from `k_paths`-row
  work arrays instead of padding eight arrays per request (bit-identical
  output; about 4% faster in the lean loop above, 1% with the preset
  defaults).

## 0.3.0

### Added

- Runtime physical-layer updates (network aging): `SpanUpdate`,
  `TopologyModel.with_span_updates`, `QoTEngine.set_topology` and
  `Simulator.update_spans` / `OpticalEnv.update_spans` change the fibre loss
  and amplifier noise figure of individual spans during a simulation while
  keeping the traffic state. The QoT after any sequence of updates is
  bit-identical to that of a freshly built engine on the updated topology.
  `Simulator.base_topology` and `Simulator.physical_layer_version` track the
  physical layer; `reset(options={"keep_physical_layer": True})` keeps it
  across a full reset. See "Runtime physical-layer updates (aging)" in
  `docs/docs/physical_layer.md`.

### Fixed

- `reset(options={"only_episode_counters": True})` after a terminated episode
  replayed the last processed request of the previous episode (an accepting
  action then raised `ValueError("service_id ... is already active")`, and a
  reject was counted twice). The counter-only reset now prepares the next
  request; a mid-episode counter-only reset is unchanged.
