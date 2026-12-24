"""Time of the inter-core crosstalk model.

The first part times the kernels for a route of three links: the NLI of a candidate start
slot, the crosstalk that the multi-core model adds to it, and the refresh of the lit slots of
a link, which runs once per change of its lightpaths. The second part times a loaded
nobel-eu network with a growing number of cores: the evaluation of every start slot (what an
action mask needs), with and without crosstalk, and a decision of the core-aware first fit,
which evaluates the start slots lazily::

    python examples/multicore/kernel_benchmark.py --interferers 30 60 --cores 1 4 7 19
"""

from __future__ import annotations

import argparse
from collections.abc import Callable, Sequence
import csv
import math
from pathlib import Path
import time

import numpy as np

from optical_networking_gym import (
    CoreLayout,
    MaskMode,
    MultiCoreFibre,
    QoTEngine,
    build_scenario,
    make_env,
    select_core_first_fit_action,
)
from optical_networking_gym.optical.kernels import crosstalk_kernel, qot_kernel

RESULTS_DIR = Path(__file__).resolve().parent / "results"
LINKS = 3
SLOTS = 320
WIDTH = 4  # slots of the candidate and of the interferers
SLOT = 12.5e9
F_START = 191.7e12


def best_time(function: Callable[[], object], repeats: int) -> float:
    """Best time of one call (s)."""
    function()
    best = math.inf
    for _ in range(repeats):
        start = time.perf_counter()
        function()
        best = min(best, time.perf_counter() - start)
    return best


def nli_time(interferers: int, spans: int, repeats: int) -> float:
    """Time of the ASE and the NLI of one candidate (s)."""
    rng = np.random.default_rng(1)
    slots = np.concatenate(
        [
            rng.choice(np.arange(0, SLOTS - WIDTH, WIDTH + 1), interferers, replace=False)
            for _ in range(LINKS)
        ]
    )
    starts = np.arange(0, SLOTS - WIDTH + 1, dtype=np.int32)
    n_spans, n_running = LINKS * spans, LINKS * interferers
    elapsed = best_time(
        lambda: qot_kernel.summarize_candidate_starts(
            np.arange(0, n_spans + 1, spans, dtype=np.int32),
            np.full(n_spans, 80.0),
            np.full(n_spans, 0.2 / (20.0 * math.log10(math.e) * 1e3)),
            np.full(n_spans, 2.8),
            np.arange(0, n_running + 1, interferers, dtype=np.int32),
            np.arange(1, n_running + 1, dtype=np.int32),
            F_START + SLOT * (slots + WIDTH / 2),
            np.full(n_running, WIDTH * SLOT),
            np.full(n_running, 17.0 / 25.0),
            starts,
            current_service_id=0,
            frequency_start=F_START,
            frequency_slot_bandwidth=SLOT,
            service_num_slots=WIDTH,
            launch_power=1e-3,
            threshold=10.0,
            include_nli=True,
        ),
        repeats,
    )
    return elapsed / starts.shape[0]


def crosstalk_times(cores: int, repeats: int) -> dict[str, float]:
    """Time of the mean and peak crosstalk of one candidate in the core with most neighbours,
    and of the refresh of one link (s)."""
    layout = CoreLayout.resolve(cores)
    neighbours = [layout.neighbours(core) for core in range(cores)]
    kernel = crosstalk_kernel.CrosstalkKernel(
        np.full(LINKS, 6e-4),
        np.zeros(LINKS),
        np.cumsum([0, *map(len, neighbours)]),
        [other for others in neighbours for other in others],
        np.ones(sum(map(len, neighbours))),
        np.ones(2 * SLOTS + 1),
    )
    power = np.random.default_rng(1).random((LINKS, cores * SLOTS))
    power[power < 0.4] = 0.0
    for link in range(LINKS):
        kernel.refresh_link(link, power[link], False)
    links, core_path = np.arange(LINKS), np.full(LINKS, cores - 1)
    starts = np.arange(0, SLOTS - WIDTH + 1, dtype=np.int32)
    count = starts.shape[0]
    return {
        "mean crosstalk": best_time(
            lambda: kernel.mean_crosstalk(links, core_path, starts, WIDTH, 1.0), 20 * repeats
        ) / count,
        "peak crosstalk": best_time(lambda: kernel.peak_crosstalk(links, core_path, starts, WIDTH), 20 * repeats) / count,
        "link refresh": best_time(lambda: kernel.refresh_link(0, power[0], False), 20 * repeats),
    }  # fmt: skip


def network_times(
    cores: int, load_per_core: float, requests: int, repeats: int
) -> dict[str, float]:
    """Loaded nobel-eu network: time (ms) to evaluate every start slot of the current
    requests, with and without crosstalk, and time of a lazy decision plus its step."""
    config = build_scenario(
        "nobel_eu_multicore_7",
        multicore_fibre=MultiCoreFibre(cores),
        load=load_per_core * cores,
        episode_length=100_000,
        mask_mode=MaskMode.RESOURCE_ONLY,
        analysis_detail="resources",
        enable_observation=False,
        enable_action_mask=False,
    )
    env = make_env(config=config)
    env.reset(seed=1)
    simulator = env.simulator
    for _ in range(math.ceil(3 * config.load)):
        env.step(select_core_first_fit_action(env))
    dark = build_scenario(
        "nobel_eu_multicore_7", multicore_fibre=MultiCoreFibre(cores, None), load=config.load
    )
    engines = {
        "with": QoTEngine(config, simulator.topology),
        "without": QoTEngine(dark, simulator.topology),
    }

    def evaluate_all(engine: QoTEngine) -> int:
        """QoT of every free start slot of every path and format, as for an action mask."""
        analysis = simulator.current_analysis
        count = 0
        for path_index, path in enumerate(analysis.paths):
            for offset, modulation_index in enumerate(analysis.modulation_indices):
                starts = np.flatnonzero(analysis.resource_valid_starts[path_index, offset])
                count += starts.shape[0]
                engine.summarize_candidate_starts(
                    state=simulator.state,
                    service_id=simulator.current_request.service_id,
                    path=path,
                    modulation=config.modulations[modulation_index],
                    service_num_slots=int(analysis.required_slots_by_path_mod[path_index, offset]),
                    candidate_starts=starts,
                )
        return count

    totals = {"with": 0.0, "without": 0.0}
    candidates = 0
    samples = 10
    for _ in range(samples):
        for name, engine in engines.items():
            totals[name] += best_time(lambda: evaluate_all(engine), max(1, repeats // 5))
        candidates += evaluate_all(engines["with"])
        env.step(select_core_first_fit_action(env))
    start = time.perf_counter()
    for _ in range(requests):
        env.step(select_core_first_fit_action(env))
    lazy = time.perf_counter() - start
    return {
        "start slots": candidates / samples,
        "every start slot, crosstalk [ms]": 1e3 * totals["with"] / samples,
        "every start slot, no crosstalk [ms]": 1e3 * totals["without"] / samples,
        "lazy decision and step [ms]": 1e3 * lazy / requests,
    }


def main(argv: Sequence[str] | None = None) -> Path:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "--interferers", nargs="+", type=int, default=[30, 60], help="per link and core"
    )
    parser.add_argument("--spans", nargs="+", type=int, default=[1, 8], help="per link")
    parser.add_argument("--cores", nargs="+", type=int, default=[1, 4, 7, 19])
    parser.add_argument("--load-per-core", type=float, default=200.0, help="Erlang")
    parser.add_argument("--requests", type=int, default=300, help="requests of the lazy timing")
    parser.add_argument("--repeats", type=int, default=15)
    parser.add_argument("--output", type=Path, default=RESULTS_DIR / "kernel_benchmark.csv")
    args = parser.parse_args(argv)
    for module in (crosstalk_kernel, qot_kernel):
        if not module.__file__.endswith((".so", ".pyd")):
            print(f"warning: {module.__name__} is not compiled")

    rows: list[dict[str, object]] = []
    print(f"Kernels, {LINKS} links, per candidate")
    for spans in args.spans:
        for interferers in args.interferers:
            elapsed = nli_time(interferers, spans, args.repeats)
            print(
                f"  ASE and NLI, {spans} spans per link, {interferers} interferers: {elapsed * 1e6:8.3f} us"
            )
            rows.append(
                {"part": "kernel", "quantity": "ASE and NLI", "cores": 1, "spans": spans, "interferers": interferers,
                 "value": elapsed * 1e6, "unit": "us"}
            )  # fmt: skip
    for cores in args.cores:
        if cores == 1:
            continue
        for name, elapsed in crosstalk_times(cores, args.repeats).items():
            print(f"  {name}, {cores} cores: {elapsed * 1e6:8.3f} us")
            rows.append(
                {"part": "kernel", "quantity": name, "cores": cores, "spans": "", "interferers": "",
                 "value": elapsed * 1e6, "unit": "us"}
            )  # fmt: skip

    print(f"nobel-eu, {args.load_per_core:g} Erlang per core, per request")
    for cores in args.cores:
        for name, value in network_times(
            cores, args.load_per_core, args.requests, args.repeats
        ).items():
            quantity, _, unit = name.partition(" [")
            print(f"  {cores:>2} cores, {name}: {value:.3f}")
            rows.append(
                {"part": "network", "quantity": quantity, "cores": cores, "spans": "", "interferers": "",
                 "value": value, "unit": unit.rstrip("]") or "slots"}
            )  # fmt: skip

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f"Benchmark saved to {args.output}")
    return args.output


if __name__ == "__main__":
    main()
