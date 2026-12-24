"""Blocking, crosstalk and fragmentation of multi-core networks versus load.

Dynamic traffic for any combination of scenarios, fibres, crosstalk levels, loading modes and
core policies. Every run discards a warm-up period and then records one CSV row with the
request and bit-rate blocking, the cause of the blocking, the utilisation and fragmentation
(overall and per core), the exposure to crosstalk, the crosstalk and GSNR margin at
establishment, the disruptions, the formats used and the time per request. Runs are
independent and can use several processes::

    python examples/multicore/load_sweep.py --scenarios jocn_benchmark --fibres 1 4 7 \\
        --loads 150 200 250 --relative-loads --policies core_first least_crosstalk \\
        --seeds 1 2 3 --requests 10000 --workers 8

``--loads`` are in Erlang. With ``--relative-loads`` they are per core instead, i.e.
multiplied by the number of cores, which compares fibres at a similar occupation. The
reach-and-threshold environments of Teng et al. (JOCN 2024), with and without core
switching::

    python examples/multicore/load_sweep.py --scenarios nsfnet_teng_2024_7core \\
        --loads 3750 4000 4250 4500 --core-switching none least_crosstalk
"""

from __future__ import annotations

import argparse
from collections import Counter
from collections.abc import Iterator, Sequence
from concurrent.futures import ProcessPoolExecutor, as_completed
import csv
from dataclasses import asdict, dataclass, replace
import math
from pathlib import Path
import time

from optical_networking_gym import (
    MaskMode,
    MultiCoreFibre,
    ScenarioConfig,
    build_scenario,
    crosstalk_per_slot,
    list_scenarios,
    make_env,
    select_core_first_fit_decision,
    spectrum_metrics,
)
from optical_networking_gym.stats.spectrum import ALL_CORES, core_key

RESULTS_DIR = Path(__file__).resolve().parent / "results"

# Options of ``select_core_first_fit_decision``.
POLICIES: dict[str, dict[str, str]] = {
    "core_first": {"search": "core_first"},
    "core_first_groups": {"search": "core_first", "core_order": "groups"},
    "spectrum_first": {"search": "spectrum_first"},
    "least_crosstalk": {"search": "least_crosstalk"},
    "opposite_ends": {"search": "opposite_ends", "core_order": "groups"},
}
FORMATS = ("BPSK", "QPSK", "8QAM", "16QAM", "32QAM", "64QAM")
SPECTRUM_METRICS = (
    "utilisation",
    "entropy",
    "external_fragmentation",
    "compactness",
    "free_blocks",
    "rss",
)
# Metrics written for every core too.
CORE_METRICS = ("utilisation", "external_fragmentation")


@dataclass(frozen=True)
class Run:
    """Parameters of one simulation run. ``None`` keeps the value of the scenario."""

    scenario: str
    load: float
    seed: int
    fibre: str | None = None
    xt_db_per_km: float | None = None
    loading: str | None = None
    policy: str = "core_first"
    core_switching: str | None = None
    # Requests discarded at the start: at least ``warmup`` and ``warmup_loads`` times the
    # load, since the number of lightpaths approaches the load exponentially.
    warmup: int = 1_000
    warmup_loads: float = 3.0
    requests: int = 5_000
    xt_margin_db: float = 0.0
    margin_db: float = 0.0
    setup_margin_db: float = 0.0
    protect_established: bool = False
    measure_disruptions: bool = False
    # Requests between two samples of the spectrum metrics.
    sample_interval: int = 100

    @property
    def warmup_requests(self) -> int:
        return max(self.warmup, math.ceil(self.warmup_loads * self.load))

    def config(self) -> ScenarioConfig:
        """The scenario of the run."""
        base = build_scenario(self.scenario)
        fibre = base.resolved_multicore_fibre
        if self.fibre is not None:
            fibre = MultiCoreFibre.resolve(
                int(self.fibre) if self.fibre.isdecimal() else self.fibre
            )
        multicore = fibre is not None and fibre.num_cores > 1
        if multicore and self.xt_db_per_km is not None:
            assert fibre is not None
            fibre = MultiCoreFibre(fibre.layout, self.xt_db_per_km, fibre.xt_slope_db_per_nm)
        options: dict[str, object] = {"multicore_fibre": fibre}
        if multicore:
            options["xt_loading"] = base.xt_loading if self.loading is None else self.loading
            options["xt_margin_db"] = self.xt_margin_db
            options["core_switching"] = self.core_switching
        return build_scenario(
            self.scenario,
            load=self.load,
            seed=self.seed,
            episode_length=self.warmup_requests + self.requests,
            margin=self.margin_db,
            measure_disruptions=self.measure_disruptions,
            # The policy evaluates the QoT itself, only for the slots it considers.
            mask_mode=MaskMode.RESOURCE_ONLY,
            analysis_detail="resources",
            enable_observation=False,
            enable_action_mask=False,
            **options,
        )


def simulate(run: Run) -> dict[str, float | int | str | None]:
    """Run one simulation and return its CSV row."""
    config = run.config()
    env = make_env(config=config)
    env.reset(seed=run.seed)
    simulator = env.simulator

    causes: Counter[str] = Counter()
    formats: Counter[str] = Counter()
    totals: Counter[str] = Counter()
    margins: list[float] = []
    crosstalk: list[float] = []  # linear
    core_use = [0.0] * config.num_cores
    disrupted_before = 0
    elapsed = 0.0
    requested = blocked = accepted = samples = 0

    for step in range(run.warmup_requests + run.requests):
        start = time.perf_counter()
        action, no_resources, no_qot = select_core_first_fit_decision(
            env,
            setup_margin_db=run.setup_margin_db,
            protect_established=run.protect_established,
            **POLICIES[run.policy],
        )
        env.step(action)
        duration = time.perf_counter() - start
        if step < run.warmup_requests:
            disrupted_before = simulator.statistics.disrupted_services
            continue

        elapsed += duration
        transition = simulator.last_transition
        requested += transition.request.bit_rate
        if transition.accepted:
            allocation = transition.allocation
            accepted += 1
            formats[config.modulations[allocation.modulation_index].name] += 1
            if config.qot_constraint != "DIST":
                margins.append(transition.osnr - transition.osnr_requirement)
            crosstalk.append(10.0 ** (transition.xt_db / 10.0))
            for core in allocation.cores or (0,):
                core_use[core] += 1.0 / len(allocation.cores or (0,))
        else:
            blocked += transition.request.bit_rate
            causes["resources"] += int(no_resources)
            causes["qot"] += int(no_qot)
        if (step - run.warmup_requests) % run.sample_interval == 0:
            samples += 1
            totals["crosstalk_per_slot"] += crosstalk_per_slot(simulator.state)
            for name, metrics in spectrum_metrics(simulator.state).items():
                for metric in SPECTRUM_METRICS:
                    totals[f"{metric}_{name}"] += getattr(metrics, metric)

    def decibel(value: float) -> float:
        return 10.0 * math.log10(value) if value > 0.0 else -math.inf

    fibre = config.resolved_multicore_fibre
    row: dict[str, float | int | str | None] = {
        **asdict(run),
        "warmup": run.warmup_requests,
        "cores": config.num_cores,
        "fibre": str(fibre) if fibre is not None else "",
        "xt_db_per_km": fibre.xt_db_per_km if fibre is not None and fibre.num_cores > 1 else None,
        "loading": config.xt_loading,
        "request_blocking": 1.0 - accepted / run.requests,
        "bit_rate_blocking": blocked / requested,
        "blocked_resources": causes["resources"],
        "blocked_qot": causes["qot"],
        "disrupted_services": simulator.statistics.disrupted_services - disrupted_before,
        "mean_margin_db": sum(margins) / len(margins) if margins else None,
        "min_margin_db": min(margins, default=None),
        # Mean of the linear crosstalk, dark neighbourhoods included.
        "mean_crosstalk_db": decibel(sum(crosstalk) / len(crosstalk)) if crosstalk else None,
        "max_crosstalk_db": decibel(max(crosstalk, default=0.0)),
        "crosstalk_per_slot": totals["crosstalk_per_slot"] / samples,
        "ms_per_request": 1e3 * elapsed / run.requests,
    }
    for metric in SPECTRUM_METRICS:
        row[metric] = totals[f"{metric}_{ALL_CORES}"] / samples
    for name in FORMATS:
        row[f"format_share_{name}"] = formats[name] / accepted if accepted else 0.0
    for core in range(config.num_cores):
        row[f"lightpath_share_{core_key(core)}"] = core_use[core] / accepted if accepted else 0.0
        for metric in CORE_METRICS:
            # A single-core network has the overall metrics only.
            key = f"{metric}_{core_key(core)}" if config.num_cores > 1 else f"{metric}_{ALL_CORES}"
            row[f"{metric}_{core_key(core)}"] = totals[key] / samples
    return row


def build_runs(
    scenarios: Sequence[str],
    fibres: Sequence[str | None],
    crosstalk: Sequence[float | None],
    loadings: Sequence[str | None],
    policies: Sequence[str],
    switching: Sequence[str | None],
    loads: Sequence[float],
    seeds: Sequence[int],
    *,
    relative_loads: bool = False,
    **options: object,
) -> list[Run]:
    """All the combinations. A single-core network is run once per load and seed, since the
    options of the cores make no difference to it."""
    runs: dict[Run, None] = {}
    for scenario in scenarios:
        for fibre in fibres:
            single = Run(scenario, 1.0, 1, fibre=fibre)
            cores = single.config().num_cores
            for load in loads:
                for seed in seeds:
                    base = replace(
                        single, load=load * cores if relative_loads else load, seed=seed, **options
                    )  # type: ignore[arg-type]
                    if cores == 1:
                        runs[base] = None
                        continue
                    for level in crosstalk:
                        for loading in loadings:
                            for policy in policies:
                                for rule in switching:
                                    run = replace(
                                        base,
                                        xt_db_per_km=level,
                                        loading=loading,
                                        policy=policy,
                                        core_switching=rule,
                                    )
                                    runs[run] = None
    return list(runs)


def run_all(runs: Sequence[Run], workers: int) -> Iterator[dict[str, float | int | str | None]]:
    """Yield the row of every run as soon as it is ready."""
    if workers <= 1:
        yield from map(simulate, runs)
        return
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for future in as_completed([pool.submit(simulate, run) for run in runs]):
            yield future.result()


def main(argv: Sequence[str] | None = None) -> Path:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "--scenarios",
        nargs="+",
        choices=list_scenarios(),
        default=["jocn_benchmark"],
        metavar="NAME",
    )
    parser.add_argument(
        "--fibres", nargs="+", help="cores or fibre names (default: those of the scenario)"
    )
    parser.add_argument(
        "--crosstalk",
        nargs="+",
        type=float,
        help="dB/km between adjacent cores; overrides the fibre",
    )
    parser.add_argument("--loadings", nargs="+", choices=("actual", "full", "off"))
    parser.add_argument("--policies", nargs="+", choices=sorted(POLICIES), default=["core_first"])
    parser.add_argument(
        "--core-switching",
        nargs="+",
        choices=("none", "first_fit", "least_crosstalk"),
        default=["none"],
    )
    parser.add_argument(
        "--loads", nargs="+", type=float, default=[150.0, 200.0, 250.0], help="Erlang"
    )
    parser.add_argument("--relative-loads", action="store_true", help="loads are per core")
    parser.add_argument("--seeds", nargs="+", type=int, default=[1])
    parser.add_argument("--warmup", type=int, default=1_000, help="requests, at least")
    parser.add_argument(
        "--warmup-loads",
        type=float,
        default=3.0,
        help="requests, in multiples of the load, at least",
    )
    parser.add_argument("--requests", type=int, default=5_000)
    parser.add_argument(
        "--xt-margin", type=float, default=0.0, help="dB on top of the mean crosstalk"
    )
    parser.add_argument(
        "--margin", type=float, default=0.0, help="GSNR margin of the scenario (dB)"
    )
    parser.add_argument(
        "--setup-margin", type=float, default=0.0, help="GSNR margin of new lightpaths only (dB)"
    )
    parser.add_argument(
        "--protect", action="store_true", help="never push an established lightpath below its limit"
    )
    parser.add_argument("--measure-disruptions", action="store_true")
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--output", type=Path, default=RESULTS_DIR / "load_sweep.csv")
    args = parser.parse_args(argv)

    runs = build_runs(
        args.scenarios,
        args.fibres or [None],
        args.crosstalk or [None],
        args.loadings or [None],
        args.policies,
        [None if rule == "none" else rule for rule in args.core_switching],
        args.loads,
        args.seeds,
        relative_loads=args.relative_loads,
        warmup=args.warmup,
        warmup_loads=args.warmup_loads,
        requests=args.requests,
        xt_margin_db=args.xt_margin,
        margin_db=args.margin,
        setup_margin_db=args.setup_margin,
        protect_established=args.protect,
        measure_disruptions=args.measure_disruptions,
    )
    # The columns of the fibre with most cores; the other rows leave the extra ones empty.
    cores = max(run.config().num_cores for run in runs)
    core_columns = [
        f"{metric}_{core_key(core)}"
        for metric in ("lightpath_share", *CORE_METRICS)
        for core in range(cores)
    ]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", newline="", encoding="utf-8") as handle:
        writer: csv.DictWriter[str] | None = None
        for count, row in enumerate(run_all(runs, args.workers), start=1):
            if writer is None:
                columns = [name for name in row if name not in core_columns]
                writer = csv.DictWriter(handle, fieldnames=[*columns, *core_columns], restval="")
                writer.writeheader()
            writer.writerow(row)
            handle.flush()
            print(
                f"[{count}/{len(runs)}] {row['scenario']} {row['fibre'] or 'single core'} {row['loading']} "
                f"{row['policy']} switching={row['core_switching']} load={row['load']:g} seed={row['seed']} "
                f"blocking={row['request_blocking']:.4f} bit-rate={row['bit_rate_blocking']:.4f} "
                f"util={row['utilisation']:.3f} {row['ms_per_request']:.2f} ms/request",
                flush=True,
            )
    print(f"Load sweep saved to {args.output}")
    return args.output


if __name__ == "__main__":
    main()
