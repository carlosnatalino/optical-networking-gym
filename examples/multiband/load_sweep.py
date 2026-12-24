"""Blocking, utilisation and fragmentation of multi-band networks versus load.

Dynamic traffic on nobel-eu for several band plans and band policies. Every run
discards a warm-up period and then records one CSV row with the request and
bit-rate blocking, the cause of the blocking, the utilisation and fragmentation
(overall and per band), the GSNR margin at establishment, the formats used and
the time per request. Runs are independent and can use several processes::

    python examples/multiband/load_sweep.py --plans c c_l c_l_s \\
        --policies cls lcs best_gsnr --loads 300 600 900 --seeds 1 2 3 \\
        --warmup 3000 --requests 10000 --workers 8

``--loads`` are in Erlang. With ``--relative-loads`` they are per band instead,
i.e. multiplied by the number of bands of the plan, which compares the plans at a
similar occupation.
"""

from __future__ import annotations

import argparse
import csv
from collections import Counter
from collections.abc import Iterable, Iterator, Sequence
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict, dataclass
from pathlib import Path
import time

from optical_networking_gym import (
    MaskMode,
    build_scenario,
    make_env,
    select_band_first_fit_decision,
    spectrum_metrics,
)
from optical_networking_gym.heuristics import BEST_GSNR_FIRST
from optical_networking_gym.stats.spectrum import ALL_BANDS

RESULTS_DIR = Path(__file__).resolve().parent / "results"

SCENARIOS = {
    "c": "nobel_eu_multiband_c",
    "c_l": "nobel_eu_multiband_cl",
    "c_l_s": "nobel_eu_multiband_cls",
    "c_l_s_wide": "nobel_eu_multiband_cls_wide",
}
# Order in which the first-fit policy goes through the bands.
POLICIES: dict[str, Sequence[str] | str] = {
    "cls": ("C", "L", "S"),
    "lcs": ("L", "C", "S"),
    "slc": ("S", "L", "C"),
    "best_gsnr": BEST_GSNR_FIRST,
}
BAND_NAMES = ("L", "C", "S")
FORMATS = ("BPSK", "QPSK", "8QAM", "16QAM", "32QAM", "64QAM")
SPECTRUM_METRICS = ("utilisation", "entropy", "external_fragmentation", "compactness", "free_blocks", "rss")


@dataclass(frozen=True)
class Run:
    """Parameters of one simulation run."""

    plan: str
    policy: str
    load: float
    seed: int
    warmup: int = 3_000
    requests: int = 10_000
    link_loading: str = "actual"
    correction: str = "cfm2"
    margin_db: float = 0.0
    measure_disruptions: bool = False
    # Requests between two samples of the spectrum metrics.
    sample_interval: int = 50


def simulate(run: Run) -> dict[str, float | int | str]:
    """Run one simulation and return its CSV row."""
    config = build_scenario(
        SCENARIOS[run.plan],
        load=run.load,
        seed=run.seed,
        episode_length=run.warmup + run.requests,
        link_loading=run.link_loading,
        nli_modulation_correction=run.correction,
        margin=run.margin_db,
        measure_disruptions=run.measure_disruptions,
        # The policy evaluates the GSNR itself, only for the slots it considers.
        mask_mode=MaskMode.RESOURCE_ONLY,
        analysis_detail="resources",
        enable_observation=False,
        enable_action_mask=False,
    )
    assert config.band_plan is not None
    env = make_env(config=config)
    env.reset(seed=run.seed)
    order = POLICIES[run.policy]

    causes: Counter[str] = Counter()
    formats: Counter[str] = Counter()
    bands: Counter[str] = Counter()
    totals: Counter[str] = Counter()
    margins: list[float] = []
    disrupted_before = 0
    elapsed = 0.0
    requested = blocked = accepted = samples = 0

    for step in range(run.warmup + run.requests):
        start = time.perf_counter()
        action, no_resources, no_qot = select_band_first_fit_decision(env, band_order=order)
        env.step(action)
        duration = time.perf_counter() - start
        if step < run.warmup:
            disrupted_before = env.simulator.statistics.disrupted_services
            continue

        elapsed += duration
        transition = env.simulator.last_transition
        requested += transition.request.bit_rate
        if transition.accepted:
            allocation = transition.allocation
            accepted += 1
            margins.append(transition.osnr - transition.osnr_requirement)
            formats[config.modulations[allocation.modulation_index].name] += 1
            band_index = config.band_plan.band_index_at(allocation.service_slot_start)
            bands[config.band_plan.bands[band_index].name] += 1
        else:
            blocked += transition.request.bit_rate
            causes["resources"] += int(no_resources)
            causes["qot"] += int(no_qot)
        if (step - run.warmup) % run.sample_interval == 0:
            samples += 1
            for name, metrics in spectrum_metrics(env.simulator.state).items():
                for metric in SPECTRUM_METRICS:
                    totals[f"{metric}_{name}"] += getattr(metrics, metric)

    row: dict[str, float | int | str] = {
        **asdict(run),
        "request_blocking": 1.0 - accepted / run.requests,
        "bit_rate_blocking": blocked / requested,
        "blocked_resources": causes["resources"],
        "blocked_qot": causes["qot"],
        "disrupted_services": env.simulator.statistics.disrupted_services - disrupted_before,
        "mean_margin_db": sum(margins) / len(margins) if margins else float("nan"),
        "min_margin_db": min(margins, default=float("nan")),
        "ms_per_request": 1e3 * elapsed / run.requests,
    }
    for metric in SPECTRUM_METRICS:
        for name in (ALL_BANDS, *BAND_NAMES):
            key = f"{metric}_{name}"
            row[key] = totals[key] / samples if key in totals else ""
    for name in BAND_NAMES:
        row[f"lightpath_share_{name}"] = bands[name] / accepted if accepted else 0.0
    for name in FORMATS:
        row[f"format_share_{name}"] = formats[name] / accepted if accepted else 0.0
    return row


def build_runs(
    plans: Iterable[str],
    policies: Sequence[str],
    loads: Sequence[float],
    seeds: Sequence[int],
    *,
    relative_loads: bool = False,
    **options: object,
) -> list[Run]:
    """All combinations; a plan with one band is run with one policy only,
    since the band order does not matter there."""
    runs = []
    for plan in plans:
        band_plan = build_scenario(SCENARIOS[plan]).band_plan
        assert band_plan is not None
        band_count = len(band_plan.bands)
        for policy in policies[:1] if band_count == 1 else policies:
            for load in loads:
                for seed in seeds:
                    value = load * band_count if relative_loads else load
                    runs.append(Run(plan, policy, value, seed, **options))  # type: ignore[arg-type]
    return runs


def run_all(runs: Sequence[Run], workers: int) -> Iterator[dict[str, float | int | str]]:
    """Yield the row of every run as soon as it is ready."""
    if workers <= 1:
        yield from map(simulate, runs)
        return
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for future in as_completed([pool.submit(simulate, run) for run in runs]):
            yield future.result()


def main(argv: Sequence[str] | None = None) -> Path:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--plans", nargs="+", choices=sorted(SCENARIOS), default=["c", "c_l", "c_l_s"])
    parser.add_argument("--policies", nargs="+", choices=sorted(POLICIES), default=["cls", "lcs"])
    parser.add_argument("--loads", nargs="+", type=float, default=[300.0, 400.0, 500.0], help="Erlang")
    parser.add_argument("--relative-loads", action="store_true", help="loads are per band")
    parser.add_argument("--seeds", nargs="+", type=int, default=[1])
    parser.add_argument("--warmup", type=int, default=3_000)
    parser.add_argument("--requests", type=int, default=10_000)
    parser.add_argument("--link-loading", choices=("actual", "full"), default="actual")
    parser.add_argument("--correction", choices=("cfm2", "gn"), default="cfm2")
    parser.add_argument("--margin", type=float, default=0.0, help="GSNR margin (dB)")
    parser.add_argument("--measure-disruptions", action="store_true")
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--output", type=Path, default=RESULTS_DIR / "load_sweep.csv")
    args = parser.parse_args(argv)

    runs = build_runs(
        args.plans,
        args.policies,
        args.loads,
        args.seeds,
        relative_loads=args.relative_loads,
        warmup=args.warmup,
        requests=args.requests,
        link_loading=args.link_loading,
        correction=args.correction,
        margin_db=args.margin,
        measure_disruptions=args.measure_disruptions,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", newline="", encoding="utf-8") as handle:
        writer: csv.DictWriter[str] | None = None
        for count, row in enumerate(run_all(runs, args.workers), start=1):
            if writer is None:
                writer = csv.DictWriter(handle, fieldnames=list(row))
                writer.writeheader()
            writer.writerow(row)
            handle.flush()
            print(
                f"[{count}/{len(runs)}] {row['plan']:<11}{row['policy']:<10}load={row['load']:<7g}"
                f"seed={row['seed']} blocking={row['request_blocking']:.4f} "
                f"bit-rate={row['bit_rate_blocking']:.4f} util={row['utilisation_all']:.3f} "
                f"{row['ms_per_request']:.2f} ms/request"
            )
    print(f"Load sweep saved to {args.output}")
    return args.output


if __name__ == "__main__":
    main()
