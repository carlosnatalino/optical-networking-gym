"""Time of the multi-band QoT kernel against the single-band one.

Per candidate start slot, both kernels evaluate a route of three links with the
same number of spans and interferers; the single-band kernel runs with
``nli_interferer_psd="actual"``, which the multi-band model always uses. The last
part times the refresh of a link (Raman equations and NLI weights), which the
engine runs once per change of the lightpaths of the link::

    python examples/multiband/kernel_benchmark.py --interferers 30 60 120 --spans 1 8
"""

from __future__ import annotations

import argparse
from collections.abc import Callable, Sequence
import csv
import math
from pathlib import Path
import time

import numpy as np

from optical_networking_gym import BandPlan, FibreModel
from optical_networking_gym.optical.kernels import multiband_kernel, qot_kernel
from optical_networking_gym.optical.multiband_engine import build_line_model

RESULTS_DIR = Path(__file__).resolve().parent / "results"
LINKS = 3
SPAN_LENGTH_KM = 80.0
LOSS_DB_PER_KM = 0.2
WIDTH = 4  # slots of the candidate and of the interferers
PHI = 17.0 / 25.0  # 16QAM
PLANS = (BandPlan.c(), BandPlan.c_l(), BandPlan.c_l_s(), BandPlan.c_l_s_wide())


def best_time(function: Callable[[], object], repeats: int) -> float:
    """Best time of one call (s)."""
    function()
    best = math.inf
    for _ in range(repeats):
        start = time.perf_counter()
        function()
        best = min(best, time.perf_counter() - start)
    return best


def line_model(plan: BandPlan, cfm2: bool) -> multiband_kernel.LineModel:
    positions = plan.frequency_start + 0.5 * plan.slot_bandwidth * np.arange(2 * plan.num_slots + 1)
    return build_line_model(
        FibreModel(), positions, frequency_min=plan.frequency_start, frequency_max=plan.frequency_end, cfm2=cfm2
    )


def span_groups(spans: int) -> multiband_kernel.SpanGroups:
    loss = LOSS_DB_PER_KM * math.log(10.0) / 10.0 / 1e3
    return multiband_kernel.SpanGroups(
        np.zeros(spans, dtype=np.intp),
        SPAN_LENGTH_KM * np.arange(spans),
        [loss],
        [SPAN_LENGTH_KM * 1e3],
        [1.0],
        [1.0],
        [[2.8 * spans]],
    )


def link_state(line: multiband_kernel.LineModel, starts: np.ndarray, spans: int, slot: float) -> multiband_kernel.LinkState:
    count = starts.shape[0]
    return multiband_kernel.LinkState(
        line,
        span_groups(spans),
        np.arange(1, count + 1),
        2 * starts + WIDTH,
        np.full(count, WIDTH * slot),
        np.full(count, 1e-3),
        np.full(count, PHI),
        np.zeros(count),
    )


def candidate_times(interferers: int, spans: int, cfm2: bool, repeats: int) -> tuple[float, float]:
    """Time per candidate (s) of the single-band and the multi-band kernel."""
    plan = PLANS[-1]
    slot = plan.slot_bandwidth
    rng = np.random.default_rng(1)
    grid = np.arange(0, plan.num_slots - WIDTH, WIDTH + 1)
    starts = [np.sort(rng.choice(grid, interferers, replace=False)) for _ in range(LINKS)]
    candidates = np.arange(0, 400, 2, dtype=np.int32)
    n_spans, n_running = LINKS * spans, LINKS * interferers
    options = {
        "current_service_id": 0,
        "service_num_slots": WIDTH,
        "launch_power": 1e-3,
        "threshold": 10.0,
        "cut_phi": PHI,
    }

    def single_band() -> object:
        return qot_kernel.summarize_candidate_starts(
            np.arange(0, n_spans + 1, spans, dtype=np.int32),
            np.full(n_spans, SPAN_LENGTH_KM),
            np.full(n_spans, LOSS_DB_PER_KM / (20.0 * math.log10(math.e) * 1e3)),
            np.full(n_spans, 2.8),
            np.arange(0, n_running + 1, interferers, dtype=np.int32),
            np.arange(1, n_running + 1, dtype=np.int32),
            plan.frequency_start + slot * (np.concatenate(starts) + WIDTH / 2),
            np.full(n_running, WIDTH * slot),
            np.full(n_running, PHI),
            candidates,
            frequency_start=plan.frequency_start,
            frequency_slot_bandwidth=slot,
            include_nli=True,
            running_launch_powers=np.full(n_running, 1e-3),
            interferer_psd_actual=True,
            cfm2=cfm2,
            running_rho=np.full(n_spans * interferers, 0.7) if cfm2 else None,
            **options,
        )

    line = line_model(plan, cfm2)
    links = [link_state(line, values, spans, slot) for values in starts]
    link_start_km = SPAN_LENGTH_KM * spans * np.arange(LINKS)

    def multi_band() -> object:
        return multiband_kernel.summarize_candidate_starts(
            line, links, link_start_km, candidates, bandwidth=WIDTH * slot, **options
        )

    count = candidates.shape[0]
    return best_time(single_band, repeats) / count, best_time(multi_band, repeats) / count


def refresh_time(plan: BandPlan, spans: int, cfm2: bool, repeats: int) -> tuple[int, float]:
    """Lightpaths on a full link and the time (s) of its refresh."""
    line = line_model(plan, cfm2)
    starts = np.concatenate([np.arange(band.slot_start, band.slot_end - WIDTH, WIDTH + 1) for band in plan.bands])
    return starts.shape[0], best_time(
        lambda: link_state(line, starts, spans, plan.slot_bandwidth), max(repeats, 20)
    )


def main(argv: Sequence[str] | None = None) -> Path:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--interferers", nargs="+", type=int, default=[30, 60, 120], help="per link")
    parser.add_argument("--spans", nargs="+", type=int, default=[1, 8], help="per link")
    parser.add_argument("--repeats", type=int, default=15)
    parser.add_argument("--output", type=Path, default=RESULTS_DIR / "kernel_benchmark.csv")
    args = parser.parse_args(argv)
    for module in (multiband_kernel, qot_kernel):
        if not module.__file__.endswith((".so", ".pyd")):
            print(f"warning: {module.__name__} is not compiled")

    rows: list[dict[str, object]] = []
    print(f"Time per candidate, {LINKS} links [us]")
    print(f"{'correction':<12}{'spans':>6}{'interferers':>13}{'single-band':>13}{'multi-band':>12}{'ratio':>8}")
    for cfm2 in (False, True):
        correction = "cfm2" if cfm2 else "gn"
        for spans in args.spans:
            for interferers in args.interferers:
                single, multi = candidate_times(interferers, spans, cfm2, args.repeats)
                print(
                    f"{correction:<12}{spans:>6}{interferers:>13}{single * 1e6:>13.2f}{multi * 1e6:>12.2f}"
                    f"{multi / single:>8.2f}"
                )
                for name, value in (("single-band", single), ("multi-band", multi)):
                    rows.append(
                        {
                            "kernel": name, "correction": correction, "plan": PLANS[-1].name, "spans_per_link": spans,
                            "interferers_per_link": interferers, "time_us": value * 1e6,
                        }
                    )  # fmt: skip

    print(f"\nRefresh of a full link of {max(args.spans)} spans [us]")
    for plan in PLANS:
        for cfm2 in (False, True):
            correction = "cfm2" if cfm2 else "gn"
            count, elapsed = refresh_time(plan, max(args.spans), cfm2, args.repeats)
            print(f"{plan.name:<12}{correction:<6}{count:>5} lightpaths{elapsed * 1e6:>9.1f}")
            rows.append(
                {
                    "kernel": "link refresh", "correction": correction, "plan": plan.name,
                    "spans_per_link": max(args.spans), "interferers_per_link": count, "time_us": elapsed * 1e6,
                }
            )  # fmt: skip

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f"\nBenchmark saved to {args.output}")
    return args.output


if __name__ == "__main__":
    main()
