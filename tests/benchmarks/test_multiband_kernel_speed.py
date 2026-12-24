"""Speed guards of the multi-band kernel.

Timings are relative to the single-band kernel (same process, same sizes, best
of N), except for the link refresh, whose bound is far above what a compiled
kernel needs on any machine. They only run against the compiled kernels.
"""

from __future__ import annotations

from collections.abc import Callable
import math
import time

import numpy as np
import pytest

from optical_networking_gym import BandPlan, FibreModel
from optical_networking_gym.optical.kernels import multiband_kernel, qot_kernel
from optical_networking_gym.optical.multiband_engine import build_line_model

pytestmark = pytest.mark.skipif(
    not all(kernel.__file__.endswith((".so", ".pyd")) for kernel in (multiband_kernel, qot_kernel)),
    reason="speed guard needs the compiled kernels",
)

PLAN = BandPlan.c_l_s_wide()
SLOT = PLAN.slot_bandwidth
LOSS_DB_PER_KM = 0.2
# Same sizes as tests/benchmarks/test_qot_kernel_speed.py: 3 links, 60
# interferers per link and every second start slot of 320.
N_LINKS, RUNNING_PER_LINK, WIDTH = 3, 60, 4
STARTS = np.arange(0, 316, 2, dtype=np.int32)
MAX_SLOWDOWN = 1.5


def _best_time(function: Callable[[], object], repeats: int, inner: int) -> float:
    function()
    best = math.inf
    for _ in range(repeats):
        start = time.perf_counter()
        for _ in range(inner):
            function()
        best = min(best, (time.perf_counter() - start) / inner)
    return best


def _line(cfm2: bool) -> multiband_kernel.LineModel:
    grid = PLAN.frequency_start + 0.5 * SLOT * np.arange(2 * PLAN.num_slots + 1)
    return build_line_model(
        FibreModel(), grid, frequency_min=PLAN.frequency_start, frequency_max=PLAN.frequency_end, cfm2=cfm2
    )


def _spans(count: int) -> multiband_kernel.SpanGroups:
    loss = LOSS_DB_PER_KM * math.log(10) / 10 / 1e3
    return multiband_kernel.SpanGroups(
        np.zeros(count, dtype=np.intp), 80.0 * np.arange(count), [loss], [80e3], [1.0], [1.0], [[3.0 * count]]
    )


@pytest.mark.parametrize("cfm2", [False, True], ids=["gn", "cfm2"])
@pytest.mark.parametrize("spans_per_link", [1, 8])
def test_candidate_evaluation_is_not_slower_than_the_single_band_kernel(spans_per_link: int, cfm2: bool) -> None:
    rng = np.random.default_rng(3)
    n_spans, n_running = N_LINKS * spans_per_link, N_LINKS * RUNNING_PER_LINK
    slots = np.stack([rng.choice(np.arange(0, 310, 5), RUNNING_PER_LINK, replace=False) for _ in range(N_LINKS)])
    phi = 17 / 25

    def single_band() -> object:
        return qot_kernel.summarize_candidate_starts(
            np.arange(0, n_spans + 1, spans_per_link, dtype=np.int32),
            np.full(n_spans, 80.0),
            np.full(n_spans, LOSS_DB_PER_KM / (20 * math.log10(math.e) * 1e3)),
            np.full(n_spans, 3.0),
            np.arange(0, n_running + 1, RUNNING_PER_LINK, dtype=np.int32),
            np.arange(100, 100 + n_running, dtype=np.int32),
            PLAN.frequency_start + SLOT * (slots.ravel() + WIDTH / 2),
            np.full(n_running, WIDTH * SLOT),
            np.full(n_running, phi),
            STARTS,
            current_service_id=0,
            frequency_start=PLAN.frequency_start,
            frequency_slot_bandwidth=SLOT,
            service_num_slots=WIDTH,
            launch_power=1e-3,
            threshold=10.0,
            include_nli=True,
            running_launch_powers=np.full(n_running, 1e-3),
            interferer_psd_actual=True,
            cfm2=cfm2,
            cut_phi=phi,
            running_rho=np.full(n_spans * RUNNING_PER_LINK, 0.7) if cfm2 else None,
        )

    line = _line(cfm2)
    links = [
        multiband_kernel.LinkState(
            line, _spans(spans_per_link), np.arange(100, 100 + RUNNING_PER_LINK), 2 * row + WIDTH,
            np.full(RUNNING_PER_LINK, WIDTH * SLOT), np.full(RUNNING_PER_LINK, 1e-3), np.full(RUNNING_PER_LINK, phi),
            np.zeros(RUNNING_PER_LINK),
        )
        for row in slots
    ]  # fmt: skip

    def multi_band() -> object:
        return multiband_kernel.summarize_candidate_starts(
            line, links, 80.0 * spans_per_link * np.arange(N_LINKS), STARTS, current_service_id=0,
            service_num_slots=WIDTH, bandwidth=WIDTH * SLOT, launch_power=1e-3, threshold=10.0, cut_phi=phi,
        )  # fmt: skip

    reference = _best_time(single_band, repeats=7, inner=3)
    measured = _best_time(multi_band, repeats=7, inner=3)
    assert measured <= MAX_SLOWDOWN * reference, f"{measured * 1e3:.3f} ms vs {reference * 1e3:.3f} ms"


def test_link_refresh_of_a_fully_loaded_link_is_fast() -> None:
    """Raman solution and NLI weights of 266 channels over 20 THz."""
    slots = np.concatenate([np.arange(band.slot_start, band.slot_end - 5, 6) for band in PLAN.bands])
    count = slots.shape[0]
    line, spans = _line(True), _spans(8)
    arrays = (
        np.arange(count), 2 * slots + 6, np.full(count, 6 * SLOT), np.full(count, 1e-3), np.full(count, 0.68),
        np.zeros(count),
    )  # fmt: skip
    elapsed = _best_time(lambda: multiband_kernel.LinkState(line, spans, *arrays), repeats=20, inner=5)
    assert elapsed < 0.5e-3, f"{elapsed * 1e6:.0f} us"


def test_infeasible_candidates_are_discarded_early() -> None:
    """A candidate that fails without cross-channel interference does not pay
    for the loop over the interferers."""
    line = _line(True)
    rng = np.random.default_rng(1)
    slots = np.sort(rng.choice(np.arange(0, 480, 2), 200, replace=False))
    link = multiband_kernel.LinkState(
        line, _spans(8), np.arange(200), 2 * slots + 1, np.full(200, SLOT), np.full(200, 1e-4), np.ones(200), np.zeros(200)
    )
    options = {
        "current_service_id": -5, "service_num_slots": 4, "bandwidth": 4 * SLOT, "launch_power": 1e-3, "cut_phi": 1.0,
        "threshold": 60.0,
    }  # fmt: skip
    arguments = (line, [link], np.zeros(1), STARTS)
    full = _best_time(lambda: multiband_kernel.summarize_candidate_starts(*arguments, **options), 10, 5)
    lazy = _best_time(lambda: multiband_kernel.first_feasible_start(*arguments, **options), 10, 5)
    assert lazy < 0.5 * full, f"{lazy * 1e6:.0f} us vs {full * 1e6:.0f} us"
