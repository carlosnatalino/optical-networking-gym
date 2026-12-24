"""Speed guards of the multi-core model: the crosstalk must cost far less than the NLI it
adds to, and refreshing the state of a link much less than evaluating a few candidates.

Timings are relative (same process, same sizes, best of N), so the guards do not depend on
the machine. They only run against the compiled kernels.
"""

from __future__ import annotations

from collections.abc import Callable
import math
import time

import numpy as np
import pytest

from optical_networking_gym import CoreLayout
from optical_networking_gym.optical.kernels import crosstalk_kernel, qot_kernel

pytestmark = pytest.mark.skipif(
    not all(kernel.__file__.endswith((".so", ".pyd")) for kernel in (crosstalk_kernel, qot_kernel)),
    reason="speed guard needs the compiled kernels",
)

# Same sizes as test_qot_kernel_speed.py: 3 links of 8 spans, 60 interferers per link and
# core, every second start slot of a grid of 320 slots.
N_LINKS, SPANS_PER_LINK, RUNNING_PER_LINK, SLOTS, WIDTH = 3, 8, 60, 320, 4
STARTS = np.arange(0, 316, 2, dtype=np.int32)
SLOT = 12.5e9


def _best_time(function: Callable[[], object], repeats: int, inner: int) -> float:
    function()
    best = math.inf
    for _ in range(repeats):
        start = time.perf_counter()
        for _ in range(inner):
            function()
        best = min(best, (time.perf_counter() - start) / inner)
    return best


def _crosstalk(layout: CoreLayout) -> tuple[crosstalk_kernel.CrosstalkKernel, np.ndarray]:
    neighbours = [layout.neighbours(core) for core in range(layout.num_cores)]
    kernel = crosstalk_kernel.CrosstalkKernel(
        np.full(N_LINKS, 8e-4),
        np.zeros(N_LINKS),
        np.cumsum([0, *map(len, neighbours)]),
        [other for cores in neighbours for other in cores],
        np.ones(sum(map(len, neighbours))),
        np.ones(2 * SLOTS + 1),
    )
    power = np.random.default_rng(1).random((N_LINKS, layout.num_cores * SLOTS)) * 1e-3
    power[power < 4e-4] = 0.0
    for link in range(N_LINKS):
        kernel.refresh_link(link, power[link], False)
    return kernel, power


def _nli_batch(candidate_nsr: np.ndarray | None = None) -> Callable[[], object]:
    rng = np.random.default_rng(3)
    n_spans, n_running = N_LINKS * SPANS_PER_LINK, N_LINKS * RUNNING_PER_LINK
    slots = np.concatenate(
        [rng.choice(np.arange(0, 310, 5), RUNNING_PER_LINK, replace=False) for _ in range(N_LINKS)]
    )
    arguments = (
        np.arange(0, n_spans + 1, SPANS_PER_LINK, dtype=np.int32),
        np.full(n_spans, 80.0),
        np.full(n_spans, 0.2 / (20 * math.log10(math.e) * 1e3)),
        np.full(n_spans, 3.0),
        np.arange(0, n_running + 1, RUNNING_PER_LINK, dtype=np.int32),
        np.arange(100, 100 + n_running, dtype=np.int32),
        191.7e12 + SLOT * (slots + WIDTH / 2),
        np.full(n_running, WIDTH * SLOT),
        np.full(n_running, 17 / 25),
        STARTS,
    )
    return lambda: qot_kernel.summarize_candidate_starts(
        *arguments,
        current_service_id=0,
        frequency_start=191.7e12,
        frequency_slot_bandwidth=SLOT,
        service_num_slots=WIDTH,
        launch_power=1e-3,
        threshold=10.0,
        include_nli=True,
        candidate_nsr=candidate_nsr,
    )


@pytest.mark.parametrize("cores", [7, 19])
def test_crosstalk_costs_far_less_than_the_nli(cores: int) -> None:
    """Centre core, i.e. six neighbours on each link. Measured: about 1.5 % of the NLI."""
    kernel, _ = _crosstalk(CoreLayout.resolve(cores))
    links, core_path = np.arange(N_LINKS), np.full(N_LINKS, cores - 1)
    nli = _best_time(_nli_batch(), repeats=7, inner=3)
    mean = _best_time(
        lambda: kernel.mean_crosstalk(links, core_path, STARTS, WIDTH, 1e-3), repeats=20, inner=20
    )
    peak = _best_time(
        lambda: kernel.peak_crosstalk(links, core_path, STARTS, WIDTH), repeats=20, inner=20
    )
    assert mean <= 0.1 * nli, f"{mean * 1e6:.1f} us vs {nli * 1e6:.1f} us"
    assert peak <= 0.25 * nli, f"{peak * 1e6:.1f} us vs {nli * 1e6:.1f} us"


def test_the_noise_term_does_not_slow_the_batch_kernel_down() -> None:
    plain = _best_time(_nli_batch(), repeats=9, inner=3)
    noisy = _best_time(_nli_batch(np.full(STARTS.shape[0], 1e-3)), repeats=9, inner=3)
    assert noisy <= 1.25 * plain, f"{noisy * 1e3:.3f} ms vs {plain * 1e3:.3f} ms"


def test_link_refresh_is_cheap() -> None:
    """A link is refreshed once per change of its lightpaths. Even with 19 cores it costs
    less than the NLI of a dozen candidates on the route."""
    kernel, power = _crosstalk(CoreLayout.resolve(19))
    per_candidate = _best_time(_nli_batch(), repeats=7, inner=3) / STARTS.shape[0]
    refresh = _best_time(lambda: kernel.refresh_link(1, power[1], False), repeats=20, inner=50)
    assert refresh <= 12 * per_candidate, (
        f"{refresh * 1e6:.1f} us vs {per_candidate * 1e6:.1f} us per candidate"
    )
