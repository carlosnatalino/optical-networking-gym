"""The compiled kernels of the multi-core model against their pure-Python twins and against
a direct evaluation of the crosstalk sum."""

from __future__ import annotations

import importlib.util
import math
from pathlib import Path
from types import ModuleType

import numpy as np
import pytest

from optical_networking_gym import CoreLayout
from optical_networking_gym.optical.kernels import allocation_kernel, crosstalk_kernel, qot_kernel

KERNEL_DIR = (
    Path(__file__).resolve().parents[2] / "src" / "optical_networking_gym" / "optical" / "kernels"
)


def _twin(name: str) -> ModuleType:
    spec = importlib.util.spec_from_file_location(f"{name}_python_twin", KERNEL_DIR / f"{name}.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


LINKS, SLOTS = 5, 40


def _network(layout: CoreLayout, seed: int) -> tuple[tuple[np.ndarray, ...], np.ndarray]:
    """Constructor arguments of the kernel and the power of every slot of every link."""
    rng = np.random.default_rng(seed)
    neighbours = [layout.neighbours(core) for core in range(layout.num_cores)]
    arguments = (
        1e-6 * rng.uniform(50.0, 900.0, LINKS),
        1e-6 * rng.uniform(0.0, 20.0, LINKS),
        np.cumsum([0, *map(len, neighbours)]),
        np.array([other for cores in neighbours for other in cores], dtype=np.int32),
        np.array(
            [
                layout.adjacency[core][other]
                for core, cores in enumerate(neighbours)
                for other in cores
            ]
        ),
        10.0 ** rng.uniform(-0.3, 0.3, 2 * SLOTS + 1),
    )
    lit = rng.random((LINKS, layout.num_cores * SLOTS)) < 0.6
    return arguments, np.where(lit, 1e-3 * rng.uniform(0.1, 2.0, lit.shape), 0.0)


LAYOUTS = [
    CoreLayout.resolve(7),
    CoreLayout.resolve(19),
    CoreLayout.resolve([[0, 1.0, 0.25], [1.0, 0, 0], [0.25, 0, 0]]),
]


@pytest.mark.parametrize("layout", LAYOUTS, ids=str)
@pytest.mark.parametrize("count_slots", [False, True], ids=["power", "slots"])
def test_compiled_kernel_matches_twin_and_direct_sum(layout: CoreLayout, count_slots: bool) -> None:
    arguments, power = _network(layout, seed=5)
    kernels = [
        module.CrosstalkKernel(*arguments)
        for module in (crosstalk_kernel, _twin("crosstalk_kernel"))
    ]
    for kernel in kernels:
        assert (kernel.num_links, kernel.num_cores, kernel.num_slots) == (
            LINKS,
            layout.num_cores,
            SLOTS,
        )
        for link in range(LINKS):
            kernel.refresh_link(link, power[link], count_slots)
    np.testing.assert_allclose(kernels[0].cumulative, kernels[1].cumulative, rtol=1e-12)

    fibre, device, _, _, _, factor = arguments
    adjacency = np.array(layout.adjacency)
    density = (power > 0.0).astype(float) if count_slots else power
    density = density.reshape(LINKS, layout.num_cores, SLOTS)
    rng = np.random.default_rng(1)
    for width in (1, 3, 8):
        links = rng.permutation(LINKS)[:3]
        cores = rng.integers(0, layout.num_cores, 3)
        starts = np.arange(SLOTS - width + 1)
        signal = 2.5e-3
        mean = [kernel.mean_crosstalk(links, cores, starts, width, signal) for kernel in kernels]
        peak = [kernel.peak_crosstalk(links, cores, starts, width) for kernel in kernels]
        np.testing.assert_allclose(mean[0], mean[1], rtol=1e-12)
        np.testing.assert_allclose(peak[0], peak[1], rtol=1e-12)

        for start in starts:
            coupling = fibre[links] * factor[2 * start + width] + device[links]
            around = np.stack(
                [
                    adjacency[core] @ density[link, :, start : start + width]
                    for link, core in zip(links, cores)
                ]
            )
            assert mean[0][start] == pytest.approx(
                coupling @ around.sum(axis=1) / signal, rel=1e-11
            )
            lit = np.stack(
                [
                    adjacency[core] @ (density[link, :, start : start + width] > 0)
                    for link, core in zip(links, cores)
                ]
            )
            assert peak[0][start] == pytest.approx(coupling @ lit.max(axis=1), rel=1e-12)


def test_a_dark_neighbourhood_causes_exactly_no_crosstalk() -> None:
    arguments, power = _network(LAYOUTS[0], seed=2)
    power[:, 10:20] = 0.0  # core 0
    power[:, 5 * SLOTS + 10 : 5 * SLOTS + 20] = 0.0  # core 5
    power[:, 1 * SLOTS + 10 : 1 * SLOTS + 20] = 0.0
    power[:, 6 * SLOTS + 10 : 6 * SLOTS + 20] = 0.0
    kernel = crosstalk_kernel.CrosstalkKernel(*arguments)
    for link in range(LINKS):
        kernel.refresh_link(link, power[link], False)
    # Core 0 has neighbours 1, 5 and 6, all dark in slots 10 to 19.
    assert kernel.mean_crosstalk([0, 1], [0, 0], [10, 16], 4, 1e-3).tolist() == [0.0, 0.0]
    assert kernel.peak_crosstalk([0, 1], [0, 0], [10, 16], 4).tolist() == [0.0, 0.0]


def test_light_all() -> None:
    arguments, _ = _network(LAYOUTS[0], seed=2)
    for module in (crosstalk_kernel, _twin("crosstalk_kernel")):
        kernel = module.CrosstalkKernel(*arguments)
        kernel.light_all()
        mean = kernel.mean_crosstalk([2], [6], [4], 5, 5.0)
        assert mean[0] == pytest.approx(
            6 * (arguments[0][2] * arguments[5][13] + arguments[1][2]), rel=1e-12
        )
        assert kernel.peak_crosstalk([2], [6], [4], 5)[0] == pytest.approx(mean[0], rel=1e-12)


@pytest.mark.parametrize(
    "module", [crosstalk_kernel, _twin("crosstalk_kernel")], ids=["compiled", "twin"]
)
def test_kernel_checks_its_arguments(module: ModuleType) -> None:
    arguments, power = _network(LAYOUTS[0], seed=2)
    kernel = module.CrosstalkKernel(*arguments)
    with pytest.raises(IndexError, match="unknown link"):
        kernel.refresh_link(LINKS, power[0], False)
    with pytest.raises(ValueError, match="every slot"):
        kernel.refresh_link(0, power[0][:-1], False)
    with pytest.raises(IndexError, match="unknown link"):
        kernel.mean_crosstalk([LINKS], [0], [0], 1, 1.0)
    with pytest.raises(IndexError, match="unknown core"):
        kernel.mean_crosstalk([0], [7], [0], 1, 1.0)
    with pytest.raises(ValueError, match="one core per link"):
        kernel.peak_crosstalk([0, 1], [0], [0], 1)
    for start, width in ((-1, 1), (SLOTS - 1, 2), (0, 0)):
        with pytest.raises(ValueError, match="inside the grid"):
            kernel.mean_crosstalk([0], [0], [start], width, 1.0)
    for index, bad in ((1, arguments[1][:-1]), (4, arguments[4][:-1]), (5, arguments[5][:-1])):
        broken = list(arguments)
        broken[index] = bad
        with pytest.raises(ValueError, match="must"):
            module.CrosstalkKernel(*broken)


@pytest.mark.parametrize("required", [1, 2, 5, 9, 12])
def test_candidate_starts_with_segments(required: int) -> None:
    """Every segment is searched as a grid of its own, by both kernels."""
    twin = _twin("allocation_kernel")
    rng = np.random.default_rng(required)
    lengths = [12, 1, 20, 9, 12]
    ends = np.cumsum(lengths)
    for density in (0.0, 0.1, 0.4):
        free = rng.random(ends[-1]) >= density
        expected = np.concatenate(
            [
                allocation_kernel.candidate_starts_array(free[end - length : end], required)
                + (end - length)
                for end, length in zip(ends, lengths)
            ]
        )
        compiled = allocation_kernel.candidate_starts_array(free, required, ends)
        np.testing.assert_array_equal(compiled, expected)
        np.testing.assert_array_equal(twin.candidate_starts_array(free, required, ends), expected)
        # One segment is the plain search.
        whole = np.array([ends[-1]])
        plain = allocation_kernel.candidate_starts_array(free, required)
        np.testing.assert_array_equal(
            allocation_kernel.candidate_starts_array(free, required, whole), plain
        )
        np.testing.assert_array_equal(twin.candidate_starts_array(free, required), plain)


def test_candidate_starts_reject_inconsistent_segments() -> None:
    for module in (allocation_kernel, _twin("allocation_kernel")):
        for ends in ([5], []):
            with pytest.raises(ValueError, match="last segment"):
                module.candidate_starts_array(
                    np.ones(8, dtype=np.bool_), 2, np.array(ends, dtype=np.int32)
                )


def test_candidate_nsr_of_the_qot_kernel() -> None:
    """The per-candidate noise term adds to 1/GSNR, in both kernels, and its absence (or
    zeros) leaves every result bit-identical."""
    twin = _twin("qot_kernel")
    alpha = 0.2 / (20 * math.log10(math.e) * 1e3)
    starts = np.arange(0, 60, 3, dtype=np.int32)
    running = 12

    def call(module: ModuleType, **options: object) -> tuple[np.ndarray, ...]:
        return module.summarize_candidate_starts(
            np.array([0, 2, 5], dtype=np.int32),
            np.full(5, 80.0),
            np.full(5, alpha),
            np.full(5, 2.8),
            np.array([0, running // 2, running], dtype=np.int32),
            np.arange(1, running + 1, dtype=np.int32),
            191.7e12 + 12.5e9 * (70.0 + 5 * np.arange(running)),
            np.full(running, 50e9),
            np.full(running, 0.68),
            starts,
            current_service_id=0,
            frequency_start=191.7e12,
            frequency_slot_bandwidth=12.5e9,
            service_num_slots=4,
            launch_power=1e-3,
            threshold=12.0,
            include_nli=True,
            extra_nsr=1e-3,
            **options,
        )

    noise = np.linspace(0.0, 2e-2, starts.shape[0])
    plain = call(qot_kernel)
    for zeros in (None, np.zeros(starts.shape[0])):
        for left, right in zip(plain, call(qot_kernel, candidate_nsr=zeros)):
            np.testing.assert_array_equal(left, right)
    noisy = call(qot_kernel, candidate_nsr=noise)
    np.testing.assert_allclose(
        10 ** (-noisy[1] / 10), 10 ** (-plain[1] / 10) + noise * 10**1.2, rtol=1e-12
    )
    np.testing.assert_array_equal(noisy[0], noisy[1] >= 0.0)
    np.testing.assert_array_equal(noisy[2], plain[2])
    for left, right in zip(noisy, call(twin, candidate_nsr=noise)):
        np.testing.assert_allclose(left, right, rtol=1e-12)
    for module in (qot_kernel, twin):
        with pytest.raises(ValueError, match="one entry per candidate"):
            call(module, candidate_nsr=noise[1:])
