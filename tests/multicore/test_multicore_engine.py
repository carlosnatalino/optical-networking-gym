"""QoT of multi-core networks: NLI per core, the ingredients of the crosstalk (overlap,
power, wavelength, margin, loading, devices), thresholds, the invariants that any crosstalk
model must have, and the batch and lazy evaluations against the single one."""

from __future__ import annotations

from dataclasses import replace
import importlib.util
import math
from pathlib import Path

import numpy as np
import pytest

from optical_networking_gym import (
    CoreLayout,
    Modulation,
    MultiCoreFibre,
    QoTEngine,
    SpanUpdate,
)

QPSK = Modulation("QPSK", 2_000.0, 2, minimum_osnr=6.72, inband_xt=-17.0)
QAM16 = Modulation("16QAM", 500.0, 4, minimum_osnr=13.24, inband_xt=-23.0)
QAM64 = Modulation("64QAM", 125.0, 6, minimum_osnr=19.01, inband_xt=-29.0)
FLAT = MultiCoreFibre(7, -55.0, 0.0)  # no dependence on the wavelength
H = 10.0**-5.5  # 1/km


# -- crosstalk ----------------------------------------------------------------------


def test_crosstalk_adds_up_over_links_and_neighbours(make_network) -> None:
    network = make_network(FLAT, links_km=(100.0, 250.0, 40.0))
    path = network.path()
    # Neighbours of core 0: 1, 5 and 6. Core 3 is not adjacent.
    network.light([1], path=network.path(0), first_id=10)
    assert network.xt(0, path=path) == pytest.approx(H * 100.0, rel=1e-12)
    network.light([5], path=network.path(1, 2), first_id=20)
    assert network.xt(0, path=path) == pytest.approx(H * (100.0 + 290.0), rel=1e-12)
    network.light([6], path=path, first_id=30)
    network.light([3], path=path, first_id=40)
    assert network.xt(0, path=path) == pytest.approx(H * (100.0 + 290.0 + 390.0), rel=1e-12)
    # The parts of the route add up to the route.
    parts = sum(network.xt(0, path=network.path(link)) for link in range(3))
    assert network.xt(0, path=path) == pytest.approx(parts, rel=1e-12)


@pytest.mark.parametrize(("neighbours", "gain_db"), [(3, 4.771), (6, 7.782)])
def test_crosstalk_is_linear_in_length_and_neighbours(
    make_network, neighbours: int, gain_db: float
) -> None:
    core = 0 if neighbours == 3 else 6
    one = make_network(
        MultiCoreFibre([[0, 1], [1, 0]], -55.0, 0.0), links_km=(100.0,), xt_loading="full"
    ).xt()
    for length in (100.0, 300.0):
        network = make_network(FLAT, links_km=(length,))
        network.light(network.config.resolved_multicore_fibre.layout.neighbours(core))
        assert 10 * math.log10(network.xt(core) / (one * length / 100.0)) == pytest.approx(
            gain_db, abs=1e-3
        )


def test_only_the_overlap_couples_and_guard_slots_are_dark(make_network) -> None:
    network = make_network(FLAT)
    network.add(1, 10, 4, service_id=1)  # slots 10 to 13; 14 is its guard slot
    full = H * 100.0
    shares = [network.xt(0, slot, 4) / full for slot in range(5, 17)]
    np.testing.assert_allclose(
        shares, [0, 0, 0.25, 0.5, 0.75, 1, 0.75, 0.5, 0.25, 0, 0, 0], atol=1e-15
    )
    # A wider channel is hit in a quarter of its band only.
    assert network.xt(0, 0, 16) == pytest.approx(full / 4)
    # Two half-overlapping interferers of the same core count as one full one.
    network.add(1, 15, 5, service_id=2)
    assert network.xt(0, 12, 4) == pytest.approx(0.75 * full)


def test_interferer_power_follows_the_nli_option(make_network) -> None:
    """ "cut": all the lightpaths have the density of the channel; "actual": their own."""
    for mode, ratio in (("cut", 1.0), ("actual", (10**0.3 / 8) / (1.0 / 4))):
        network = make_network(FLAT, nli_interferer_psd=mode)
        network.add(1, 0, 8, service_id=1, power_dbm=3.0)
        assert network.xt(0, 0, 4, power_dbm=0.0) == pytest.approx(H * 100.0 * ratio, rel=1e-9)


def test_crosstalk_does_not_depend_on_a_common_power(make_network) -> None:
    network = make_network(FLAT, nli_interferer_psd="actual")
    network.add(1, 0, 4, service_id=1, power_dbm=-2.0)
    low = network.xt(0, 0, 4, power_dbm=-2.0)
    network.state.apply_release(1)
    network.add(1, 0, 4, service_id=1, power_dbm=4.0)
    assert network.xt(0, 0, 4, power_dbm=4.0) == pytest.approx(low, rel=1e-12)


def test_wavelength_slope(make_network) -> None:
    network = make_network(MultiCoreFibre(4, -55.0, 0.12), slots=320, xt_loading="full")
    config = network.config
    for slot in (0, 160, 316):
        candidate = network.candidate(0, slot, 4)
        nm = 299_792_458.0 / candidate.center_frequency * 1e9
        expected = 2 * H * 100.0 * 10 ** (0.12 * (nm - 1550.0) / 10)
        assert network.xt(0, slot, 4) == pytest.approx(expected, rel=1e-12)
    # 4 THz from 1564 nm down to 1532 nm: about 4 dB less crosstalk at high frequencies.
    assert config.frequency_start == pytest.approx(191.69e12, rel=1e-4)
    assert 10 * math.log10(network.xt(0, 0) / network.xt(0, 316)) == pytest.approx(3.79, abs=0.02)


def test_margin(make_network) -> None:
    mean = make_network(FLAT, xt_loading="full").xt()
    margin = make_network(FLAT, xt_loading="full", xt_margin_db=8.0).xt()
    assert 10 * math.log10(margin / mean) == pytest.approx(8.0)


def test_fan_in_out_devices(make_network) -> None:
    """They add a loss before and after the fibre of every span, and a crosstalk per span."""
    options = {"links_km": (160.0,), "span_km": 80.0, "nli_modulation_correction": "gn"}
    bare = make_network(MultiCoreFibre(4, -70.0, 0.0), xt_loading="full", **options)
    devices = make_network(
        MultiCoreFibre(4, -70.0, 0.0, fan_in_out_loss_db=0.5, fan_in_out_xt_db=-50.0),
        xt_loading="full",
        **options,
    )
    assert devices.xt() - bare.xt() == pytest.approx(
        2 * 2 * 1e-5, rel=1e-9
    )  # 2 neighbours, 2 spans
    ase = [
        network.engine.noise_breakdown(
            network.state,
            path=network.path(),
            service_id=0,
            center_frequency=network.candidate().center_frequency,
            bandwidth=50e9,
            launch_power=1e-3,
            cores=0,
        ).link_ase_nsr[0]
        for network in (bare, devices)
    ]
    # The amplifier gain grows by 1 dB (from 16 to 17 dB).
    assert ase[1] / ase[0] == pytest.approx((10**1.7 - 1) / (10**1.6 - 1), rel=1e-9)
    # Their crosstalk is there without any in the fibre.
    alone = make_network(
        MultiCoreFibre(4, None, fan_in_out_xt_db=-50.0), xt_loading="full", **options
    )
    assert alone.xt() == pytest.approx(4e-5, rel=1e-9)


# -- invariants -----------------------------------------------------------------------


def _load(network, seed: int = 3, count: int = 40) -> list[tuple[int, int, int]]:
    """Fill the cores at random; return the placed lightpaths ``(core, slot, width)``."""
    rng = np.random.default_rng(seed)
    placed = []
    links = network.topology.link_count
    for service_id in range(1, count + 1):
        core = int(rng.integers(network.config.num_cores))
        width = int(rng.integers(1, 7))
        slot = int(rng.integers(0, network.config.num_spectrum_resources - width + 1))
        first = int(rng.integers(links))
        path = network.path(*range(first, int(rng.integers(first, links)) + 1))
        try:
            network.add(
                core, slot, width, service_id=service_id, path=path, power_dbm=float(rng.uniform(-3, 3)),
                modulation=(QPSK, QAM16, QAM64)[int(rng.integers(3))],
            )  # fmt: skip
        except ValueError:
            continue
        placed.append((core, slot, width))
    assert len(placed) > 20
    return placed


@pytest.mark.parametrize("correction", ["egn_xci", "cfm2", "gn"])
@pytest.mark.parametrize(
    "fibre", [MultiCoreFibre(4, None), MultiCoreFibre(4, -60.0)], ids=["no_xt", "xt_off"]
)
def test_cores_without_crosstalk_are_independent_fibres(
    make_network, fibre: MultiCoreFibre, correction: str
) -> None:
    """Bit for bit: each core gives the GSNR of a single-core network with its lightpaths."""
    options = {
        "links_km": (120.0, 300.0), "span_km": 80.0, "nli_include_interferers": True, "nli_interferer_psd": "actual",
        "nli_modulation_correction": correction,
    }  # fmt: skip
    loading = "off" if fibre.has_crosstalk else "actual"
    network = make_network(fibre, xt_loading=loading, **options)
    assert network.engine.crosstalk is None
    _load(network)
    for core in range(4):
        single = make_network(None, **options)
        for service_id, service in network.state.active_services_by_id.items():
            if service.cores[0] == core:
                slot = network.config.core_and_slot(service.service_slot_start)[1]
                power = 10 * math.log10(service.launch_power * 1e3)
                single.add(
                    0, slot, service.service_num_slots, service_id=service_id, path=service.path,
                    modulation=service.modulation, power_dbm=power,
                )  # fmt: skip
        for slot in (0, 7, 21, 36):
            for modulation in (QPSK, QAM64):
                assert network.gsnr(core, slot, modulation=modulation) == single.gsnr(
                    0, slot, modulation=modulation
                )


def test_only_the_same_core_interferes_nonlinearly(make_network) -> None:
    network = make_network(MultiCoreFibre(7, None), nli_include_interferers=True)
    empty = network.gsnr(0, 10)
    network.add(1, 5, 4, service_id=1)
    network.add(6, 15, 4, service_id=2)
    assert network.gsnr(0, 10) == empty
    network.add(0, 15, 4, service_id=3)
    assert network.gsnr(0, 10) < empty


def test_one_core_is_the_single_core_engine(make_network) -> None:
    options = {"links_km": (120.0, 300.0), "span_km": 80.0, "nli_include_interferers": True}
    networks = [make_network(fibre, **options) for fibre in (None, 1)]
    for network in networks:
        for service_id, slot in ((1, 0), (2, 8), (3, 20)):
            network.add(0, slot, 4, service_id=service_id)
    for slot in (13, 26, 35):
        summaries = [
            network.engine.summarize_candidate(network.state, network.candidate(0, slot))
            for network in networks
        ]
        assert summaries[0] == summaries[1]
        assert summaries[0].xt_db == -math.inf


def test_worst_case_bounds_the_load_dependent_crosstalk(make_network) -> None:
    options = {"links_km": (120.0, 300.0), "nli_include_interferers": True}
    actual = make_network(FLAT, **options)
    worst = make_network(FLAT, xt_loading="full", **options)
    for network in (actual, worst):
        _load(network)
    for core in range(7):
        for slot in range(0, 37, 3):
            assert worst.xt(core, slot) >= actual.xt(core, slot)
            assert worst.gsnr(core, slot) <= actual.gsnr(core, slot)


def test_worst_case_equals_fully_lit_neighbours(make_network) -> None:
    for core in (0, 6):
        actual, worst = make_network(FLAT), make_network(FLAT, xt_loading="full")
        actual.light(actual.config.resolved_multicore_fibre.layout.neighbours(core))
        assert worst.xt(core, 9) == pytest.approx(actual.xt(core, 9), rel=1e-12)
        assert worst.gsnr(core, 9) == pytest.approx(actual.gsnr(core, 9), rel=1e-12)


def test_a_release_restores_the_neighbours(make_network) -> None:
    network = make_network(
        MultiCoreFibre(7, -50.0), links_km=(120.0, 300.0), nli_interferer_psd="actual"
    )
    _load(network)
    ids = sorted(network.state.active_services_by_id)
    before = {
        service_id: network.engine.recompute_service(network.state, service_id)
        for service_id in ids
    }
    extra = network.add(2, 38, 2, service_id=500, power_dbm=3.0)
    impacted = network.engine.services_impacted_by(network.state, extra)
    after = {
        service_id: network.engine.recompute_service(network.state, service_id)
        for service_id in ids
    }
    changed = {service_id for service_id in ids if after[service_id] != before[service_id]}
    assert changed <= set(impacted)
    assert all(after[service_id].osnr <= before[service_id].osnr for service_id in ids)
    network.state.apply_release(500)
    for service_id in ids:
        assert network.engine.recompute_service(network.state, service_id) == before[service_id]


def test_relabelling_the_cores_does_not_change_the_physics(make_network) -> None:
    layout = CoreLayout.resolve(7)
    order = [3, 6, 0, 5, 1, 4, 2]  # new index -> old index
    shuffled = CoreLayout.resolve(np.array(layout.adjacency)[np.ix_(order, order)])
    options = {
        "links_km": (120.0, 300.0),
        "nli_include_interferers": True,
        "nli_interferer_psd": "actual",
    }
    network = make_network(MultiCoreFibre(layout, -50.0), **options)
    other = make_network(MultiCoreFibre(shuffled, -50.0), **options)
    _load(network)
    for service_id, service in network.state.active_services_by_id.items():
        core, slot = network.config.core_and_slot(service.service_slot_start)
        other.add(
            order.index(core), slot, service.service_num_slots, service_id=service_id, path=service.path,
            modulation=service.modulation, power_dbm=10 * math.log10(service.launch_power * 1e3),
        )  # fmt: skip
    for core in range(7):
        for slot in (0, 11, 30):
            assert other.gsnr(order.index(core), slot) == pytest.approx(
                network.gsnr(core, slot), rel=1e-12
            )


def test_a_route_and_its_reverse_have_the_same_gsnr(make_network) -> None:
    network = make_network(FLAT, links_km=(120.0, 300.0, 90.0), nli_include_interferers=True)
    _load(network)
    forward, backward = network.path(0, 1, 2), network.path(2, 1, 0)
    assert backward.node_indices == tuple(reversed(forward.node_indices))
    for core in (0, 6):
        assert network.gsnr(core, 5, path=forward) == network.gsnr(core, 5, path=backward)


def test_weighted_adjacency_scales_the_crosstalk(make_network) -> None:
    network = make_network(MultiCoreFibre([[0, 1, 0.25], [1, 0, 0], [0.25, 0, 0]], -55.0, 0.0))
    network.light([1], first_id=10)
    strong = network.xt(0)
    network.state.apply_release(10)
    network.light([2], first_id=20)
    assert network.xt(0) == pytest.approx(0.25 * strong)


# -- thresholds -------------------------------------------------------------------------


@pytest.mark.parametrize("constraint", ["noise", "threshold", "noise+threshold"])
def test_xt_constraint(make_network, constraint: str) -> None:
    """The noise lowers the GSNR, the threshold only decides, and both do both."""
    network = make_network(MultiCoreFibre(7, -42.0, 0.0), xt_constraint=constraint)
    dark = network.engine.summarize_candidate(network.state, network.candidate(0, modulation=QAM16))
    network.light([1, 5])  # -42 + 23 dB = -19 dB, above the -23 dB of 16QAM
    lit = network.engine.summarize_candidate(network.state, network.candidate(0, modulation=QAM16))
    assert dark.meets_threshold
    assert dark.xt_db == -math.inf
    assert lit.xt_db == pytest.approx(-42.0 + 10 * math.log10(200.0))
    expected = (
        dark.osnr
        if constraint == "threshold"
        else -10 * math.log10(10 ** (-dark.osnr / 10) + 10 ** (lit.xt_db / 10))
    )
    assert lit.osnr == pytest.approx(expected, rel=1e-12)
    assert lit.xt_margin_db == (
        math.inf if constraint == "noise" else pytest.approx(-23.0 - lit.xt_db)
    )
    assert lit.meets_threshold is (constraint == "noise")
    # QPSK tolerates -17 dB.
    assert network.engine.summarize_candidate(network.state, network.candidate(0)).meets_threshold


def test_threshold_uses_the_worst_slot(make_network) -> None:
    """The threshold-based studies count the lit neighbours of the worst slot of every link,
    not the average over the channel."""
    network = make_network(
        MultiCoreFibre(7, -42.0, 0.0), links_km=(100.0, 100.0), xt_constraint="threshold"
    )
    network.add(1, 0, 4, service_id=1, path=network.path(0))
    network.add(5, 3, 4, service_id=2, path=network.path(0))
    network.add(6, 7, 4, service_id=3, path=network.path(1))
    summary = network.engine.summarize_candidate(network.state, network.candidate(0, 0, 8))
    unit = 10**-4.2 * 100.0
    assert 10 ** (summary.xt_db / 10) == pytest.approx(unit * (8 / 8 + 1 / 8))  # overlap
    peak = 10 ** ((QPSK.inband_xt - summary.xt_margin_db) / 10)
    assert peak == pytest.approx(unit * (2 + 1))  # two neighbours in slot 3, one in slot 7


@pytest.mark.parametrize("loading", ["actual", "full"])
def test_threshold_with_a_reach_table(make_network, loading: str) -> None:
    network = make_network(
        MultiCoreFibre(7, -42.0, 0.0),
        links_km=(300.0,),
        qot_constraint="DIST",
        xt_constraint="threshold",
        xt_loading=loading,
    )
    network.light([1])
    engine, state = network.engine, network.state

    def feasible(core: int, modulation: Modulation) -> bool:
        candidate = network.candidate(core, modulation=modulation)
        starts = np.array([candidate.service_slot_start])
        by_batch = engine.meets_xt_threshold(
            state,
            path=candidate.path,
            modulation=modulation,
            service_num_slots=4,
            candidate_starts=starts,
        )
        reach = candidate.path.length_km <= modulation.maximum_length
        by_result = engine.evaluate_candidate(state, candidate).meets_threshold
        assert by_result == (bool(by_batch[0]) and reach)
        return by_result

    # One lit neighbour: -42 + 24.8 = -17.2 dB, below the -17 dB of QPSK.
    assert feasible(0, QPSK) is (loading == "actual")
    assert feasible(3, QPSK) is (loading == "actual")  # no lit neighbour, three in the worst case
    assert feasible(3, QAM16) is (loading == "actual")
    assert feasible(0, QAM16) is False
    assert feasible(3, QAM64) is False  # beyond its reach


def test_without_threshold_every_crosstalk_is_accepted(make_network) -> None:
    network = make_network(MultiCoreFibre(7, -20.0), qot_constraint="DIST")
    network.light([1, 5, 6])
    candidate = network.candidate(0)
    assert network.engine.evaluate_candidate(network.state, candidate).meets_threshold
    assert network.engine.candidate_xt_db(network.state, candidate) > 0.0


# -- evaluation paths ----------------------------------------------------------------------


OPTIONS = {
    "default": {},
    "actual": {"nli_interferer_psd": "actual"},
    "cfm2": {"nli_modulation_correction": "cfm2", "nli_interferer_psd": "actual"},
    "coherent": {"nli_coherence_epsilon": 0.05, "roadm_add_osnr_db": 35.0},
    "threshold": {"xt_constraint": "threshold"},
    "both_full": {"xt_constraint": "noise+threshold", "xt_loading": "full"},
}


@pytest.mark.parametrize("options", OPTIONS.values(), ids=OPTIONS)
def test_batch_lazy_and_single_evaluations_agree(make_network, options: dict[str, object]) -> None:
    network = make_network(
        MultiCoreFibre(7, -45.0),
        links_km=(120.0, 300.0),
        span_km=80.0,
        slots=30,
        nli_include_interferers=True,
        **options,
    )
    _load(network)
    engine, state, path = network.engine, network.state, network.path()
    starts = np.arange(network.config.slots_per_link)
    starts = starts[starts % 30 <= 26]
    np.random.default_rng(0).shuffle(starts)
    for modulation in (QPSK, QAM16):
        common = {
            "state": state, "service_id": 0, "path": path, "modulation": modulation, "service_num_slots": 4,
        }  # fmt: skip
        batch = engine.summarize_candidate_starts(candidate_starts=starts, **common)
        singles = [
            engine.summarize_candidate_at(service_slot_start=int(start), **common)
            for start in starts
        ]
        together = engine.summarize_candidates_at(
            state=state,
            service_id=0,
            path=path,
            candidates=[(modulation, int(start), 4) for start in starts],
        )
        assert together == singles
        np.testing.assert_array_equal(batch.osnr_margin, [single.osnr_margin for single in singles])
        np.testing.assert_array_equal(batch.nli_share, [single.nli_share for single in singles])
        np.testing.assert_array_equal(
            batch.meets_threshold, [single.meets_threshold for single in singles]
        )
        for index, single in enumerate(singles[:5]):
            candidate = network.candidate(
                *network.config.core_and_slot(int(starts[index])), modulation=modulation
            )
            assert engine.summarize_candidate(state, candidate) == single
            result = engine.evaluate_candidate(state, candidate)
            assert (result.osnr, result.xt_db, result.meets_threshold) == (
                single.osnr, single.xt_db, single.meets_threshold,
            )  # fmt: skip

        for margin in (0.0, 1.5):
            feasible = [
                int(start)
                for start, single in zip(starts, singles)
                if single.osnr_margin >= margin and single.xt_margin_db >= 0.0
            ]
            found = engine.first_feasible_start(
                candidate_starts=starts, extra_margin_db=margin, **common
            )
            assert found == (feasible[0] if feasible else None)


@pytest.mark.parametrize("options", OPTIONS.values(), ids=OPTIONS)
def test_engine_with_the_python_kernels(
    make_network, monkeypatch: pytest.MonkeyPatch, options: dict[str, object]
) -> None:
    """The whole model gives the same GSNR and crosstalk without the compiled kernels."""
    kernels = Path(__file__).resolve().parents[2] / "src/optical_networking_gym/optical/kernels"

    def twin(name: str):
        spec = importlib.util.spec_from_file_location(f"{name}_twin", kernels / f"{name}.py")
        assert spec is not None and spec.loader is not None
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return module

    def evaluate() -> list[np.ndarray]:
        network = make_network(
            MultiCoreFibre(7, -45.0, fan_in_out_loss_db=0.3, fan_in_out_xt_db=-50.0),
            links_km=(120.0, 300.0),
            span_km=80.0,
            slots=24,
            nli_include_interferers=True,
            **options,
        )
        _load(network)
        starts = np.array([start for start in range(7 * 24) if start % 24 <= 20])
        batch = network.engine.summarize_candidate_starts(
            state=network.state, service_id=0, path=network.path(), modulation=QPSK, service_num_slots=4,
            candidate_starts=starts,
        )  # fmt: skip
        updates = [
            network.engine.recompute_service(network.state, service_id)
            for service_id in sorted(network.state.active_services_by_id)
        ]
        return [
            batch.osnr_margin,
            batch.meets_threshold.astype(float),
            np.array(
                [[update.osnr, update.nli, update.xt_db, update.xt_margin_db] for update in updates]
            ),
        ]

    compiled = evaluate()
    for module, names in (
        ("crosstalk", ("CrosstalkKernel",)),
        ("qot_engine", ("path_noise", "summarize_candidate_starts")),
    ):
        source = twin("crosstalk_kernel" if module == "crosstalk" else "qot_kernel")
        for name in names:
            monkeypatch.setattr(
                f"optical_networking_gym.optical.{module}.{name}", getattr(source, name)
            )
    for left, right in zip(compiled, evaluate()):
        np.testing.assert_allclose(left, right, rtol=1e-12)


def test_first_feasible_start_discards_hopeless_formats(
    make_network, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A format that the dark fibre cannot carry costs one small batch, not every slot."""
    network = make_network(FLAT, links_km=(900.0,), slots=320, nli_include_interferers=True)
    evaluated = []
    original = QoTEngine._run_batch_kernel

    def counting(self, prepared, **options):
        evaluated.append(options["starts"].shape[0])
        return original(self, prepared, **options)

    monkeypatch.setattr(QoTEngine, "_run_batch_kernel", counting)
    common = {
        "state": network.state, "service_id": 0, "path": network.path(), "service_num_slots": 4,
        "candidate_starts": np.arange(0, 317),
    }  # fmt: skip
    assert network.engine.first_feasible_start(modulation=QAM64, **common) is None
    assert sum(evaluated) <= 5
    evaluated.clear()
    assert network.engine.first_feasible_start(modulation=QPSK, **common) == 0
    assert sum(evaluated) <= 4
    assert (
        network.engine.first_feasible_start(modulation=QPSK, **{**common, "candidate_starts": []})
        is None
    )


def test_first_feasible_start_with_a_reach_table(make_network) -> None:
    for constraint, expected in (("noise", 0), ("threshold", 20)):
        network = make_network(
            MultiCoreFibre(7, -38.0, 0.0),
            links_km=(400.0,),
            qot_constraint="DIST",
            xt_constraint=constraint,
        )
        network.add(1, 0, 20, service_id=1)
        common = {
            "state": network.state, "service_id": 0, "path": network.path(), "service_num_slots": 4,
            "candidate_starts": np.arange(0, 30),
        }  # fmt: skip
        assert network.engine.first_feasible_start(modulation=QPSK, **common) == expected
        assert network.engine.first_feasible_start(modulation=QAM64, **common) is None


@pytest.mark.parametrize(
    ("span_km", "slot_ghz", "positive"), [(80.0, 12.5, True), (15.0, 6.25, False)]
)
def test_interference_bound_of_the_closed_form_correction(
    make_network, span_km: float, slot_ghz: float, positive: bool
) -> None:
    """The early discard relies on interferers only adding noise. The "egn_xci" correction
    breaks that for short spans, where the discard must switch itself off."""
    options = {
        "span_km": span_km, "links_km": (span_km,), "frequency_slot_bandwidth": slot_ghz * 1e9,
        "nli_include_interferers": True, "launch_power_dbm": -10.0,
    }  # fmt: skip
    network = make_network(FLAT, **options)
    assert network.engine._interference_adds_noise() is positive
    # Brute force over the closest neighbours, BPSK-like (Phi = 1).
    alone = network.gsnr(0, 20, 1)
    lowered = []
    for width in (1, 2, 4):
        for distance in range(1, 6):
            trial = make_network(FLAT, **options)
            trial.add(
                0,
                20 + distance,
                width,
                service_id=1,
                modulation=replace(QPSK, spectral_efficiency=1),
            )
            lowered.append(trial.gsnr(0, 20, 1) > alone)
    assert any(lowered) is not positive
    assert make_network(
        FLAT, nli_modulation_correction="gn", **options
    ).engine._interference_adds_noise()


def test_noise_breakdown(make_network) -> None:
    network = make_network(
        MultiCoreFibre(7, -45.0),
        links_km=(120.0, 300.0),
        span_km=80.0,
        nli_include_interferers=True,
    )
    _load(network)
    engine, state = network.engine, network.state
    for service_id, service in state.active_services_by_id.items():
        breakdown = engine.service_noise_breakdown(state, service_id)
        update = engine.recompute_service(state, service_id)
        assert breakdown.gsnr_db == pytest.approx(update.osnr, rel=1e-12)
        assert breakdown.xt_db == pytest.approx(update.xt_db, rel=1e-12)
        assert (
            breakdown.link_xt_nsr.shape
            == breakdown.link_ase_nsr.shape
            == (len(service.path.link_ids),)
        )
        total = sum(
            float(np.sum(part))
            for part in (
                breakdown.link_ase_nsr, breakdown.link_nli_nsr, breakdown.link_xt_nsr, breakdown.nli_correction_nsr,
            )
        )  # fmt: skip
        assert breakdown.total_nsr == pytest.approx(total, rel=1e-12)


def test_noise_breakdown_of_a_channel(make_network) -> None:
    network = make_network(FLAT, links_km=(100.0, 200.0))
    network.light([1], path=network.path(0))
    candidate = network.candidate(0, 3)
    channel = {
        "service_id": 0, "center_frequency": candidate.center_frequency, "bandwidth": candidate.bandwidth,
        "launch_power": candidate.launch_power,
    }  # fmt: skip
    breakdown = network.engine.noise_breakdown(network.state, link_ids=[0, 1], cores=0, **channel)
    np.testing.assert_allclose(breakdown.link_xt_nsr, [H * 100.0, 0.0], rtol=1e-12)
    # Core 1 is the interferer itself, whose neighbours are dark; per-link cores are allowed.
    assert (
        network.engine.noise_breakdown(
            network.state, link_ids=[0, 1], cores=[3, 0], **channel
        ).xt_db
        == -math.inf
    )
    # Out of the GSNR with a threshold, but still reported.
    threshold = make_network(
        FLAT, links_km=(100.0, 200.0), xt_constraint="threshold", xt_loading="full"
    )
    reported = threshold.engine.noise_breakdown(
        threshold.state, link_ids=[0, 1], cores=0, **channel
    )
    assert reported.link_xt_nsr.sum() == pytest.approx(3 * H * 300.0)
    assert reported.gsnr_db == pytest.approx(threshold.gsnr(0, 3), rel=1e-12)
    with pytest.raises(ValueError, match="pass the core"):
        network.engine.noise_breakdown(network.state, link_ids=[0, 1], **channel)
    with pytest.raises(ValueError, match="one core per link"):
        network.engine.noise_breakdown(network.state, link_ids=[0, 1], cores=[0], **channel)
    with pytest.raises(ValueError, match="slot grid"):
        network.engine.noise_breakdown(
            network.state,
            link_ids=[0, 1],
            cores=0,
            **{**channel, "center_frequency": candidate.center_frequency + 1e9},
        )
    single = make_network(None, links_km=(100.0, 200.0))
    assert single.engine.noise_breakdown(
        single.state, link_ids=[0, 1], **channel
    ).link_xt_nsr.tolist() == [0.0, 0.0]


# -- established lightpaths -------------------------------------------------------------------


def test_services_impacted_by_a_lightpath(make_network) -> None:
    network = make_network(FLAT, links_km=(100.0, 100.0))
    first, second = network.path(0), network.path(1)
    network.add(0, 30, 4, service_id=1, path=first)  # same core, anywhere in the band
    network.add(1, 8, 4, service_id=2, path=first)  # adjacent core, overlapping
    network.add(1, 14, 4, service_id=3, path=first)  # adjacent core, only next to it
    network.add(3, 10, 4, service_id=4, path=first)  # not adjacent
    network.add(6, 13, 4, service_id=5, path=second)  # adjacent on the second link
    network.add(0, 0, 4, service_id=6, path=second)
    service = network.add(0, 10, 4, service_id=7)
    assert network.engine.services_impacted_by(network.state, service) == (1, 2, 5, 6)
    assert network.engine.impacted_service_ids(network.state, service.path) == (1, 2, 3, 4, 5, 6, 7)
    # The crosstalk does not follow the traffic, or does not exist.
    for options in ({"xt_loading": "full"}, {"xt_loading": "off"}):
        other = make_network(FLAT, **options)
        other.add(0, 30, 4, service_id=1)
        other.add(1, 8, 4, service_id=2)
        assert other.engine.services_impacted_by(
            other.state, other.add(0, 10, 4, service_id=7)
        ) == (1,)


def test_service_margin(make_network) -> None:
    strong = MultiCoreFibre(7, -40.0, 0.0)
    for options, expected in (
        ({}, lambda update: update.osnr - QAM16.minimum_osnr - 0.5),
        (
            {"xt_constraint": "threshold"},
            lambda update: min(update.osnr - QAM16.minimum_osnr - 0.5, update.xt_margin_db),
        ),
        (
            {"xt_constraint": "threshold", "qot_constraint": "DIST"},
            lambda update: update.xt_margin_db,
        ),
    ):
        network = make_network(strong, margin=0.5, **options)
        network.add(0, 0, 4, service_id=1, modulation=QAM16)
        network.light([1, 5, 6])
        update = network.engine.recompute_service(network.state, 1)
        assert network.engine.service_margin_db(QAM16, update) == pytest.approx(expected(update))
        assert update.xt_db == pytest.approx(-40.0 + 10 * math.log10(300.0))


@pytest.mark.parametrize(
    "options", [OPTIONS["default"], OPTIONS["actual"], OPTIONS["cfm2"], OPTIONS["coherent"]]
)
def test_starts_harming_matches_the_exact_check(make_network, options: dict[str, object]) -> None:
    """The screen of fragile lightpaths predicts what establishing the candidate does."""
    network = make_network(
        MultiCoreFibre(4, -42.0),
        links_km=(120.0, 300.0),
        span_km=80.0,
        slots=30,
        nli_include_interferers=True,
        **options,
    )
    engine, state = network.engine, network.state
    network.add(0, 10, 4, service_id=1, path=network.path(0, 1))
    network.add(2, 0, 4, service_id=2, path=network.path(0))
    osnr = engine.recompute_service(state, 1).osnr
    starts = np.array([start for start in range(120) if start % 30 <= 25 and not 3 < start < 15])
    outcomes = set()
    for limit in (osnr - 0.02, osnr - 0.3, osnr - 1.0):
        state.active_services_by_id[1].modulation = replace(QPSK, minimum_osnr=limit)
        for path, width in ((network.path(1), 5), (network.path(0, 1), 3)):
            harmful = engine.starts_harming(
                state, 1, path=path, modulation=QAM16, service_num_slots=width, candidate_starts=starts,
                launch_power=2e-3,
            )  # fmt: skip
            for start, predicted in zip(starts, harmful):
                core, slot = network.config.core_and_slot(int(start))
                if core == 2 and slot < 6:
                    continue
                network.add(
                    core,
                    slot,
                    width,
                    service_id=99,
                    path=path,
                    modulation=QAM16,
                    power_dbm=10 * math.log10(2.0),
                )
                actual = engine.recompute_service(state, 1).osnr < limit
                state.apply_release(99)
                assert predicted == actual, (limit, core, slot, width)
                outcomes.add((core % 2 == 1, bool(actual)))
    assert outcomes == {
        (adjacent, harmed) for adjacent in (True, False) for harmed in (True, False)
    }


def test_span_updates_keep_the_crosstalk(make_network) -> None:
    """Fibre aging changes the ASE and the NLI of every core, not the crosstalk, which has
    the same loss as the signal; the engine equals a fresh one on the new topology."""
    network = make_network(
        MultiCoreFibre(7, -45.0), links_km=(160.0,), span_km=80.0, nli_include_interferers=True
    )
    _load(network)
    before, crosstalk = network.gsnr(6, 3), network.xt(6, 3)
    updates = [
        SpanUpdate(0, index, attenuation_db_per_km=0.24, noise_figure_db=6.0) for index in range(2)
    ]
    topology = network.topology.with_span_updates(updates)
    network.engine.set_topology(topology, changed_link_ids=[0])
    assert network.xt(6, 3) == crosstalk > 0.0
    assert network.gsnr(6, 3) < before
    aged = network.gsnr(6, 3)
    network.engine = QoTEngine(network.config, topology)
    assert network.gsnr(6, 3) == aged
