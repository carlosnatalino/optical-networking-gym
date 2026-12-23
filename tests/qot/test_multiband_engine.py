"""``MultibandQoTEngine``: per-band parameters, link-state cache, aging, loading
modes, and the errors for unsupported options."""

from __future__ import annotations

from dataclasses import replace
import math

import numpy as np
import pytest

from optical_networking_gym import (
    BandPlan,
    FibreModel,
    Modulation,
    MultibandQoTEngine,
    QoTEngine,
    RuntimeState,
    ScenarioConfig,
    ServiceRequest,
    SpanUpdate,
    TopologyModel,
    make_qot_engine,
)
from optical_networking_gym.defaults import BUILTIN_TOPOLOGY_DIR
from optical_networking_gym.network import GainRipple, PathRecord
from optical_networking_gym.optical import multiband_engine

QPSK = Modulation("QPSK", 100_000.0, 2, minimum_osnr=6.72)
QAM16 = Modulation("16QAM", 100_000.0, 4, minimum_osnr=13.24)
PLAN = BandPlan.c_l_s()
SLOT = PLAN.slot_bandwidth


@pytest.fixture(params=["compiled", "python"])
def kernel(request, monkeypatch, python_multiband_kernel) -> str:
    if request.param == "python":
        monkeypatch.setattr(multiband_engine, "kernel", python_multiband_kernel)
    return request.param


@pytest.fixture(scope="module")
def topology() -> TopologyModel:
    """nobel-eu with connector losses on some links."""
    base = TopologyModel.from_file(BUILTIN_TOPOLOGY_DIR / "nobel-eu.xml", k_paths=3, max_span_length_km=80.0)
    links = tuple(
        link
        if link.id % 3
        else replace(link, spans=tuple(replace(span, input_loss_db=0.5, output_loss_db=0.3) for span in link.spans))
        for link in base.links
    )
    return replace(base, links=links)


def _config(plan: BandPlan = PLAN, **overrides: object) -> ScenarioConfig:
    fields: dict[str, object] = {
        "scenario_id": "multiband",
        "topology_id": "nobel-eu",
        "k_paths": 3,
        "num_spectrum_resources": plan.num_slots,
        "band_plan": plan,
        "launch_power_dbm": 0.0,
        "nli_interferer_psd": "actual",
        "nli_modulation_correction": "cfm2",
        "modulations": (QPSK, QAM16),
        **overrides,
    }
    return ScenarioConfig(**fields)  # type: ignore[arg-type]


def _request(service_id: int, path: PathRecord, **fields: object) -> ServiceRequest:
    return ServiceRequest(
        request_index=service_id,
        service_id=service_id,
        source_id=path.node_indices[0],
        destination_id=path.node_indices[-1],
        bit_rate=100,
        arrival_time=float(service_id),
        holding_time=1e6,
        **fields,  # type: ignore[arg-type]
    )


def _provision(
    engine: QoTEngine, state: RuntimeState, service_id: int, path: PathRecord, start: int, slots: int = 6,
    modulation: Modulation = QAM16,
) -> None:  # fmt: skip
    request = _request(service_id, path)
    candidate = engine.build_candidate(request, path, modulation, start, slots)
    state.apply_provision(
        request=request,
        path=path,
        service_slot_start=start,
        service_num_slots=slots,
        occupied_slot_start=start,
        occupied_slot_end_exclusive=state.config.occupied_slot_end(start, slots),
        modulation=modulation,
        center_frequency=candidate.center_frequency,
        bandwidth=candidate.bandwidth,
        launch_power=candidate.launch_power,
    )


def _fill(engine: QoTEngine, state: RuntimeState, topology: TopologyModel, count: int, seed: int = 1) -> None:
    """Lightpaths on random routes, wherever they fit."""
    rng = np.random.default_rng(seed)
    placed = 0
    while placed < count:
        path = topology.paths[int(rng.integers(len(topology.paths)))]
        start, slots = int(rng.integers(PLAN.num_slots)), int(rng.integers(2, 9))
        end = state.config.occupied_slot_end(start, slots)
        if not PLAN.contains_block(start, start + slots):
            continue
        if np.any(state.slot_allocation[list(path.link_ids), start:end] != -1):
            continue
        _provision(engine, state, 1000 + placed, path, start, slots, (QPSK, QAM16)[placed % 2])
        placed += 1


def _gsnr(engine: QoTEngine, state: RuntimeState, path: PathRecord, start: int, slots: int = 6, **options: object) -> float:
    return engine.summarize_candidate_at(
        state=state, service_id=0, path=path, modulation=QAM16, service_slot_start=start, service_num_slots=slots,
        **options,  # type: ignore[arg-type]
    ).osnr  # fmt: skip


def _longest(topology: TopologyModel) -> PathRecord:
    return max(topology.paths, key=lambda path: path.hops)


# --- construction and errors --------------------------------------------------


def test_factory_picks_the_engine(topology: TopologyModel) -> None:
    assert type(make_qot_engine(_config(), topology)) is MultibandQoTEngine
    single = ScenarioConfig("single", "nobel-eu", 3, 320, modulations=(QPSK,))
    assert type(make_qot_engine(single, topology)) is QoTEngine
    with pytest.raises(ValueError, match="make_qot_engine"):
        QoTEngine(_config(), topology)
    with pytest.raises(ValueError, match="band_plan"):
        MultibandQoTEngine(single, topology)


def test_gain_ripple_is_rejected(topology: TopologyModel) -> None:
    ripple = GainRipple.uniform(186e12, 202e12, [0.0, 0.5, -0.5])
    link = topology.links[2]
    rippled = replace(
        topology,
        links=(*topology.links[:2], replace(link, spans=(replace(link.spans[0], gain_ripple=ripple), *link.spans[1:])),
               *topology.links[3:]),
    )  # fmt: skip
    with pytest.raises(ValueError, match="gain ripple"):
        MultibandQoTEngine(_config(), rippled)
    engine = MultibandQoTEngine(_config(), topology)
    with pytest.raises(ValueError, match="gain ripple"):
        engine.set_topology(rippled, changed_link_ids=[2])
    assert engine.topology is topology
    assert engine.topology_version == 0


def test_cfm2_needs_a_modulation(topology: TopologyModel) -> None:
    engine = MultibandQoTEngine(_config(), topology)
    state = RuntimeState(engine.config, topology)
    path = topology.paths[0]
    options = {"service_id": 0, "center_frequency": 193e12, "bandwidth": 50e9, "launch_power": 1e-3}
    with pytest.raises(ValueError, match="modulation"):
        engine.noise_breakdown(state, path=path, **options)
    gaussian = MultibandQoTEngine(_config(nli_modulation_correction="gn"), topology)
    assert gaussian.noise_breakdown(state, path=path, **options).gsnr_db > 0.0


# --- per-band parameters ------------------------------------------------------


def _single_span_ase(engine: MultibandQoTEngine, topology: TopologyModel, start: int, power: float) -> float:
    """ASE NSR of a lightpath on link 1 (no lumped loss), empty network."""
    state = RuntimeState(engine.config, topology)
    breakdown = engine.noise_breakdown(
        state,
        link_ids=[1],
        service_id=0,
        center_frequency=PLAN.frequency_start + SLOT * (start + 3),
        bandwidth=6 * SLOT,
        launch_power=power,
        modulation=QAM16,
    )
    return float(breakdown.link_ase_nsr[0])


def test_noise_figure_per_band(topology: TopologyModel) -> None:
    """ASE = sum_spans F h f B (G - 1) / P with the noise figure of the band and
    the loss at the frequency of the channel."""
    engine = MultibandQoTEngine(_config(), topology)
    spans = topology.links[1].spans
    for band, noise_figure_db in zip(PLAN.bands, (5.0, 4.5, 6.0)):
        start = band.slot_start + 100
        frequency = PLAN.frequency_start + SLOT * (start + 3)
        loss_db = float(engine.fibre.relative_attenuation(frequency)) * 0.2 * spans[0].length_km
        expected = (
            len(spans) * 10 ** (noise_figure_db / 10) * 6.626e-34 * frequency * 6 * SLOT * (10 ** (loss_db / 10) - 1)
        ) / 1e-3
        assert _single_span_ase(engine, topology, start, 1e-3) == pytest.approx(expected, rel=1e-9)


def test_span_noise_figure_shifts_every_band(topology: TopologyModel) -> None:
    """The noise figure of a span acts as a deviation from the scenario's
    nominal value; a band without a noise figure takes that of the span."""
    plan = PLAN.with_noise_figures({"C": None})
    config = _config(plan, default_noise_figure_db=4.5)
    aged = topology.with_span_updates(
        [SpanUpdate(1, index, noise_figure_db=6.0) for index in range(len(topology.links[1].spans))]
    )
    new, old = MultibandQoTEngine(config, topology), MultibandQoTEngine(config, aged)
    for band in plan.bands:
        ratio = _single_span_ase(old, aged, band.slot_start + 9, 1e-3) / _single_span_ase(
            new, topology, band.slot_start + 9, 1e-3
        )
        assert 10 * math.log10(ratio) == pytest.approx(1.5, abs=1e-9)


def test_launch_power_per_band_and_density(topology: TopologyModel) -> None:
    plan = PLAN.with_launch_power({"L": -1.0, "S": 3.0}, {"S": 0.5})
    engine = MultibandQoTEngine(_config(plan), topology)
    path = topology.paths[0]

    def power_dbm(start: int, slots: int, engine: MultibandQoTEngine = engine) -> float:
        candidate = engine.build_candidate(_request(1, path, launch_power_dbm=1.0), path, QAM16, start, slots)
        return 10 * math.log10(candidate.launch_power * 1e3)

    assert power_dbm(100, 6) == pytest.approx(0.0)
    assert power_dbm(500, 6) == pytest.approx(1.0)
    assert power_dbm(848 + 189, 6) == pytest.approx(4.0)  # centre of the S band
    assert power_dbm(848 + 189 + 80, 6) == pytest.approx(4.5)  # 1 THz above it
    # Whatever the width, unless a reference bandwidth is given.
    assert power_dbm(500, 12) == pytest.approx(1.0)
    dense = MultibandQoTEngine(_config(plan, launch_power_reference_bandwidth=75e9), topology)
    assert power_dbm(500, 6, dense) == pytest.approx(1.0)
    assert power_dbm(500, 12, dense) == pytest.approx(1.0 + 10 * math.log10(2))


@pytest.mark.parametrize("density", [None, 75e9])
def test_every_entry_point_uses_the_same_launch_power(topology: TopologyModel, density: float | None) -> None:
    plan = PLAN.with_launch_power({"L": -1.0, "S": 3.0}, {"C": 0.4})
    engine = MultibandQoTEngine(_config(plan, launch_power_reference_bandwidth=density), topology)
    state = RuntimeState(engine.config, topology)
    _fill(engine, state, topology, 60)
    path = _longest(topology)
    request = _request(0, path, launch_power_dbm=0.7)
    nominal = engine.launch_power_for(request)
    starts = [20, 700, 1100]
    batch = engine.summarize_candidate_starts(
        state=state, service_id=0, path=path, modulation=QAM16, service_num_slots=8, candidate_starts=starts,
        launch_power=nominal,
    )  # fmt: skip
    many = engine.summarize_candidates_at(
        state=state, service_id=0, path=path, candidates=[(QAM16, start, 8) for start in starts], launch_power=nominal
    )
    for index, start in enumerate(starts):
        candidate = engine.build_candidate(request, path, QAM16, start, 8)
        single = engine.summarize_candidate_at(
            state=state, service_id=0, path=path, modulation=QAM16, service_slot_start=start, service_num_slots=8,
            launch_power=nominal,
        )  # fmt: skip
        assert engine.evaluate_candidate(state, candidate).osnr == single.osnr == many[index].osnr
        assert engine.summarize_candidate(state, candidate) == single
        assert batch.osnr_margin[index] == pytest.approx(single.osnr_margin, abs=1e-12)
        assert batch.nli_share[index] == pytest.approx(single.nli_share, rel=1e-12)
        breakdown = engine.noise_breakdown(
            state, path=path, service_id=0, center_frequency=candidate.center_frequency,
            bandwidth=candidate.bandwidth, launch_power=candidate.launch_power, modulation=QAM16,
        )  # fmt: skip
        assert breakdown.gsnr_db == pytest.approx(single.osnr, abs=1e-12)


# --- link state ---------------------------------------------------------------


def test_noise_breakdown_adds_up(kernel: str, topology: TopologyModel) -> None:
    config = _config(
        nli_coherence_epsilon=0.05, roadm_add_osnr_db=36.0, roadm_drop_osnr_db=36.0, roadm_express_osnr_db=33.0,
        transceiver_osnr_db=36.0,
    )  # fmt: skip
    engine = MultibandQoTEngine(config, topology)
    state = RuntimeState(config, topology)
    _fill(engine, state, topology, 80)
    for service_id in list(state.active_services_by_id)[:20]:
        breakdown = engine.service_noise_breakdown(state, service_id)
        total = (
            breakdown.link_ase_nsr.sum() + breakdown.link_nli_nsr.sum() + breakdown.coherent_excess_nsr
            + breakdown.roadm_add_nsr + breakdown.roadm_express_nsr + breakdown.roadm_drop_nsr
            + breakdown.transceiver_nsr + breakdown.nli_correction_nsr
        )  # fmt: skip
        assert total == pytest.approx(breakdown.total_nsr, rel=1e-12)
        assert breakdown.nli_correction_nsr == pytest.approx(0.0, abs=1e-15)
        np.testing.assert_allclose(breakdown.link_sci_nsr + breakdown.link_xci_nsr, breakdown.link_nli_nsr, rtol=1e-12)
        assert np.all(breakdown.link_xci_nsr >= 0.0)
        assert engine.recompute_service(state, service_id).osnr == pytest.approx(breakdown.gsnr_db, abs=1e-12)
        spans = sum(len(topology.links[link_id].spans) for link_id in breakdown.link_ids)
        assert breakdown.n_spans == spans


def test_route_and_its_reverse_are_equal(topology: TopologyModel) -> None:
    engine = MultibandQoTEngine(_config(), topology)
    state = RuntimeState(engine.config, topology)
    _fill(engine, state, topology, 60)
    path = _longest(topology)
    options = {
        "service_id": 0, "center_frequency": 194e12, "bandwidth": 75e9, "launch_power": 1e-3, "modulation": QPSK,
    }  # fmt: skip
    forward = engine.noise_breakdown(state, link_ids=path.link_ids, **options)
    backward = engine.noise_breakdown(state, link_ids=path.link_ids[::-1], **options)
    assert forward.total_nsr == backward.total_nsr
    assert forward.link_ids == backward.link_ids


def test_frequencies_off_the_grid(topology: TopologyModel) -> None:
    """``noise_breakdown`` accepts any centre frequency; between two grid
    positions the GSNR lies between theirs."""
    engine = MultibandQoTEngine(_config(), topology)
    state = RuntimeState(engine.config, topology)

    def gsnr(frequency: float) -> float:
        return engine.noise_breakdown(
            state, path=topology.paths[0], service_id=0, center_frequency=frequency, bandwidth=50e9,
            launch_power=1e-3, modulation=QPSK,
        ).gsnr_db  # fmt: skip

    grid = PLAN.frequency_start + SLOT * 600
    values = [gsnr(grid), gsnr(grid + 0.2 * SLOT), gsnr(grid + 0.5 * SLOT)]
    assert values[0] > values[1] > values[2]


def test_isrs_follows_the_load(topology: TopologyModel) -> None:
    """Lighting the L and C bands takes power from the S band: more gain is
    needed there, hence more ASE, and less in the L band."""
    engine = MultibandQoTEngine(_config(), topology)
    state = RuntimeState(engine.config, topology)
    path = next(path for path in topology.paths if path.link_ids == (1,))

    def ase(start: int) -> float:
        return engine.summarize_candidate_at(
            state=state, service_id=0, path=path, modulation=QAM16, service_slot_start=start, service_num_slots=6
        ).ase

    empty = {band.name: ase(band.slot_start + 200) for band in PLAN.bands}
    service_id = 0
    for band in PLAN.bands:
        for start in (*range(band.slot_start, band.slot_start + 193, 7), *range(band.slot_start + 210, band.slot_end - 7, 7)):
            service_id += 1
            _provision(engine, state, service_id, path, start)
    loaded = {band.name: ase(band.slot_start + 200) for band in PLAN.bands}
    assert loaded["L"] > empty["L"] + 1.0
    assert loaded["S"] < empty["S"] - 1.0
    assert empty["C"] - 0.8 < loaded["C"] < empty["C"] + 0.8


def test_link_state_is_cached_until_the_link_changes(topology: TopologyModel) -> None:
    engine = MultibandQoTEngine(_config(), topology)
    state = RuntimeState(engine.config, topology)
    _fill(engine, state, topology, 50)
    path = _longest(topology)
    before = {link_id: engine.link_state(state, link_id) for link_id in range(topology.link_count)}
    assert engine.link_state(state, 0) is before[0]
    start = next(
        slot for slot in range(0, 370) if np.all(state.slot_allocation[list(path.link_ids), slot : slot + 7] == -1)
    )
    _provision(engine, state, 5, path, start)
    for link_id, link in before.items():
        changed = engine.link_state(state, link_id) is not link
        assert changed == (link_id in path.link_ids)

    # Reading the added lightpaths only gives what a new engine computes, also
    # when a service id comes back with other parameters.
    state.apply_release(5)
    state.apply_release(1003)
    _provision(engine, state, 5, path, start, 4, QPSK)
    fresh = MultibandQoTEngine(engine.config, topology)
    for link_id in range(topology.link_count):
        one, other = engine.link_state(state, link_id), fresh.link_state(state, link_id)
        np.testing.assert_array_equal(one.service_ids, other.service_ids)
        np.testing.assert_array_equal(one.profile, other.profile)
        np.testing.assert_array_equal(one.weight, other.weight)

    # Another runtime state is not confused with this one.
    empty = RuntimeState(engine.config, topology)
    assert engine.link_state(empty, path.link_ids[0]).n_interferers == 0


@pytest.mark.parametrize("loading", ["actual", "full"])
def test_span_updates_match_a_fresh_engine(kernel: str, topology: TopologyModel, loading: str) -> None:
    config = _config(PLAN.with_launch_power({"S": 2.0}), link_loading=loading)
    engine = MultibandQoTEngine(config, topology)
    state = RuntimeState(config, topology)
    _fill(engine, state, topology, 40)
    rng = np.random.default_rng(8)
    paths = [topology.paths[int(index)] for index in rng.choice(len(topology.paths), 15, replace=False)]

    def observe(target: QoTEngine) -> list[float]:
        values = [_gsnr(target, state, path, start) for path in paths for start in (50, 600, 1200)]
        return values + [target.recompute_service(state, service_id).osnr for service_id in state.active_services_by_id]

    initial = observe(engine)
    current, applied = topology, []
    for _ in range(3):
        updates = []
        for _ in range(8):
            link_id = int(rng.integers(topology.link_count))
            updates.append(
                SpanUpdate(
                    link_id,
                    int(rng.integers(len(topology.links[link_id].spans))),
                    attenuation_db_per_km=float(rng.uniform(0.18, 0.28)) if rng.random() < 0.7 else None,
                    noise_figure_db=float(rng.uniform(4.0, 7.0)) if rng.random() < 0.7 else None,
                )
            )
        applied += updates
        current = current.with_span_updates(updates)
        engine.set_topology(current, changed_link_ids={update.link_id for update in updates})
        observe(engine)
    aged = topology.with_span_updates(applied)
    assert observe(engine) == observe(MultibandQoTEngine(config, aged))
    assert observe(engine) != initial
    engine.set_topology(topology, changed_link_ids={update.link_id for update in applied})
    assert observe(engine) == initial


def test_candidate_gsnr_is_that_of_the_established_lightpath(topology: TopologyModel) -> None:
    """A candidate is evaluated without its own effect on the power profile. The
    GSNR recomputed right after its establishment differs by less than 0.02 dB
    (documented in docs/docs/multiband.md)."""
    engine = MultibandQoTEngine(_config(), topology)
    state = RuntimeState(engine.config, topology)
    _fill(engine, state, topology, 250)
    rng = np.random.default_rng(3)
    differences = []
    for index in range(40):
        path = topology.paths[int(rng.integers(len(topology.paths)))]
        free = np.flatnonzero(np.all(state.slot_allocation[list(path.link_ids)] == -1, axis=0))
        start = next((int(s) for s in rng.permutation(free) if np.isin(np.arange(s, s + 7), free).all()), None)
        if start is None:
            continue
        before = _gsnr(engine, state, path, start)
        _provision(engine, state, 1, path, start)
        differences.append(engine.recompute_service(state, 1).osnr - before)
        state.apply_release(1)
    assert len(differences) > 20
    assert 0.0 < max(map(abs, differences)) < 0.02


def test_departure_changes_the_gsnr_of_the_survivors(topology: TopologyModel) -> None:
    """Switching off lightpaths of the L band leaves more power to the S band,
    and switching off the S band less power to the L band: with ISRS a departure
    can lower the GSNR of a survivor."""
    config = _config(PLAN.with_launch_power({"S": 4.0}), nli_modulation_correction="gn")
    engine = MultibandQoTEngine(config, topology)
    state = RuntimeState(config, topology)
    path = next(path for path in topology.paths if path.link_ids == (1,))
    low, *pumps = [10, *range(848, 1225, 7)]
    _provision(engine, state, 1, path, low)
    for index, start in enumerate(pumps):
        _provision(engine, state, 100 + index, path, start)
    with_pumps = engine.recompute_service(state, 1).osnr
    for index in range(len(pumps)):
        state.apply_release(100 + index)
    assert engine.recompute_service(state, 1).osnr < with_pumps - 0.3


# --- fully loaded links -------------------------------------------------------


def test_full_loading_does_not_depend_on_the_traffic(topology: TopologyModel) -> None:
    config = _config(link_loading="full", launch_power_reference_bandwidth=75e9)
    engine = MultibandQoTEngine(config, topology)
    state = RuntimeState(config, topology)
    path = _longest(topology)
    before = [_gsnr(engine, state, path, start) for start in (30, 500, 1000)]
    _fill(engine, state, topology, 80)
    assert [_gsnr(engine, state, path, start) for start in (30, 500, 1000)] == before
    link = engine.link_state(state, 0)
    assert link.n_interferers == 192  # 64 channels of 75 GHz per band
    assert np.all(link.service_ids == -1)


def test_full_loading_matches_a_network_lit_with_the_same_comb(topology: TopologyModel) -> None:
    """A link filled with real lightpaths on the loading grid gives almost the
    GSNR of the static comb (which has no guard slots and Gaussian signals)."""
    options = {"nli_modulation_correction": "gn", "launch_power_reference_bandwidth": 75e9}
    path = next(path for path in topology.paths if path.link_ids == (1,))
    full = MultibandQoTEngine(_config(link_loading="full", **options), topology)
    actual = MultibandQoTEngine(_config(**options), topology)
    state = RuntimeState(actual.config, topology)
    service_id = 0
    for band in PLAN.bands:
        for start in range(band.slot_start, band.slot_end - 5, 7):
            if not band.slot_start + 196 - 7 < start < band.slot_start + 196 + 7:
                service_id += 1
                _provision(actual, state, service_id, path, start)
    for band in PLAN.bands:
        start = band.slot_start + 196
        difference = _gsnr(full, RuntimeState(full.config, topology), path, start) - _gsnr(actual, state, path, start)
        # The comb fills the guard slots too: 7/6 of the power.
        assert -0.8 < difference < 0.3


def test_loading_comb_fills_the_bands() -> None:
    centres, widths = multiband_engine._loading_comb(PLAN, 100e9)
    assert widths.sum() == pytest.approx(3 * 4.8e12)
    assert widths.shape[0] == 3 * 48
    # A width that does not divide the band is cut at its edge.
    centres, widths = multiband_engine._loading_comb(PLAN, 1e12)
    assert widths.tolist() == pytest.approx([1e12, 1e12, 1e12, 1e12, 0.8e12] * 3)
    assert centres[4] + widths[4] / 2 == pytest.approx(190.8e12)


def test_loading_granularity_has_little_effect(topology: TopologyModel) -> None:
    path = _longest(topology)
    values = []
    for width in (50e9, 75e9, 150e9):
        config = _config(
            link_loading="full", loading_channel_bandwidth=width, launch_power_reference_bandwidth=75e9
        )
        engine = MultibandQoTEngine(config, topology)
        values.append([_gsnr(engine, RuntimeState(config, topology), path, start) for start in (5, 200, 600, 1100)])
    assert np.max(np.ptp(np.array(values), axis=0)) < 0.02


def test_custom_fibre_reaches_the_kernel(topology: TopologyModel) -> None:
    base = MultibandQoTEngine(_config(), topology)
    strong = MultibandQoTEngine(_config(fibre=FibreModel(nonlinear_coefficient=2.6)), topology)
    path = topology.paths[0]
    noise = [
        engine.noise_breakdown(
            RuntimeState(engine.config, topology), path=path, service_id=0, center_frequency=193.6e12, bandwidth=75e9,
            launch_power=1e-3, modulation=QPSK,
        )
        for engine in (base, strong)
    ]  # fmt: skip
    np.testing.assert_allclose(noise[1].link_nli_nsr, 4.0 * noise[0].link_nli_nsr, rtol=1e-12)
    np.testing.assert_allclose(noise[1].link_ase_nsr, noise[0].link_ase_nsr, rtol=1e-12)
