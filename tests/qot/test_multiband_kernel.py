"""The compiled multi-band kernel against its pure-Python twin, and properties of
the model that do not need a reference."""

from __future__ import annotations

from types import ModuleType

import numpy as np
import pytest

from optical_networking_gym import BandPlan, FibreModel
from optical_networking_gym.optical import multiband_engine
from optical_networking_gym.optical.kernels import multiband_kernel as compiled_kernel

PLAN = BandPlan.c_l_s().with_launch_power({"S": 2.0, "L": -1.0}, {"C": 0.2})
SLOT = PLAN.slot_bandwidth
LOSS = 0.2 * np.log(10) / 10 / 1e3


def _line(kernel: ModuleType, monkeypatch, *, cfm2: bool = True, plan: BandPlan = PLAN):
    monkeypatch.setattr(multiband_engine, "kernel", kernel)
    grid = plan.frequency_start + 0.5 * SLOT * np.arange(2 * plan.num_slots + 1)
    bands, factors = multiband_engine._band_parameters(plan, grid)
    return multiband_engine.build_line_model(
        FibreModel(),
        grid,
        frequency_min=plan.frequency_start,
        frequency_max=plan.frequency_end,
        cfm2=cfm2,
        power_factors=factors,
        bands=bands,
    )


def _spans(kernel: ModuleType, rng: np.random.Generator, n_spans: int, n_groups: int, n_bands: int = 3):
    group = np.concatenate([np.arange(n_groups), rng.integers(n_groups, size=n_spans - n_groups)])
    lengths = rng.uniform(60e3, 100e3, n_groups)
    starts = np.concatenate(([0.0], np.cumsum(lengths[group] / 1e3)[:-1]))
    return kernel.SpanGroups(
        group,
        starts,
        LOSS * rng.uniform(0.9, 1.2, n_groups),
        lengths,
        10 ** rng.uniform(0.0, 0.1, n_groups),
        10 ** rng.uniform(0.0, 0.1, n_groups),
        rng.uniform(2.0, 12.0, (n_groups, n_bands)),
    )


def _interferers(rng: np.random.Generator, count: int, plan: BandPlan = PLAN) -> dict[str, np.ndarray]:
    """Lightpaths of 2 to 8 slots that do not overlap each other."""
    starts = np.sort(rng.choice(np.flatnonzero(plan.usable_mask())[:-10:10], count, replace=False))
    slots = rng.integers(2, 9, count)
    return {
        "service_ids": np.arange(100, 100 + count),
        "positions": 2 * starts + slots,
        "bandwidths": slots * SLOT,
        "launch_powers": 1e-3 * 10 ** rng.uniform(-0.4, 0.3, count),
        "phi": rng.choice([1.0, 2 / 3, 17 / 25, 13 / 21], count),
        "start_km": rng.uniform(0.0, 3000.0, count),
    }


def _state(kernel: ModuleType, line, spans, data: dict[str, np.ndarray]):
    return kernel.LinkState(line, spans, *data.values())


def _path(kernel: ModuleType, monkeypatch, seed: int, *, cfm2: bool, links: int = 3, load: int = 40):
    line = _line(kernel, monkeypatch, cfm2=cfm2)
    states = []
    for index in range(links):
        rng = np.random.default_rng(1000 * seed + index)
        spans = _spans(kernel, rng, n_spans=5, n_groups=1 + index % 3)
        states.append(_state(kernel, line, spans, _interferers(rng, load)))
    return line, states, np.array([0.0, 410.0, 930.0])[:links]


def test_compiled_kernel_is_in_use() -> None:
    assert compiled_kernel.__file__.endswith((".so", ".pyd")), "Cython kernel not built"


def test_both_kernels_expose_the_same_api(python_multiband_kernel) -> None:
    assert compiled_kernel.__all__ == python_multiband_kernel.__all__
    for name in compiled_kernel.__all__:
        if name.isupper():
            assert getattr(compiled_kernel, name) == getattr(python_multiband_kernel, name)


@pytest.mark.parametrize("cfm2", [True, False], ids=["cfm2", "gn"])
@pytest.mark.parametrize("seed", range(4))
def test_twin_parity(python_multiband_kernel, monkeypatch, seed: int, cfm2: bool) -> None:
    rng = np.random.default_rng(seed)
    starts = np.sort(rng.choice(np.flatnonzero(PLAN.usable_mask())[:-8], 25, replace=False)).astype(np.int32)
    common = {
        "current_service_id": 105,
        "bandwidth": 6 * SLOT,
        "launch_power": 1.3e-3,
        "cut_phi": 17 / 25,
        "nli_scale": 1.07,
        "extra_nsr": 2e-4,
    }
    outputs = []
    for kernel in (compiled_kernel, python_multiband_kernel):
        line, states, start_km = _path(kernel, monkeypatch, seed, cfm2=cfm2)
        batch = kernel.summarize_candidate_starts(
            line, states, start_km, starts, service_num_slots=6, threshold=12.0, **common
        )
        first = kernel.first_feasible_start(
            line, states, start_km, starts, service_num_slots=6, threshold=float(12.0 + np.median(batch[1])), **common
        )
        single = [
            kernel.path_noise(line, states, start_km, line.channels[2 * int(start) + 6], **common)
            for start in starts[:5]
        ]
        outputs.append((states, batch, first, single))

    (states_c, batch_c, first_c, single_c), (states_p, batch_p, first_p, single_p) = outputs
    for state_c, state_p in zip(states_c, states_p):
        for name in ("profile", "weight", "effective_loss"):
            np.testing.assert_allclose(getattr(state_c, name), getattr(state_p, name), rtol=1e-12)
        np.testing.assert_array_equal(state_c.service_ids, state_p.service_ids)
        assert state_c.n_interferers == state_p.n_interferers
    np.testing.assert_array_equal(batch_c[0], batch_p[0])
    np.testing.assert_allclose(batch_c[1], batch_p[1], rtol=0.0, atol=1e-11)
    np.testing.assert_allclose(batch_c[2], batch_p[2], rtol=1e-12)
    np.testing.assert_allclose(batch_c[3], batch_p[3], rtol=1e-12)
    assert first_c == first_p
    for result_c, result_p in zip(single_c, single_p):
        for value_c, value_p in zip(result_c, result_p):
            np.testing.assert_allclose(value_c, value_p, rtol=1e-12)


def test_parity_without_interferers(python_multiband_kernel, monkeypatch) -> None:
    results = []
    for kernel in (compiled_kernel, python_multiband_kernel):
        line = _line(kernel, monkeypatch)
        spans = _spans(kernel, np.random.default_rng(1), 4, 2)
        empty = {name: values[:0] for name, values in _interferers(np.random.default_rng(2), 3).items()}
        state = _state(kernel, line, spans, empty)
        assert np.all(state.profile == 1.0)
        results.append(
            kernel.path_noise(
                line, [state], np.zeros(1), line.channels[900], current_service_id=0,
                bandwidth=4 * SLOT, launch_power=1e-3, cut_phi=1.0,
            )
        )  # fmt: skip
    for value_c, value_p in zip(*results):
        np.testing.assert_allclose(value_c, value_p, rtol=1e-12)
    assert results[0][2][0] == 0.0  # no cross-channel interference
    assert results[0][1][0] > 0.0


@pytest.fixture(params=["compiled", "python"])
def kernel(request, python_multiband_kernel) -> ModuleType:
    return compiled_kernel if request.param == "compiled" else python_multiband_kernel


def test_batch_single_and_first_feasible_agree(kernel, monkeypatch) -> None:
    line, states, start_km = _path(kernel, monkeypatch, 3, cfm2=True)
    starts = np.flatnonzero(PLAN.usable_mask())[:-10:37].astype(np.int32)
    options = {"current_service_id": 0, "bandwidth": 4 * SLOT, "cut_phi": 1.0, "nli_scale": 1.1, "extra_nsr": 1e-4}
    meets, margin, share, worst = kernel.summarize_candidate_starts(
        line, states, start_km, starts, service_num_slots=4, launch_power=1e-3, threshold=10.0, **options
    )
    for index, start in enumerate(starts):
        row = line.channels[2 * int(start) + 4]
        link_ase, link_sci, link_xci, total, ase, nli, worst_share = kernel.path_noise(
            line, states, start_km, row, launch_power=1e-3 * row[kernel.CHANNEL_POWER], **options
        )
        assert -10 * np.log10(total) - 10.0 == pytest.approx(margin[index], abs=1e-11)
        assert total == pytest.approx(ase + nli + 1e-4, rel=1e-12)
        assert nli == pytest.approx(1.1 * float(np.sum(link_sci + link_xci)), rel=1e-12)
        assert ase == pytest.approx(float(np.sum(link_ase)), rel=1e-12)
        assert share[index] == pytest.approx(nli / (ase + nli), rel=1e-12)
        link_nli = link_sci + link_xci
        assert worst[index] == worst_share == pytest.approx(float(np.max(link_nli / (link_nli + link_ase))))
        assert meets[index] == (margin[index] >= 0.0)

    # The lazy search takes the decision of the batch, for any threshold and order.
    for order in (starts, starts[::-1]):
        for threshold in (*(10.0 + np.quantile(margin, [0.0, 0.3, 0.7, 1.0])), 10.0 + margin.max() + 1e-6):
            feasible = [int(s) for s in order if margin[starts.tolist().index(int(s))] >= threshold - 10.0 - 1e-12]
            found = kernel.first_feasible_start(
                line, states, start_km, order, service_num_slots=4, launch_power=1e-3, threshold=float(threshold), **options
            )
            assert found == (feasible[0] if feasible else -1)


def test_grouping_spans_does_not_change_the_result(kernel, monkeypatch) -> None:
    """Identical spans evaluated once as a group, or one group per span."""
    line = _line(kernel, monkeypatch)
    data = _interferers(np.random.default_rng(4), 30)
    starts = 80.0 * np.arange(6)
    grouped = kernel.SpanGroups(np.zeros(6, dtype=int), starts, [LOSS], [80e3], [1.1], [1.05], [[18.0, 17.0, 24.0]])
    separate = kernel.SpanGroups(
        np.arange(6), starts, [LOSS] * 6, [80e3] * 6, [1.1] * 6, [1.05] * 6, [[3.0, 17 / 6, 4.0]] * 6
    )
    results = [
        kernel.path_noise(
            line, [_state(kernel, line, spans, data)], np.array([120.0]), line.channels[1201],
            current_service_id=0, bandwidth=5 * SLOT, launch_power=1e-3, cut_phi=17 / 25,
        )
        for spans in (grouped, separate)
    ]  # fmt: skip
    for one, other in zip(*results):
        np.testing.assert_allclose(one, other, rtol=1e-12)


def test_interference_adds_up_over_the_interferers(kernel, monkeypatch) -> None:
    """For a fixed power profile, the cross-channel NSR is the sum of that of
    every interferer: here the Raman gain is off."""
    monkeypatch.setattr(multiband_engine, "kernel", kernel)
    grid = PLAN.frequency_start + 0.5 * SLOT * np.arange(2 * PLAN.num_slots + 1)
    line = multiband_engine.build_line_model(
        FibreModel.flat(), grid, frequency_min=PLAN.frequency_start, frequency_max=PLAN.frequency_end, cfm2=True
    )
    spans = _spans(kernel, np.random.default_rng(1), 3, 2, n_bands=1)
    data = _interferers(np.random.default_rng(7), 6)

    def cross(selection: slice | list[int]) -> float:
        state = _state(kernel, line, spans, {name: values[selection] for name, values in data.items()})
        return float(
            kernel.path_noise(
                line, [state], np.zeros(1), line.channels[1101], current_service_id=0,
                bandwidth=2 * SLOT, launch_power=1e-3, cut_phi=1.0,
            )[2][0]
        )  # fmt: skip

    assert cross(slice(None)) == pytest.approx(sum(cross([index]) for index in range(6)), rel=1e-12)


def test_the_channel_itself_is_left_out(kernel, monkeypatch) -> None:
    line = _line(kernel, monkeypatch)
    spans = _spans(kernel, np.random.default_rng(1), 3, 1)
    data = _interferers(np.random.default_rng(7), 5)
    state = _state(kernel, line, spans, data)
    options = {"bandwidth": float(data["bandwidths"][2]), "launch_power": float(data["launch_powers"][2])}
    row = line.channels[data["positions"][2]]
    own = kernel.path_noise(line, [state], np.zeros(1), row, current_service_id=102, cut_phi=1.0, **options)
    # An unrelated id at the same position: the channel is covered by the
    # interferer, so nothing of it is left and the result is the same.
    other = kernel.path_noise(line, [state], np.zeros(1), row, current_service_id=999, cut_phi=1.0, **options)
    np.testing.assert_allclose(own[2], other[2], rtol=1e-12)


def test_overlapping_part_of_an_interferer_is_left_out(kernel, monkeypatch) -> None:
    """A wide loading channel under the channel under test counts as the two
    pieces left and right of it (equal dispersion and loss, hence the flat fibre)."""
    monkeypatch.setattr(multiband_engine, "kernel", kernel)
    grid = PLAN.frequency_start + 0.5 * SLOT * np.arange(2 * PLAN.num_slots + 1)
    line = multiband_engine.build_line_model(
        FibreModel.flat(), grid, frequency_min=PLAN.frequency_start, frequency_max=PLAN.frequency_end, cfm2=False
    )
    spans = kernel.SpanGroups([0], [0.0], [LOSS], [80e3], [1.0], [1.0], [[3.0]])
    density = 1e-3 / 75e9

    def cross(pieces: list[tuple[int, int]]) -> float:
        """Interference of blocks of slots of equal power density on slots 603-604."""
        count = len(pieces)
        slots = np.array([stop - start for start, stop in pieces])
        state = kernel.LinkState(
            line, spans, np.full(count, -1), [start + stop for start, stop in pieces], slots * SLOT,
            density * slots * SLOT, np.zeros(count), np.zeros(count),
        )  # fmt: skip
        return float(
            kernel.path_noise(
                line, [state], np.zeros(1), line.channels[2 * 603 + 2], current_service_id=0,
                bandwidth=2 * SLOT, launch_power=1e-3,
            )[2][0]
        )  # fmt: skip

    assert cross([(600, 608)]) == pytest.approx(cross([(600, 603), (605, 608)]), rel=1e-9)
    assert cross([(600, 604)]) == pytest.approx(cross([(600, 603)]), rel=1e-9)
    assert cross([(604, 609)]) == pytest.approx(cross([(605, 609)]), rel=1e-9)
    assert cross([(603, 605)]) == 0.0
    assert cross([(604, 605)]) == 0.0


def test_input_validation(kernel, monkeypatch) -> None:
    line = _line(kernel, monkeypatch)
    spans = _spans(kernel, np.random.default_rng(1), 3, 1)
    data = _interferers(np.random.default_rng(7), 3)
    with pytest.raises(ValueError, match="one entry per service id"):
        _state(kernel, line, spans, {**data, "phi": data["phi"][:2]})
    with pytest.raises(ValueError, match="outside the channel table"):
        _state(kernel, line, spans, {**data, "positions": data["positions"] + 10**6})
    with pytest.raises(ValueError, match="unknown group"):
        kernel.SpanGroups([0, 1], [0.0, 80.0], [LOSS], [80e3], [1.0], [1.0], [[3.0]])
    with pytest.raises(ValueError, match="one entry per span"):
        kernel.SpanGroups([0, 0], [0.0], [LOSS], [80e3], [1.0], [1.0], [[3.0]])
    with pytest.raises(ValueError, match="one entry per group"):
        kernel.SpanGroups([0], [0.0], [LOSS], [80e3, 70e3], [1.0], [1.0], [[3.0]])
    options = {
        "reference_frequency": 193e12, "beta2": -2e-26, "beta3": 0.0, "beta4": 0.0, "gamma": 1.3e-3,
        "node_start": 190e12, "node_spacing": 5e11, "cfm2": False,
    }  # fmt: skip
    with pytest.raises(ValueError, match="columns"):
        kernel.LineModel(np.zeros((3, 2)), node_attenuation=np.ones(2), raman_coupling=np.zeros((2, 2)), **options)
    with pytest.raises(ValueError, match="two frequency nodes"):
        kernel.LineModel(np.zeros((3, 6)), node_attenuation=np.ones(1), raman_coupling=np.zeros((1, 1)), **options)
    with pytest.raises(ValueError, match="square matrix"):
        kernel.LineModel(np.zeros((3, 6)), node_attenuation=np.ones(2), raman_coupling=np.zeros((2, 3)), **options)


def test_compiled_kernel_checks_the_candidates(monkeypatch) -> None:
    line = _line(compiled_kernel, monkeypatch)
    state = _state(
        compiled_kernel, line, _spans(compiled_kernel, np.random.default_rng(1), 3, 1), _interferers(np.random.default_rng(7), 3)
    )
    options = {"current_service_id": 0, "bandwidth": 4 * SLOT, "launch_power": 1e-3, "threshold": 10.0}
    for function in (compiled_kernel.summarize_candidate_starts, compiled_kernel.first_feasible_start):
        with pytest.raises(ValueError, match="outside the channel table"):
            function(line, [state], np.zeros(1), [PLAN.num_slots], service_num_slots=4, **options)
        with pytest.raises(ValueError, match="1D"):
            function(line, [state], np.zeros(1), [[1, 2]], service_num_slots=4, **options)
        with pytest.raises(ValueError, match="one entry per link"):
            function(line, [state], np.zeros(2), [1], service_num_slots=4, **options)
    with pytest.raises(ValueError, match="entries"):
        compiled_kernel.path_noise(
            line, [state], np.zeros(1), np.zeros(3), current_service_id=0, bandwidth=1e10, launch_power=1e-3
        )
