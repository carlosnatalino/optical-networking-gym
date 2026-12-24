"""Spectrum allocation with a band plan: lightpaths stay inside one band, guard
gaps are never allocated, and the last slot of every band is usable."""

from __future__ import annotations

import numpy as np
import pytest

from optical_networking_gym import (
    Band,
    BandPlan,
    RuntimeState,
    ScenarioConfig,
    ServiceRequest,
    TopologyModel,
    available_slots_for_path,
    build_first_fit_allocation,
    candidate_starts,
    occupied_slot_range,
    path_is_free,
)
from optical_networking_gym.defaults import BUILTIN_TOPOLOGY_DIR
from optical_networking_gym.network.allocation import candidate_start_indices
from optical_networking_gym.runtime.runtime_state import FREE_SLOT, GUARD_GAP_SLOT

# L: slots 0-9, gap 10-12, C: slots 13-20.
PLAN = BandPlan("small", (Band("L", 0, 10), Band("C", 13, 8)), frequency_start=190e12)


@pytest.fixture(scope="module")
def topology() -> TopologyModel:
    return TopologyModel.from_file(BUILTIN_TOPOLOGY_DIR / "ring_4.txt", k_paths=2)


@pytest.fixture
def state(topology: TopologyModel) -> RuntimeState:
    config = ScenarioConfig(
        "bands", "ring_4", 2, PLAN.num_slots, band_plan=PLAN, nli_interferer_psd="actual", nli_modulation_correction="gn"
    )
    return RuntimeState(config, topology)


def _request(topology: TopologyModel, service_id: int = 1) -> ServiceRequest:
    path = topology.paths[0]
    return ServiceRequest(
        request_index=0, service_id=service_id, source_id=path.node_indices[0], destination_id=path.node_indices[-1],
        bit_rate=100, arrival_time=0.0, holding_time=1.0,
    )  # fmt: skip


def test_starts_stay_inside_the_bands() -> None:
    free = PLAN.usable_mask()
    assert candidate_start_indices(free, 4, PLAN).tolist() == [*range(0, 7), *range(13, 18)]
    # The last start of each band leaves no room for a guard slot, and needs none.
    assert candidate_start_indices(free, 8, PLAN).tolist() == [0, 1, 2, 13]
    assert candidate_start_indices(free, 10, PLAN).tolist() == [0]
    assert candidate_start_indices(free, 11, PLAN).size == 0
    assert candidate_starts(free, required_slots=9, total_slots=21, band_plan=PLAN) == (0, 1)
    assert candidate_start_indices(free, 4, PLAN).dtype == np.int32


def test_one_band_behaves_like_the_whole_grid() -> None:
    rng = np.random.default_rng(2)
    plan = BandPlan("one", (Band("C", 0, 60),), frequency_start=190e12)
    for _ in range(50):
        free = rng.random(60) < 0.8
        for slots in (1, 3, 6):
            np.testing.assert_array_equal(
                candidate_start_indices(free, slots, plan), candidate_start_indices(free, slots)
            )


def test_an_occupied_neighbour_still_needs_a_guard_slot() -> None:
    free = PLAN.usable_mask()
    free[17] = False
    assert candidate_start_indices(free, 3, PLAN).tolist() == [*range(0, 8), 13, 18]


def test_occupied_range() -> None:
    options = {"total_slots": 21, "band_plan": PLAN}
    assert occupied_slot_range(service_slot_start=0, service_num_slots=4, **options) == (0, 5)
    assert occupied_slot_range(service_slot_start=6, service_num_slots=4, **options) == (6, 10)
    assert occupied_slot_range(service_slot_start=17, service_num_slots=4, **options) == (17, 21)
    for start, slots in ((8, 4), (9, 6), (11, 1), (8, 8)):
        with pytest.raises(ValueError, match="one band"):
            occupied_slot_range(service_slot_start=start, service_num_slots=slots, **options)


def test_guard_gap_is_neither_free_nor_a_service(state: RuntimeState, topology: TopologyModel) -> None:
    assert np.all(state.slot_allocation[:, 10:13] == GUARD_GAP_SLOT)
    assert int(np.count_nonzero(state.slot_allocation == FREE_SLOT)) == topology.link_count * 18
    assert np.array_equal(available_slots_for_path(state, topology.paths[0]), PLAN.usable_mask())
    allocation = build_first_fit_allocation(
        state, path=topology.paths[0], path_index=0, modulation_index=0, service_num_slots=10
    )
    assert (allocation.service_slot_start, allocation.occupied_slot_end_exclusive) == (0, 10)
    with pytest.raises(ValueError, match="one band"):
        path_is_free(state, topology.paths[0], service_slot_start=8, service_num_slots=6)


@pytest.mark.parametrize(("start", "slots", "end"), [(8, 4, 13), (9, 2, 12), (10, 2, 12), (8, 2, 11), (6, 9, 16)])
def test_state_refuses_the_guard_gap(state, topology, start: int, slots: int, end: int) -> None:
    with pytest.raises(ValueError):
        state.apply_provision(
            request=_request(topology), path=topology.paths[0], service_slot_start=start, service_num_slots=slots,
            occupied_slot_start=start, occupied_slot_end_exclusive=end,
        )  # fmt: skip
    assert not state.active_services_by_id


def test_adjacent_bands_cannot_be_straddled(topology: TopologyModel) -> None:
    plan = BandPlan("adjacent", (Band("L", 0, 10), Band("C", 10, 10)), frequency_start=190e12)
    config = ScenarioConfig(
        "bands", "ring_4", 2, 20, band_plan=plan, nli_interferer_psd="actual", nli_modulation_correction="gn"
    )
    state = RuntimeState(config, topology)
    assert candidate_start_indices(plan.usable_mask(), 6, plan).tolist() == [*range(5), *range(10, 15)]
    with pytest.raises(ValueError, match="one band"):
        state.apply_provision(
            request=_request(topology), path=topology.paths[0], service_slot_start=8, service_num_slots=4,
            occupied_slot_start=8, occupied_slot_end_exclusive=13,
        )  # fmt: skip


def test_release_restores_the_slots(state: RuntimeState, topology: TopologyModel) -> None:
    before = state.slot_allocation.copy()
    state.apply_provision(
        request=_request(topology), path=topology.paths[0], service_slot_start=7, service_num_slots=3,
        occupied_slot_start=7, occupied_slot_end_exclusive=10,
    )  # fmt: skip
    state.validate_invariants()
    state.apply_release(1)
    np.testing.assert_array_equal(state.slot_allocation, before)
