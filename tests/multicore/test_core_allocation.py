"""Spectrum of multi-core fibres: a lightpath stays inside the grid of its core, the end of
every core behaves like the end of a single-core grid, and the state keeps the cores apart."""

from __future__ import annotations

import numpy as np
import pytest

from optical_networking_gym import (
    MultiCoreFibre,
    RuntimeState,
    ServiceRequest,
    available_slots_for_path,
    build_first_fit_allocation,
    candidate_start_indices,
    candidate_starts,
    occupied_slot_range,
    path_is_free,
)


def _request(service_id: int) -> ServiceRequest:
    return ServiceRequest(service_id, service_id, 0, 1, 100, 0.0, 1.0 + service_id)


def test_start_slots_never_straddle_two_cores(make_network) -> None:
    network = make_network(3, slots=10)
    free = available_slots_for_path(network.state, network.path())
    assert free.shape == (30,)
    segments = network.config.start_segments
    starts = candidate_start_indices(free, 4, segments)
    # Slots 0 to 6 of every core: the last start of a core needs no guard slot.
    assert starts.tolist() == [10 * core + slot for core in range(3) for slot in range(7)]
    assert candidate_starts(free, required_slots=4, total_slots=30, segments=segments) == tuple(
        starts.tolist()
    )
    # Without segments the same slots would be one grid.
    assert candidate_start_indices(free, 4).size == 27


def test_occupied_slot_range_of_a_core(make_network) -> None:
    segments = make_network(3, slots=10).config.link_segments
    for start, width, expected in (
        (10, 3, (10, 14)),
        (16, 4, (16, 20)),
        (26, 4, (26, 30)),
        (0, 10, (0, 10)),
    ):
        assert (
            occupied_slot_range(
                service_slot_start=start, service_num_slots=width, total_slots=30, segments=segments
            )
            == expected
        )
    with pytest.raises(ValueError, match="inside the grid of one core"):
        occupied_slot_range(
            service_slot_start=8, service_num_slots=4, total_slots=30, segments=segments
        )


def test_provisioning_fills_one_core_and_its_last_slot(make_network) -> None:
    network = make_network(3, slots=10)
    state = network.state
    service = network.add(1, 6, 4, service_id=5)
    assert service.cores == (1,)
    assert (service.occupied_slot_start, service.occupied_slot_end_exclusive) == (16, 20)
    occupied = state.slot_allocation[0].reshape(3, 10) == 5
    assert occupied[1, 6:].all() and occupied.sum() == 4
    assert state.link_core_service_ids[0] == (set(), {5}, set())
    state.validate_invariants()

    network.add(1, 0, 4, service_id=6)  # with a guard slot, up to slot 5 of the core
    assert state.slot_allocation[0, 10:16].tolist() == [6, 6, 6, 6, 6, -1]
    # The guard slot is reserved but dark.
    assert np.count_nonzero(state.slot_power[0]) == 8
    np.testing.assert_allclose(state.slot_power[0, 10:14], 1e-3 / 4)

    before = state.link_core_versions.copy()
    state.apply_release(5)
    assert (state.link_core_versions - before).tolist() == [[0, 1, 0]]
    state.apply_release(6)
    assert np.all(state.slot_allocation == -1)
    assert not state.slot_power.any()
    assert state.link_core_service_ids[0] == (set(), set(), set())
    state.validate_invariants()


@pytest.mark.parametrize(
    ("start", "end", "message"), [(8, 12, "one core"), (7, 10, "one core"), (28, 31, "capacity")]
)
def test_provisioning_across_cores_is_rejected(
    make_network, start: int, end: int, message: str
) -> None:
    """Including a guard slot that would fall into the next core."""
    network = make_network(3, slots=10)
    with pytest.raises(ValueError, match=message):
        network.state.apply_provision(
            request=_request(1),
            path=network.path(),
            service_slot_start=start,
            service_num_slots=end - start,
            occupied_slot_start=start,
            occupied_slot_end_exclusive=end + 1 if end <= 30 else end,
        )
    assert np.all(network.state.slot_allocation == -1)


def test_provisioning_checks_the_given_cores(make_network) -> None:
    network = make_network(3, slots=10, links_km=(100.0, 100.0))
    options = {
        "request": ServiceRequest(0, 1, 0, 2, 100, 0.0, 1.0),
        "path": network.path(),
        "service_num_slots": 2,
    }
    with pytest.raises(ValueError, match="do not match the slots"):
        network.state.apply_provision(service_slot_start=12, cores=(0, 0), **options)
    service = network.state.apply_provision(service_slot_start=12, cores=(1, 1), **options)
    assert service.cores == (1, 1)


def test_first_fit_allocation_uses_every_core(make_network) -> None:
    network = make_network(3, slots=10)
    path = network.path()
    chosen = []
    for service_id in range(7):
        allocation = build_first_fit_allocation(
            network.state, path=path, path_index=0, modulation_index=0, service_num_slots=4
        )
        if not allocation.accepted:
            break
        chosen.append(
            (
                allocation.cores,
                allocation.service_slot_start,
                allocation.occupied_slot_end_exclusive,
            )
        )
        assert path_is_free(
            network.state,
            path,
            service_slot_start=allocation.service_slot_start,
            service_num_slots=4,
        )
        network.add(
            allocation.cores[0], allocation.service_slot_start % 10, 4, service_id=service_id
        )
        assert not path_is_free(
            network.state,
            path,
            service_slot_start=allocation.service_slot_start,
            service_num_slots=4,
        )
    assert chosen == [
        ((0,), 0, 5),
        ((0,), 5, 10),
        ((1,), 10, 15),
        ((1,), 15, 20),
        ((2,), 20, 25),
        ((2,), 25, 30),
    ]


def test_single_core_state_is_what_it_was(make_network) -> None:
    """The per-core view of a single-core network is the state itself, not a copy."""
    network = make_network(None, slots=10)
    state = network.state
    assert state.slot_power is None
    assert np.shares_memory(state.link_core_versions, state.link_versions)
    service = network.add(0, 2, 3, service_id=4)
    assert service.cores == (0,)
    assert state.link_core_service_ids[0][0] is state.link_active_service_ids[0]
    assert state.link_core_versions[0, 0] == state.link_versions[0] == 1
    state.validate_invariants()


def test_validate_invariants_detects_a_wrong_core(make_network) -> None:
    network = make_network(3, slots=10)
    network.add(1, 0, 2, service_id=3)
    network.state.link_core_service_ids[0][1].discard(3)
    with pytest.raises(AssertionError, match="link_core_service_ids"):
        network.state.validate_invariants()
    network.state.link_core_service_ids[0][2].add(3)
    with pytest.raises(AssertionError, match="link_core_service_ids"):
        network.state.validate_invariants()


def test_versions_of_two_states_never_coincide(make_network) -> None:
    network = make_network(MultiCoreFibre(3, None), slots=10)
    other = RuntimeState(network.config, network.topology)
    assert other.link_core_versions[0, 0] != network.state.link_core_versions[0, 0]


def test_one_engine_serves_several_states(make_network) -> None:
    """The caches of the engine never mix the lightpaths of two states."""
    network = make_network(3, slots=40, nli_include_interferers=True)
    network.add(1, 0, 4, service_id=1)
    network.add(0, 10, 4, service_id=2)
    loaded = network.gsnr(0, 0, 4)
    first_state = network.state
    network.state = RuntimeState(network.config, network.topology)
    network.add(1, 20, 4, service_id=1)
    network.add(0, 30, 4, service_id=2)
    assert network.xt(0, 0, 4) == 0.0
    assert network.gsnr(0, 0, 4) > loaded
    network.state = first_state
    assert network.gsnr(0, 0, 4) == loaded
