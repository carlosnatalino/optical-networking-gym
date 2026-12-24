"""Core switching: a lightpath keeps its slots along the route and may change core at every
node; the core of each link follows from the scenario's rule."""

from __future__ import annotations

import math

import numpy as np
import pytest

from optical_networking_gym import (
    MaskMode,
    MultiCoreFibre,
    ServiceRequest,
    available_slots_for_path,
    build_first_fit_allocation,
    build_scenario,
    make_env,
    path_is_free,
    select_core_first_fit_action,
    select_core_first_fit_decision,
    select_heuristic_action,
)
from optical_networking_gym.network.allocation import (
    core_path_at,
    core_paths_at,
    core_switching_starts,
)

RULES = ("first_fit", "least_crosstalk")
SMALL = {"k_paths": 2, "num_spectrum_resources": 24, "episode_length": 60, "load": 150.0}


def _occupy(network, density: float, seed: int) -> None:
    """Random lightpaths of one link each."""
    rng = np.random.default_rng(seed)
    service_id = 1
    for link in range(network.topology.link_count):
        for core in range(network.config.num_cores):
            for slot in range(0, network.config.num_spectrum_resources - 3, 4):
                if rng.random() < density:
                    width = int(rng.integers(1, 4))
                    network.add(
                        slot=slot,
                        width=width,
                        service_id=service_id,
                        path=network.path(link),
                        cores=(core,),
                    )
                    service_id += 1


def _fits(network, link: int, core: int, start: int, width: int) -> bool:
    slots = network.config.num_spectrum_resources
    grid = network.state.slot_allocation[link].reshape(network.config.num_cores, slots)[core]
    return start + width <= slots and bool(np.all(grid[start : start + width + 1] == -1))


@pytest.mark.parametrize("rule", RULES)
@pytest.mark.parametrize("density", [0.0, 0.5, 0.8])
def test_start_slots_and_core_paths_against_brute_force(
    make_network, rule: str, density: float
) -> None:
    network = make_network(
        MultiCoreFibre(4, -55.0), links_km=(100.0, 80.0, 60.0), slots=20, core_switching=rule
    )
    _occupy(network, density, seed=7)
    state, path = network.state, network.path()
    adjacency = np.array(network.config.resolved_multicore_fibre.layout.adjacency)
    lit = state.slot_power.reshape(3, 4, 20) > 0.0
    for width in (1, 2, 5):
        expected = [
            start
            for start in range(20)
            if all(
                any(_fits(network, link, core, start, width) for core in range(4))
                for link in range(3)
            )
        ]
        starts = core_switching_starts(state, path, width)
        assert starts.tolist() == expected
        core_paths = core_paths_at(state, path, starts, width)
        assert core_paths.shape == (len(expected), 3)
        for start, cores in zip(expected, core_paths.tolist()):
            assert core_path_at(state, path, start, width) == tuple(cores)
            for link, core in enumerate(cores):
                options = [other for other in range(4) if _fits(network, link, other, start, width)]
                if rule == "least_crosstalk":
                    exposure = {
                        other: float((adjacency[other] @ lit[link, :, start : start + width]).sum())
                        for other in options
                    }
                    options = [
                        other for other in options if exposure[other] == min(exposure.values())
                    ]
                assert core == options[0]
    assert core_switching_starts(state, path, 21).size == 0
    slots = available_slots_for_path(state, path)
    occupied = state.slot_allocation.reshape(3, 4, 20) != -1
    np.testing.assert_array_equal(slots, ~occupied.all(axis=1).any(axis=0))


def test_the_worst_case_rule_picks_the_core_with_fewest_neighbours(make_network) -> None:
    """KSP-LNCP-FF of Teng et al.: with every neighbour counted as lit, the outer cores of a
    7-core fibre come before the centre, and the tips of the 12-core star before the rest."""
    for cores, last_exposed in ((7, 6), (12, 6)):
        network = make_network(cores, slots=8, core_switching="least_crosstalk", xt_loading="full")
        used = []
        for service_id in range(cores):
            (core,) = core_path_at(network.state, network.path(), 0, 8)
            used.append(core)
            network.add(slot=0, width=8, service_id=service_id, cores=(core,))
        assert used == list(range(cores))
        counts = network.config.resolved_multicore_fibre.layout.neighbour_counts
        assert counts[last_exposed] > counts[last_exposed - 1]


def test_switching_serves_what_continuity_cannot(make_network) -> None:
    """Core 0 is free on the first link only, and core 1 on the second one only."""
    for rule, expected in ((None, None), ("first_fit", (0, 1))):
        network = make_network(3, links_km=(100.0, 100.0), slots=8, core_switching=rule)
        service_id = 1
        for link, busy in ((0, (1, 2)), (1, (0, 2))):
            for core in busy:
                network.add(
                    core,
                    0,
                    8,
                    service_id=service_id,
                    path=network.path(link),
                    cores=(core,) if rule else None,
                )
                service_id += 1
        allocation = build_first_fit_allocation(
            network.state,
            path=network.path(),
            path_index=0,
            modulation_index=0,
            service_num_slots=3,
        )
        assert allocation.accepted is (rule is not None)
        assert allocation.cores == expected
        if rule is not None:
            assert allocation.service_slot_start == 0
            assert path_is_free(
                network.state, network.path(), service_slot_start=0, service_num_slots=3
            )
            network.add(slot=0, width=3, service_id=99, cores=allocation.cores)
            assert not path_is_free(
                network.state, network.path(), service_slot_start=0, service_num_slots=3
            )


def test_provision_and_release_in_different_cores(make_network) -> None:
    network = make_network(3, links_km=(100.0, 100.0), slots=10, core_switching="first_fit")
    state = network.state
    service = network.add(slot=2, width=3, service_id=9, cores=(2, 1))
    assert service.cores == (2, 1)
    grid = state.slot_allocation.reshape(2, 3, 10)
    assert np.argwhere(grid == 9).tolist() == [[0, 2, slot] for slot in range(2, 6)] + [
        [1, 1, slot] for slot in range(2, 6)
    ]
    power = state.slot_power.reshape(2, 3, 10)
    assert np.count_nonzero(power) == 6 and np.count_nonzero(power[0, 2, 2:5]) == 3
    assert state.link_core_service_ids == ((set(), set(), {9}), (set(), {9}, set()))
    state.validate_invariants()
    with pytest.raises(ValueError, match="overlaps"):
        network.add(slot=5, width=2, service_id=10, cores=(2, 0))
    state.apply_release(9)
    assert np.all(state.slot_allocation == -1) and not state.slot_power.any()
    state.validate_invariants()


def test_provisioning_needs_valid_cores(make_network) -> None:
    network = make_network(3, links_km=(100.0, 100.0), slots=10, core_switching="first_fit")
    options = {
        "request": ServiceRequest(0, 1, 0, 2, 100, 0.0, 1.0), "path": network.path(), "service_slot_start": 0,
        "service_num_slots": 2,
    }  # fmt: skip
    for cores, message in ((None, "needs the core"), ((0,), "one core"), ((0, 3), "one core")):
        with pytest.raises(ValueError, match=message):
            network.state.apply_provision(cores=cores, **options)
    network.add(slot=0, width=10, service_id=1, path=network.path(0), cores=(0,))
    network.add(slot=0, width=10, service_id=2, path=network.path(0), cores=(1,))
    network.add(slot=0, width=10, service_id=3, path=network.path(0), cores=(2,))
    with pytest.raises(ValueError, match="no core of some link"):
        core_path_at(network.state, network.path(), 0, 2)


def test_qot_follows_the_core_of_every_link(make_network) -> None:
    network = make_network(
        MultiCoreFibre(7, -50.0, 0.0),
        links_km=(100.0, 200.0),
        core_switching="first_fit",
        nli_include_interferers=True,
    )
    network.add(slot=0, width=4, service_id=1, path=network.path(0), cores=(1,))
    network.add(slot=0, width=4, service_id=2, path=network.path(1), cores=(1,))
    h = 1e-5
    # Core 0 is next to core 1, core 3 is not.
    for cores, crosstalk in (((0, 0), 300.0), ((0, 3), 100.0), ((3, 0), 200.0), ((3, 3), 0.0)):
        assert network.xt(cores=cores) == pytest.approx(h * crosstalk, rel=1e-12)
    # NLI from the same core only.
    isolated = network.gsnr(slot=6, cores=(3, 3))
    assert network.gsnr(slot=6, cores=(1, 3)) < isolated
    assert network.gsnr(slot=6, cores=(3, 1)) < network.gsnr(slot=6, cores=(1, 3))
    # The reverse of the route uses the same cores in the opposite order.
    backward = network.path(1, 0)
    assert network.gsnr(slot=1, path=backward, cores=(3, 0)) == network.gsnr(slot=1, cores=(0, 3))
    # Without explicit cores the rule picks them from the state: core 0 on both links.
    assert network.xt() == pytest.approx(h * 300.0, rel=1e-12)
    service = network.add(slot=0, width=4, service_id=3, cores=(0, 3))
    assert network.engine.services_impacted_by(network.state, service) == (1,)
    breakdown = network.engine.service_noise_breakdown(network.state, 3)
    np.testing.assert_allclose(breakdown.link_xt_nsr, [h * 100.0, 0.0])


@pytest.mark.parametrize("rule", RULES)
def test_batch_and_single_evaluations_agree(make_network, rule: str) -> None:
    network = make_network(
        MultiCoreFibre(4, -45.0),
        links_km=(120.0, 300.0),
        slots=24,
        core_switching=rule,
        nli_include_interferers=True,
    )
    _occupy(network, 0.6, seed=2)
    path, modulation = network.path(), network.config.modulations[0]
    starts = core_switching_starts(network.state, path, 2)
    assert (
        len({tuple(cores) for cores in core_paths_at(network.state, path, starts, 2).tolist()}) > 1
    )
    common = {
        "state": network.state, "service_id": 0, "path": path, "modulation": modulation, "service_num_slots": 2,
    }  # fmt: skip
    batch = network.engine.summarize_candidate_starts(candidate_starts=starts, **common)
    singles = [
        network.engine.summarize_candidate_at(service_slot_start=int(start), **common)
        for start in starts
    ]
    np.testing.assert_array_equal(batch.osnr_margin, [single.osnr_margin for single in singles])
    np.testing.assert_array_equal(
        batch.meets_threshold, [single.meets_threshold for single in singles]
    )
    crosstalk = network.engine.crosstalk_at_starts(
        network.state, path=path, service_num_slots=2, candidate_starts=starts, launch_power=1e-3
    )
    np.testing.assert_allclose(
        crosstalk, [10 ** (single.xt_db / 10) for single in singles], rtol=1e-12, atol=1e-300
    )


@pytest.mark.parametrize("rule", RULES)
def test_episode_with_core_switching(rule: str) -> None:
    config = build_scenario(
        "nobel_eu_multicore_4",
        core_switching=rule,
        measure_disruptions=True,
        multicore_fibre=MultiCoreFibre(4, -50.0),
        **SMALL,
    )
    env = make_env(config=config)
    _, info = env.reset(seed=3)
    # The action space is that of a single-core network, whatever the number of cores.
    assert env.action_space.n == 2 * config.resolved_modulations_to_consider * 24 + 1
    rng = np.random.default_rng(3)
    switched = 0
    for _ in range(60):
        actions = np.flatnonzero(env.action_masks())
        _, _, _, _, info = env.step(int(rng.choice(actions[:-1] if actions.size > 1 else actions)))
        env.simulator.state.validate_invariants()
        if info["status"] == "accepted":
            cores = info["chosen_cores"]
            service = env.simulator.state.active_services_by_id.get(
                env.simulator.last_transition.request.service_id
            )
            assert service is None or service.cores == cores
            switched += len(set(cores)) > 1
    assert switched > 0


def test_lazy_and_masked_decisions_agree_with_core_switching() -> None:
    options = {
        "core_switching": "least_crosstalk",
        "multicore_fibre": MultiCoreFibre(4, -50.0),
        **SMALL,
    }
    masked = make_env(config=build_scenario("nobel_eu_multicore_4", **options))
    lazy = make_env(
        config=build_scenario(
            "nobel_eu_multicore_4", mask_mode=MaskMode.RESOURCE_ONLY, analysis_detail="resources",
            enable_observation=False, enable_action_mask=False, **options,
        )
    )  # fmt: skip
    for env in (masked, lazy):
        env.reset(seed=2)
    for step in range(60):
        search = ("core_first", "least_crosstalk")[step % 2]
        actions = [select_core_first_fit_action(env, search=search) for env in (masked, lazy)]
        assert actions[0] == actions[1]
        for env in (masked, lazy):
            env.step(actions[0])
    with pytest.raises(ValueError, match="core continuity"):
        select_core_first_fit_decision(lazy, search="opposite_ends")


def test_trace_and_heuristics_with_core_switching() -> None:
    options = {**SMALL, "episode_length": 12}
    env = make_env(
        config=build_scenario(
            "nobel_eu_multicore_4", core_switching="first_fit", capture_step_trace=True, **options
        )
    )
    _, info = env.reset(seed=1)
    env.step(23)  # no room for the lightpath at the last slot: rejected, and still traced
    for name in (
        "first_fit", "jocn_bm_ksp_lb", "disruption_aware_first_fit", "load_balancing", "lowest_fragmentation",
        "highest_snr_first_fit", "ksp_best_mod_last_fit", "core_first_fit", "core_first_fit_least_crosstalk_protected",
    ):  # fmt: skip
        _, _, _, _, info = env.step(select_heuristic_action(name, env, info))
    trace = env.export_step_trace()
    assert trace["header"]["num_cores"] == 4
    assert trace["header"]["core_switching"] == "first_fit"
    services = trace["steps"][-1]["post_action_state"]["active_services"]
    assert all(len(service["cores"]) == len(service["path_link_ids"]) for service in services)


def test_switching_blocks_less_than_continuity_with_the_same_heuristic() -> None:
    """Published for this environment and heuristic: 2.7 % against 3.6 % blocking (Teng et
    al., JOCN 2024, Fig. 9, digitised). Here with a short run."""
    blocked = {}
    for rule in (None, "least_crosstalk"):
        config = build_scenario(
            "nsfnet_teng_2024_3core", core_switching=rule, mask_mode=MaskMode.RESOURCE_ONLY, load=550.0,
            analysis_detail="resources", enable_observation=False, enable_action_mask=False, episode_length=2_500,
        )  # fmt: skip
        env = make_env(config=config)
        env.reset(seed=5)
        for _ in range(2_500):
            _, _, _, _, info = env.step(select_core_first_fit_action(env))
        blocked[rule] = info["episode_service_blocking_rate"]
    assert 0.0 < blocked["least_crosstalk"] < blocked[None] < 0.15
    assert not math.isnan(blocked[None])
