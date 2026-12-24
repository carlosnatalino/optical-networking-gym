"""Episodes with multi-core fibres: invariants under random traffic, disruptions of the
lightpaths of adjacent cores and their recovery, span updates, traces and heuristics."""

from __future__ import annotations

import numpy as np
import pytest

from optical_networking_gym import (
    MaskMode,
    MultiCoreFibre,
    QoTEngine,
    SpanUpdate,
    build_scenario,
    make_env,
    select_core_first_fit_action,
    select_heuristic_action,
    select_random_action,
)
from optical_networking_gym.runtime.action_codec import decode_action, encode_action

LAZY = {
    "mask_mode": MaskMode.RESOURCE_ONLY,
    "analysis_detail": "resources",
    "enable_observation": False,
    "enable_action_mask": False,
}
SMALL = {"k_paths": 2, "num_spectrum_resources": 24}


def _check(env) -> None:
    state, config = env.simulator.state, env.simulator.config
    state.validate_invariants()
    for service in state.active_services_by_id.values():
        first, _ = config.core_and_slot(service.occupied_slot_start)
        last, _ = config.core_and_slot(service.occupied_slot_end_exclusive - 1)
        assert first == last == service.cores[0]
        assert set(service.cores) == {first}
    lit = state.slot_power > 0.0
    assert np.all(state.slot_allocation[lit] != -1)


@pytest.mark.parametrize("fibre", [3, 7, 12, MultiCoreFibre(4, -45.0)], ids=str)
def test_random_actions_respect_the_cores(fibre: object) -> None:
    env = make_env(
        config=build_scenario(
            "nobel_eu_multicore_7", multicore_fibre=fibre, episode_length=120, load=200.0, **SMALL
        )
    )
    _, info = env.reset(seed=3)
    rng = np.random.default_rng(3)
    slots = SMALL["num_spectrum_resources"]
    at_core_end = 0
    used_cores = set()
    for step in range(120):
        mask = env.action_masks()
        action = select_random_action(mask, rng=rng)
        if step % 3 == 0:
            # Push towards the end of a core: the last valid start of some core.
            core = int(rng.integers(env.simulator.config.num_cores))
            starts = np.flatnonzero(mask[core * slots : (core + 1) * slots])
            action = core * slots + int(starts[-1]) if starts.size else action
        _, _, _, _, info = env.step(action)
        assert info["status"] in {"accepted", "rejected_by_agent"}
        allocation = env.simulator.last_transition.allocation
        if allocation.accepted:
            end = allocation.service_slot_start + allocation.service_num_slots
            at_core_end += end % slots == 0 and allocation.occupied_slot_end_exclusive == end
            used_cores.add(info["chosen_cores"][0])
            assert info["chosen_cores"][0] == info["chosen_slot"] // slots
        _check(env)
    assert at_core_end > 0  # the last slot of every core is usable
    assert len(used_cores) == env.simulator.config.num_cores


def test_a_lightpath_across_two_cores_is_blocked() -> None:
    env = make_env(
        config=build_scenario("nobel_eu_multicore_4", bit_rates=(400,), episode_length=3, **SMALL)
    )
    env.reset(seed=1)
    _, _, _, _, info = env.step(23)  # last slot of core 0: the lightpath would run into core 1
    assert info["status"] == "blocked_resources"
    assert "chosen_cores" not in info


def test_the_core_is_part_of_the_action() -> None:
    config = build_scenario("nobel_eu_multicore_4", **SMALL)
    action = encode_action(
        config, path_index=1, modulation_offset=2, initial_slot=config.slot_index(3, 5)
    )
    decoded = decode_action(config, action)
    assert decoded is not None
    assert (decoded.path_index, decoded.modulation_offset) == (1, 2)
    assert config.core_and_slot(decoded.initial_slot) == (3, 5)


def test_core_zero_without_crosstalk_is_the_single_core_simulator() -> None:
    """The same lightpaths in core 0 of a bundle of four fibres and in a single fibre: the
    same GSNR, bit for bit, on every step, disruptions included."""
    options = {"measure_disruptions": True, "load": 210.0, "episode_length": 400}
    single = make_env(config=build_scenario("jocn_benchmark", **options, **LAZY))
    bundle = make_env(
        config=build_scenario(
            "jocn_benchmark", multicore_fibre=MultiCoreFibre(4, None), **options, **LAZY
        )
    )
    for env in (single, bundle):
        env.reset(seed=4)
    disrupted = 0
    for _ in range(400):
        action = select_core_first_fit_action(single)
        decoded = decode_action(single.simulator.config, action)
        other = bundle.simulator.total_actions - 1
        if decoded is not None:
            other = encode_action(
                bundle.simulator.config,
                path_index=decoded.path_index,
                modulation_offset=decoded.modulation_offset,
                initial_slot=decoded.initial_slot,
            )
        infos = [single.step(action)[4], bundle.step(other)[4]]
        for key in ("status", "osnr", "episode_disrupted_services"):
            assert infos[0][key] == infos[1][key]
        disrupted = infos[0]["episode_disrupted_services"]
    assert disrupted > 0
    states = [env.simulator.state for env in (single, bundle)]
    assert states[0].service_qot_by_id == states[1].service_qot_by_id


def test_stored_qot_is_that_of_the_current_state() -> None:
    """With ``measure_disruptions`` every arrival and departure refreshes the lightpaths it
    couples to, in the same core and in the adjacent ones, and no other."""
    env = make_env(
        config=build_scenario(
            "nobel_eu_multicore_7", multicore_fibre=MultiCoreFibre(7, -50.0), episode_length=700, load=300.0,
            measure_disruptions=True, nli_interferer_psd="actual", **LAZY,
        )
    )  # fmt: skip
    env.reset(seed=2)
    for step in range(699):
        search = ("spectrum_first", "core_first")[step % 2]
        env.step(select_core_first_fit_action(env, search=search))
    simulator = env.simulator
    fresh = QoTEngine(simulator.config, simulator.topology)
    crosstalk = []
    for service_id, service in simulator.state.active_services_by_id.items():
        update = fresh.recompute_service(simulator.state, service_id)
        # Up to rounding: the crosstalk is a difference of running sums over the core.
        assert service.nli == update.nli
        assert (service.osnr, service.xt_db) == pytest.approx(
            (update.osnr, update.xt_db), rel=1e-12
        )
        crosstalk.append(update.xt_db)
    assert np.isfinite(crosstalk).mean() > 0.4
    assert simulator.statistics.disrupted_services > 0


def test_an_arrival_disrupts_an_adjacent_core_and_a_departure_restores_it() -> None:
    """A lightpath in core 0 with an efficient format, and a later one with a robust format
    in the same slots of core 1. The crosstalk is mutual, but only the first one is close
    enough to its limit to fail."""
    config = build_scenario(
        "ring4_quickstart", multicore_fibre=MultiCoreFibre(3, -40.0, 0.0), measure_disruptions=True,
        nli_include_interferers=False, bit_rates=(100,), load=1_000.0, mean_holding_time=1e6, episode_length=30,
    )  # fmt: skip
    env = make_env(config=config)
    env.reset(seed=1)
    simulator, state = env.simulator, env.simulator.state
    analysis = simulator.current_analysis
    env.step(int(np.flatnonzero(env.action_masks())[0]))
    victim = state.active_services_by_id[simulator.last_transition.request.service_id]
    assert victim.cores[0] == 0 and victim.modulation.name == "16QAM" and len(analysis.paths) == 2
    before, limit = victim.osnr, victim.modulation.minimum_osnr
    assert victim.xt_db == -np.inf and before > limit

    def couples(action: int) -> bool:
        decoded = decode_action(config, action)
        if decoded is None:
            return False
        path = simulator.current_analysis.paths[decoded.path_index]
        return config.core_and_slot(decoded.initial_slot) == (
            1,
            victim.service_slot_start,
        ) and bool(set(path.link_ids) & set(victim.link_ids))

    for _ in range(12):
        choices = [
            action for action in np.flatnonzero(env.action_masks()).tolist() if couples(action)
        ]
        env.step(choices[0] if choices else simulator.total_actions - 1)
        if victim.xt_db > -np.inf:
            break
    other = simulator.last_transition
    assert other.accepted and other.disrupted_services == 1
    assert victim.osnr < limit < before
    assert victim.is_disrupted

    # The departure of the other lightpath restores the first one exactly.
    state.apply_release(other.request.service_id)
    update = simulator.qot_engine.recompute_service(state, victim.service_id)
    assert (update.osnr, update.xt_db) == (before, -np.inf)


def test_drop_on_disruption_releases_the_harmed_lightpath() -> None:
    env = make_env(
        config=build_scenario(
            "nobel_eu_multicore_4", multicore_fibre=MultiCoreFibre(4, -48.0), episode_length=500, load=300.0,
            measure_disruptions=True, drop_on_disruption=True, **LAZY,
        )
    )  # fmt: skip
    env.reset(seed=2)
    for _ in range(500):
        _, _, _, _, info = env.step(select_core_first_fit_action(env, search="spectrum_first"))
    statistics = env.simulator.statistics
    assert statistics.services_dropped_qot == statistics.disrupted_services > 0
    assert len(env.simulator.state.disrupted_services_by_id) == statistics.services_dropped_qot
    _check(env)
    # Nobody left behind below the limit.
    engine, state = env.simulator.qot_engine, env.simulator.state
    for service_id, service in state.active_services_by_id.items():
        assert (
            engine.service_margin_db(
                service.modulation, engine.recompute_service(state, service_id)
            )
            >= 0.0
        )


def test_threshold_mode_counts_disruptions_by_crosstalk() -> None:
    """Reach table plus load-dependent crosstalk threshold: a disruption is a lightpath
    whose crosstalk went over the limit of its format."""
    env = make_env(
        config=build_scenario(
            "nsfnet_teng_2024_7core", multicore_fibre=MultiCoreFibre(7, -58.0, 0.0), xt_loading="actual",
            episode_length=900, load=900.0, measure_disruptions=True, num_spectrum_resources=60, **LAZY,
        )
    )  # fmt: skip
    env.reset(seed=2)
    for _ in range(900):
        env.step(select_core_first_fit_action(env, search="spectrum_first"))
    simulator = env.simulator
    engine, state = simulator.qot_engine, simulator.state
    over = {
        service_id
        for service_id, service in state.active_services_by_id.items()
        if engine.recompute_service(state, service_id).xt_margin_db < 0.0
    }
    assert over
    assert over <= simulator._disrupted_service_ids
    assert simulator.statistics.disrupted_services == len(simulator._disrupted_service_ids)


@pytest.mark.parametrize("loading", ["full", "off"])
def test_static_loadings_do_not_follow_the_traffic(loading: str) -> None:
    env = make_env(
        config=build_scenario(
            "nobel_eu_multicore_7",
            xt_loading=loading,
            nli_include_interferers=False,
            episode_length=150,
            **LAZY,
        )
    )
    env.reset(seed=1)
    for _ in range(149):
        env.step(select_core_first_fit_action(env, search="spectrum_first"))
    simulator = env.simulator
    for service_id, service in simulator.state.active_services_by_id.items():
        update = simulator.qot_engine.recompute_service(simulator.state, service_id)
        assert (update.osnr, update.xt_db) == (service.established_osnr, service.xt_db)
        assert np.isfinite(service.xt_db) == (loading == "full")


def test_span_updates_during_an_episode() -> None:
    env = make_env(config=build_scenario("nobel_eu_multicore_4", episode_length=200, **LAZY))
    env.reset(seed=1)
    for _ in range(150):
        env.step(select_core_first_fit_action(env, search="spectrum_first"))
    simulator = env.simulator
    before = {
        service_id: simulator.qot_engine.recompute_service(simulator.state, service_id)
        for service_id in simulator.state.active_services_by_id
    }
    env.update_spans(
        [
            SpanUpdate(link.id, index, attenuation_db_per_km=0.22, noise_figure_db=5.5)
            for link in simulator.topology.links
            for index in range(len(link.spans))
        ],
        refresh_active_services=True,
    )
    fresh = QoTEngine(simulator.config, simulator.topology)
    for service_id, update in before.items():
        service = simulator.state.active_services_by_id[service_id]
        assert service.osnr < update.osnr
        assert service.xt_db == update.xt_db  # the crosstalk does not age
        assert service.osnr == fresh.recompute_service(simulator.state, service_id).osnr
    env.step(select_core_first_fit_action(env))


def test_reset_restores_the_network() -> None:
    env = make_env(
        config=build_scenario("nobel_eu_multicore_4", episode_length=60, load=400.0, **LAZY)
    )
    runs = []
    for _ in range(2):
        env.reset(seed=1)
        assert not env.simulator.state.active_services_by_id
        actions = []
        for _ in range(60):
            actions.append(select_core_first_fit_action(env, search="least_crosstalk"))
            env.step(actions[-1])
        runs.append((actions, env.simulator.state.service_qot_by_id))
    assert runs[0] == runs[1]


def test_step_trace_tells_the_cores() -> None:
    env = make_env(
        config=build_scenario(
            "nobel_eu_multicore_4", episode_length=6, capture_step_trace=True, **SMALL
        )
    )
    env.reset(seed=1)
    env.step(23)  # the lightpath would run into the next core: blocked, and still traced
    for _ in range(5):
        env.step(select_core_first_fit_action(env))
    trace = env.export_step_trace()
    assert trace["steps"][0]["outcome"]["status"] in {"accepted", "blocked_resources"}
    assert trace["header"]["num_cores"] == 4
    assert trace["header"]["num_spectrum_resources"] == 24
    state = trace["steps"][-1]["post_step_state"]
    assert len(state["links"][0]["slot_allocation"]) == 4 * 24
    for service in state["active_services"]:
        assert service["cores"] == [service["service_slot_start"] // 24] * len(
            service["path_link_ids"]
        )
    single = make_env(
        config=build_scenario("jocn_benchmark", episode_length=1, capture_step_trace=True, **SMALL)
    )
    single.reset(seed=1)
    single.step(0)
    assert "num_cores" not in single.export_step_trace()["header"]


@pytest.mark.parametrize(
    "name",
    [
        "first_fit", "jocn_ls_bm_ksp", "jocn_bm_ksp_lb", "jocn_ksp_lb_bm", "disruption_aware_first_fit", "random",
        "load_balancing", "lowest_fragmentation", "highest_snr_first_fit", "ksp_best_mod_last_fit", "core_first_fit",
        "core_first_fit_groups", "core_first_fit_spectrum_first", "core_first_fit_least_crosstalk",
        "core_first_fit_opposite_ends", "core_first_fit_protected", "core-first-fit-opposite-ends-protected",
    ],
)  # fmt: skip
def test_every_heuristic_runs_on_a_multicore_network(name: str) -> None:
    env = make_env(
        config=build_scenario(
            "nobel_eu_multicore_4", episode_length=25, load=100.0, measure_disruptions=True, **SMALL
        )
    )
    _, info = env.reset(seed=1)
    for _ in range(25):
        _, _, _, _, info = env.step(select_heuristic_action(name, env, info))
        _check(env)
    assert info["episode_services_accepted"] > 10
