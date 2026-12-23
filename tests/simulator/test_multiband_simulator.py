"""Episodes with a band plan: invariants under random traffic and actions,
disruptions caused by Raman scattering, and span updates."""

from __future__ import annotations

import numpy as np
import pytest

from optical_networking_gym import (
    BandPlan,
    MaskMode,
    MultibandQoTEngine,
    SpanUpdate,
    build_scenario,
    make_env,
    select_band_first_fit_action,
    select_heuristic_action,
    select_random_action,
)
from optical_networking_gym.runtime.runtime_state import GUARD_GAP_SLOT

LAZY = {
    "mask_mode": MaskMode.RESOURCE_ONLY,
    "analysis_detail": "resources",
    "enable_observation": False,
    "enable_action_mask": False,
}


def _check_spectrum(env) -> None:
    state, plan = env.simulator.state, env.simulator.config.band_plan
    state.validate_invariants()
    gaps = ~plan.usable_mask()
    assert np.all(state.slot_allocation[:, gaps] == GUARD_GAP_SLOT)
    assert np.all(state.slot_allocation[:, ~gaps] != GUARD_GAP_SLOT)
    for service in state.active_services_by_id.values():
        assert plan.contains_block(service.occupied_slot_start, service.occupied_slot_end_exclusive)


@pytest.mark.parametrize("plan", [BandPlan.c_l(), BandPlan.c_l_s_wide()], ids=str)
def test_random_actions_respect_the_bands(plan: BandPlan) -> None:
    env = make_env(
        config=build_scenario("nobel_eu_multiband_cl", band_plan=plan, k_paths=2, episode_length=150, load=60.0)
    )
    _, info = env.reset(seed=3)
    rng = np.random.default_rng(3)
    at_band_end = 0
    for step in range(150):
        mask = env.action_masks()
        action = select_random_action(mask, rng=rng)
        if step % 3 == 0:
            # Push towards the band edges: the last valid start of the first candidate.
            starts = np.flatnonzero(mask[: plan.num_slots])
            action = int(starts[-1]) if starts.size else action
        _, _, _, _, info = env.step(action)
        assert info["status"] in {"accepted", "rejected_by_agent"}
        allocation = env.simulator.last_transition.allocation
        if allocation.accepted:
            end = allocation.service_slot_start + allocation.service_num_slots
            at_band_end += any(end == band.slot_end == allocation.occupied_slot_end_exclusive for band in plan.bands)
        _check_spectrum(env)
    assert at_band_end > 0  # the last slot of a band is usable


def test_actions_in_the_gap_are_blocked() -> None:
    env = make_env(config=build_scenario("nobel_eu_multiband_cl", k_paths=2, episode_length=10))
    env.reset(seed=1)
    for slot in (384, 400, 423):
        _, _, _, _, info = env.step(slot)
        assert info["status"] == "blocked_resources"
    # A lightpath that would run into the gap.
    _, _, _, _, info = env.step(383)
    assert info["status"] == "blocked_resources"


def test_stored_qot_matches_the_engine() -> None:
    env = make_env(config=build_scenario("nobel_eu_multiband_cls", episode_length=200, **LAZY))
    env.reset(seed=1)
    for _ in range(199):
        env.step(select_band_first_fit_action(env))
        transition = env.simulator.last_transition
        assert transition.osnr >= transition.osnr_requirement
    state = env.simulator.state
    engine = env.simulator.qot_engine
    assert isinstance(engine, MultibandQoTEngine)
    fresh = MultibandQoTEngine(env.simulator.config, env.simulator.topology)
    for service_id in state.active_services_by_id:
        assert engine.recompute_service(state, service_id) == fresh.recompute_service(state, service_id)


def test_disruptions_are_measured_on_arrivals_and_departures() -> None:
    """With ``measure_disruptions`` arrivals and departures refresh the
    lightpaths that share a link, so the stored GSNR is that of the current state.
    Only a lightpath without any such event since its establishment keeps the
    GSNR of the candidate, computed without its own effect on the power profile."""
    env = make_env(
        config=build_scenario(
            "nobel_eu_multiband_cls", episode_length=260, load=150.0, measure_disruptions=True, **LAZY
        )
    )
    env.reset(seed=2)
    simulator = env.simulator
    released = 0
    for _ in range(259):
        before = set(simulator.state.active_services_by_id)
        env.step(select_band_first_fit_action(env))
        released += len(before - set(simulator.state.active_services_by_id))
    assert released > 50
    differences = np.array(
        [
            simulator.qot_engine.recompute_service(simulator.state, service_id).osnr - service.osnr
            for service_id, service in simulator.state.active_services_by_id.items()
        ]
    )
    assert np.all(np.abs(differences) < 0.01)
    assert np.mean(differences == 0.0) > 0.9


def test_reset_restores_the_empty_grid() -> None:
    env = make_env(config=build_scenario("nobel_eu_multiband_cl", episode_length=30, **LAZY))
    env.reset(seed=1)
    first = [select_band_first_fit_action(env)]
    for _ in range(29):
        env.step(first[-1])
        first.append(select_band_first_fit_action(env))
    env.reset(seed=1)
    _check_spectrum(env)
    assert not env.simulator.state.active_services_by_id
    second = [select_band_first_fit_action(env)]
    for _ in range(29):
        env.step(second[-1])
        second.append(select_band_first_fit_action(env))
    assert first == second


def test_span_updates_during_an_episode() -> None:
    env = make_env(config=build_scenario("nobel_eu_multiband_cl", episode_length=80, **LAZY))
    env.reset(seed=1)
    for _ in range(60):
        env.step(select_band_first_fit_action(env))
    state = env.simulator.state
    before = {service_id: service.osnr for service_id, service in state.active_services_by_id.items()}
    env.update_spans(
        [
            SpanUpdate(link.id, index, attenuation_db_per_km=0.22, noise_figure_db=5.5)
            for link in env.simulator.topology.links
            for index in range(len(link.spans))
        ],
        refresh_active_services=True,
    )
    fresh = MultibandQoTEngine(env.simulator.config, env.simulator.topology)
    for service_id, osnr in before.items():
        service = state.active_services_by_id[service_id]
        assert service.osnr < osnr - 1.5
        assert service.osnr == fresh.recompute_service(state, service_id).osnr
    env.step(select_band_first_fit_action(env))


def test_step_trace_with_guard_gaps() -> None:
    env = make_env(config=build_scenario("nobel_eu_multiband_cl", episode_length=5, capture_step_trace=True))
    env.reset(seed=1)
    env.step(380)  # invalid: it would run into the guard gap
    for _ in range(4):
        env.step(select_band_first_fit_action(env))
    trace = env.export_step_trace()
    link = trace["steps"][-1]["post_step_state"]["links"][0]
    assert sum(link["available_slots"]) <= 768
    assert link["slot_allocation"][384:424] == [GUARD_GAP_SLOT] * 40


@pytest.mark.parametrize(
    "name",
    [
        "first_fit", "jocn_ls_bm_ksp", "jocn_bm_ksp_lb", "jocn_ksp_lb_bm", "disruption_aware_first_fit", "random",
        "load_balancing", "lowest_fragmentation", "highest_snr_first_fit", "ksp_best_mod_last_fit", "band_first_fit",
    ],
)  # fmt: skip
def test_every_heuristic_runs_on_a_multiband_network(name: str) -> None:
    plan = BandPlan.from_frequencies("tiny", {"L": (190.0, 190.4), "C": (190.8, 191.2)})
    env = make_env(
        config=build_scenario(
            "nobel_eu_multiband_cl", band_plan=plan, k_paths=2, episode_length=20, load=100.0, measure_disruptions=True
        )
    )
    _, info = env.reset(seed=1)
    for _ in range(20):
        _, _, _, _, info = env.step(select_heuristic_action(name, env, info))
        _check_spectrum(env)
    assert info["episode_services_accepted"] > 5
