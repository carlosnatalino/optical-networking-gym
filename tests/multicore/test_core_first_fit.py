"""Core-aware first fit: search orders, lazy evaluation, protection of the established
lightpaths and blocking causes."""

from __future__ import annotations

import numpy as np
import pytest

from optical_networking_gym import (
    HEURISTIC_NAMES,
    MaskMode,
    MultiCoreFibre,
    build_scenario,
    make_env,
    select_core_first_fit_action,
    select_core_first_fit_decision,
    select_heuristic_action,
)
from optical_networking_gym.heuristics import CORE_SEARCHES
from optical_networking_gym.runtime.action_codec import decode_action

LAZY = {
    "mask_mode": MaskMode.RESOURCE_ONLY,
    "analysis_detail": "resources",
    "enable_observation": False,
    "enable_action_mask": False,
}
SMALL = {"k_paths": 2, "num_spectrum_resources": 32}


def _env(
    name: str = "nobel_eu_multicore_7", *, lazy: bool = True, seed: int = 1, **options: object
):
    env = make_env(config=build_scenario(name, **{**(LAZY if lazy else {}), **options}))
    env.reset(seed=seed)
    return env


def _placements(env, count: int, **options: object) -> list[tuple[int, int, int]]:
    """Core, first slot and number of slots of the next ``count`` lightpaths."""
    placed = []
    for _ in range(count):
        action = select_core_first_fit_action(env, **options)
        env.step(action)
        allocation = env.simulator.last_transition.allocation
        assert allocation.accepted
        core, slot = env.simulator.config.core_and_slot(allocation.service_slot_start)
        placed.append((core, slot, allocation.service_num_slots))
    return placed


# One pair of nodes and one bit rate, so every request competes for the same slots.
SAME_REQUESTS = {
    "bit_rates": (100,), "num_spectrum_resources": 12, "load": 1e6, "mean_holding_time": 1e9, "k_paths": 1,
    "modulations": "QPSK", "multicore_fibre": MultiCoreFibre(7, -80.0), "nli_include_interferers": False,
}  # fmt: skip


@pytest.fixture
def one_link_env(tmp_path):
    """Two nodes, one 100 km link, seven cores of 12 slots and lightpaths of 4 slots: two
    lightpaths fit in a core, at slots 0 to 4 and 5 to 8."""
    (tmp_path / "pair.txt").write_text("2\n1\n1 2 100\n")

    def build(**options: object):
        return _env(topology_id="pair", topology_dir=tmp_path, **{**SAME_REQUESTS, **options})

    return build


def test_core_first_fills_the_cores_from_the_outside_in(one_link_env) -> None:
    placed = _placements(one_link_env(), 14)
    assert placed == [(core, slot, 4) for core in range(7) for slot in (0, 5)]


def test_spectrum_first_uses_the_same_slots_in_every_core(one_link_env) -> None:
    placed = _placements(one_link_env(), 14, search="spectrum_first")
    assert placed == [(core, slot, 4) for slot in (0, 5) for core in range(7)]


@pytest.mark.parametrize(
    ("order", "cores"),
    [("groups", [0, 2, 4, 1, 3, 5, 6]), ((6, 0, 5, 1, 4, 2, 3), [6, 0, 5, 1, 4, 2, 3])],
)
def test_core_order(one_link_env, order: object, cores: list[int]) -> None:
    placed = _placements(one_link_env(), 14, core_order=order)
    assert [core for core, _, _ in placed] == [core for core in cores for _ in range(2)]
    placed = _placements(one_link_env(), 7, search="spectrum_first", core_order=order)
    assert [core for core, _, _ in placed] == cores


def test_opposite_ends_keeps_adjacent_cores_apart(one_link_env) -> None:
    """The first group of cores fills the band upwards, the second one downwards, and the
    centre starts in the middle."""
    placed = _placements(one_link_env(), 13, search="opposite_ends", core_order="groups")
    first = {core: slot for core, slot, _ in reversed(placed)}
    assert first == {0: 0, 2: 0, 4: 0, 1: 8, 3: 8, 5: 8, 6: 4}
    # With one lightpath per core nothing overlaps between neighbours of the ring.
    env = one_link_env()
    for core in (0, 1, 2, 3):
        action = select_core_first_fit_action(
            env,
            search="opposite_ends",
            core_order=[core, *(other for other in range(7) if other != core)],
        )
        env.step(action)
    crosstalk = [service.xt_db for service in env.simulator.state.active_services_by_id.values()]
    assert crosstalk == [-np.inf] * 4


def test_least_crosstalk_avoids_lit_neighbours(one_link_env) -> None:
    env = one_link_env()
    placed = _placements(env, 6, search="least_crosstalk")
    # Slot 0 of core 0; no overlap for cores 0, 2 and 4; then the next dark block.
    assert placed[:3] == [(0, 0, 4), (2, 0, 4), (4, 0, 4)]
    assert all(
        service.xt_db == -np.inf for service in env.simulator.state.active_services_by_id.values()
    )
    # Without crosstalk the order is that of "spectrum_first".
    options = {"multicore_fibre": MultiCoreFibre(7, None)}
    assert _placements(one_link_env(**options), 9, search="least_crosstalk") == _placements(
        one_link_env(**options), 9, search="spectrum_first"
    )


@pytest.mark.parametrize("search", CORE_SEARCHES)
@pytest.mark.parametrize(
    "options",
    [{}, {"setup_margin_db": 1.0, "protect_established": True}],
    ids=["plain", "protected"],
)
def test_lazy_and_masked_decisions_agree(search: str, options: dict[str, object]) -> None:
    scenario = {"episode_length": 80, "load": 400.0, "measure_disruptions": True, **SMALL}
    envs = [_env("nobel_eu_multicore_4", lazy=lazy, **scenario) for lazy in (False, True)]
    decisions = set()
    for _ in range(80):
        results = [
            select_core_first_fit_decision(env, search=search, core_order="groups", **options)
            for env in envs
        ]
        assert results[0] == results[1]
        decisions.add(results[0][1:])
        for env, (action, _, _) in zip(envs, results):
            env.step(action)
    assert (False, False) in decisions


def test_protection_avoids_every_disruption() -> None:
    scenario = {
        "episode_length": 700, "load": 500.0, "measure_disruptions": True, "multicore_fibre": MultiCoreFibre(4, -52.0),
    }  # fmt: skip
    outcome = {}
    for protect in (False, True):
        env = _env("nobel_eu_multicore_4", **scenario)
        for _ in range(700):
            _, _, _, _, info = env.step(
                select_core_first_fit_action(env, setup_margin_db=1.0, protect_established=protect)
            )
        engine, state = env.simulator.qot_engine, env.simulator.state
        margins = [
            engine.service_margin_db(
                service.modulation, engine.recompute_service(state, service_id)
            )
            for service_id, service in state.active_services_by_id.items()
        ]
        outcome[protect] = (env.simulator.statistics.disrupted_services, min(margins))
    assert outcome[False][0] > 0 and outcome[False][1] < 0.0
    assert outcome[True][0] == 0 and outcome[True][1] >= 0.0


def test_protection_budget_rejects_the_request() -> None:
    """Without margin for the established lightpaths every candidate harms one; the budget
    of full checks bounds the search."""
    env = _env(
        "nobel_eu_multicore_4", episode_length=400, load=2_000.0, measure_disruptions=True, **SMALL
    )
    for _ in range(300):
        env.step(select_core_first_fit_action(env, search="spectrum_first"))
    exhausted = 0
    for _ in range(40):
        action, resources, qot = select_core_first_fit_decision(
            env, protect_established=True, max_protection_checks=1
        )
        exhausted += qot
        assert not (resources and qot)
        env.step(action)
    assert exhausted > 0


def test_setup_margin() -> None:
    for margin in (0.0, 2.0):
        for lazy in (True, False):
            env = _env("nobel_eu_multicore_4", lazy=lazy, episode_length=60, load=200.0, **SMALL)
            for _ in range(60):
                env.step(select_core_first_fit_action(env, setup_margin_db=margin))
                transition = env.simulator.last_transition
                if transition.accepted:
                    assert transition.osnr >= transition.osnr_requirement + margin


def test_blocking_causes(one_link_env) -> None:
    env = one_link_env()
    _placements(env, 14)
    # Every core is full.
    assert select_core_first_fit_decision(env) == (env.simulator.total_actions - 1, True, False)
    # Free slots whose crosstalk is too high: the QoT is the cause.
    env = one_link_env(multicore_fibre=MultiCoreFibre(7, -20.0, 0.0), measure_disruptions=False)
    placed = _placements(env, 1, core_order=(6, 0, 1, 2, 3, 4, 5))
    assert placed == [(6, 0, 4)]
    _placements(env, 1, core_order=(6, 0, 1, 2, 3, 4, 5))
    env.step(select_core_first_fit_action(env))
    action, resources, qot = select_core_first_fit_decision(env)
    if action == env.simulator.total_actions - 1:
        assert (resources, qot) == (False, True)
    # A route that no format can serve, even in an empty network.
    env = one_link_env(launch_power_dbm=-40.0)
    assert select_core_first_fit_decision(env)[1:] == (False, True)


def test_blocking_cause_ignores_formats_out_of_reach() -> None:
    """Free slots for 64QAM on a route that only QPSK can cover are not a QoT problem."""
    env = _env("nsfnet_teng_2024_3core", episode_length=1_500, load=900.0, mean_holding_time=1e4)
    causes = {"resources": 0, "qot": 0}
    for _ in range(1_500):
        action, resources, qot = select_core_first_fit_decision(env)
        causes["resources"] += resources
        causes["qot"] += qot
        env.step(action)
    # The crosstalk of this fibre never binds, so all the blocking is due to the spectrum.
    assert causes["resources"] > 0
    assert causes["qot"] == 0


@pytest.mark.parametrize(
    ("options", "message"),
    [
        ({"search": "best_fit"}, "search must be one of"),
        ({"core_order": "random"}, "core_order must be"),
        ({"core_order": (0, 1, 2)}, "every core"),
    ],
)
def test_invalid_options(options: dict[str, object], message: str) -> None:
    env = _env("nobel_eu_multicore_4", **SMALL)
    with pytest.raises(ValueError, match=message):
        select_core_first_fit_decision(env, **options)


def test_it_is_a_plain_first_fit_with_one_core() -> None:
    lazy = _env("jocn_benchmark", episode_length=150)
    masked = _env("jocn_benchmark", lazy=False, episode_length=150)
    for _ in range(150):
        action = select_core_first_fit_action(lazy)
        assert action == select_heuristic_action("first_fit", masked, {})
        for env in (lazy, masked):
            env.step(action)


def test_names_are_registered() -> None:
    names = {
        f"core_first_fit{search}{suffix}"
        for search in ("", "_groups", "_spectrum_first", "_least_crosstalk", "_opposite_ends")
        for suffix in ("", "_protected")
    }
    assert names <= set(HEURISTIC_NAMES)
    env = _env("nobel_eu_multicore_4", **SMALL)
    action = select_heuristic_action("core-first-fit-opposite-ends", env)
    assert action == select_core_first_fit_action(env, search="opposite_ends", core_order="groups")
    decoded = decode_action(env.simulator.config, action)
    assert decoded is not None and decoded.path_index == 0
