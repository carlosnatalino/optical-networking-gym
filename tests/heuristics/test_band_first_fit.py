"""Band-aware first fit: band order, lazy QoT evaluation and blocking causes."""

from __future__ import annotations

from collections.abc import Iterator

import numpy as np
import pytest

from optical_networking_gym import (
    MaskMode,
    OpticalEnv,
    build_scenario,
    make_env,
    select_band_first_fit_action,
    select_band_first_fit_decision,
    select_heuristic_action,
)
from optical_networking_gym.heuristics import BEST_GSNR_FIRST
from optical_networking_gym.optical.multiband_engine import MultibandQoTEngine

LAZY = {
    "mask_mode": MaskMode.RESOURCE_ONLY,
    "analysis_detail": "resources",
    "enable_observation": False,
    "enable_action_mask": False,
}
ORDERS = [("C", "L", "S"), ("L", "C", "S"), ("S", "L", "C"), BEST_GSNR_FIRST]


def _env(preset: str = "nobel_eu_multiband_cls", steps: int = 60, **overrides: object) -> OpticalEnv:
    env = make_env(config=build_scenario(preset, episode_length=steps, **overrides))
    env.reset(seed=4)
    return env


def _run(env: OpticalEnv, order, steps: int) -> Iterator[tuple[int, object]]:
    for _ in range(steps):
        action = select_band_first_fit_action(env, band_order=order)
        env.step(action)
        yield action, env.simulator.last_transition


def _band(env: OpticalEnv, slot: int) -> str:
    plan = env.simulator.config.band_plan
    return plan.bands[plan.band_index_at(slot)].name


@pytest.mark.parametrize("order", ORDERS, ids=str)
def test_lazy_and_precomputed_qot_give_the_same_decisions(order) -> None:
    lazy, full = _env(steps=40, **LAZY), _env(steps=40, enable_observation=False)
    for one, other in zip(_run(lazy, order, 40), _run(full, order, 40)):
        assert one[0] == other[0]
        assert one[1].osnr == other[1].osnr
        assert one[1].osnr >= one[1].osnr_requirement or not one[1].accepted


@pytest.mark.parametrize("order", ORDERS[:3], ids=str)
def test_the_preferred_band_fills_first(order) -> None:
    env = _env(load=300.0, **LAZY)
    bands = [_band(env, transition.chosen_slot) for _, transition in _run(env, order, 60)]
    # Not all of them: a more efficient format in another band is preferred.
    assert bands.count(order[0]) > 0.7 * len(bands)


def test_best_gsnr_order_takes_the_best_band() -> None:
    env = _env(**LAZY)
    engine = env.simulator.qot_engine
    action = select_band_first_fit_action(env, band_order=BEST_GSNR_FIRST)
    context = env.heuristic_context()
    chosen = context.decode_action(action)
    analysis = context.analysis
    offset = analysis.modulation_indices.index(chosen.modulation_index)
    slots = int(analysis.required_slots_by_path_mod[chosen.path_index, offset])
    margins = {
        band.name: engine.summarize_candidate_at(
            state=context.state, service_id=context.request.service_id, path=analysis.paths[chosen.path_index],
            modulation=context.config.modulations[chosen.modulation_index], service_slot_start=band.slot_start,
            service_num_slots=slots,
        ).osnr_margin
        for band in context.config.band_plan.bands
    }  # fmt: skip
    assert _band(env, chosen.initial_slot) == max(margins, key=margins.__getitem__)


def test_evaluation_is_lazy(monkeypatch) -> None:
    """With free spectrum the first start slot is feasible: the mask-based
    analysis would evaluate thousands of candidates."""
    env = _env(**LAZY)
    monkeypatch.setattr(
        MultibandQoTEngine, "_summarize_candidate_starts_prepared", lambda *_, **__: pytest.fail("not lazy")
    )
    actions = [action for action, _ in _run(env, ("C", "L", "S"), 5)]
    assert all(action != env.simulator.total_actions - 1 for action in actions)


def test_blocking_causes() -> None:
    env = _env(margin=60.0, **LAZY)  # no format is feasible
    action, no_resources, no_qot = select_band_first_fit_decision(env)
    assert (action, no_resources, no_qot) == (env.simulator.total_actions - 1, False, True)

    env = _env(**LAZY)
    env.simulator.state.slot_allocation[env.simulator.state.slot_allocation == -1] = 10**6
    env.simulator.analysis_engine.clear_cache()
    env.simulator._analyse_current_request()
    action, no_resources, no_qot = select_band_first_fit_decision(env)
    assert (action, no_resources, no_qot) == (env.simulator.total_actions - 1, True, False)


def test_distance_constraint() -> None:
    env = _env(qot_constraint="DIST", **LAZY)
    context = env.heuristic_context()
    chosen = context.decode_action(select_band_first_fit_action(env))
    path = context.analysis.paths[chosen.path_index]
    assert path.length_km <= context.config.modulations[chosen.modulation_index].maximum_length


def test_single_band_scenario() -> None:
    """Without a band plan it is a first fit over the whole grid, lazy as well."""
    lazy = make_env(scenario="jocn_benchmark", overrides={"episode_length": 40, **LAZY})
    full = make_env(scenario="jocn_benchmark", overrides={"episode_length": 40, "enable_observation": False})
    lazy.reset(seed=1)
    _, info = full.reset(seed=1)
    for _ in range(40):
        action = select_band_first_fit_action(lazy)
        assert action == select_heuristic_action("first_fit", full, info)
        lazy.step(action)
        _, _, _, _, info = full.step(action)


def test_registered_names() -> None:
    env = _env(**LAZY)
    for name, order in (
        ("band_first_fit", ORDERS[0]),
        ("band_first_fit_lcs", ORDERS[1]),
        ("band-first-fit-slc", ORDERS[2]),
        ("band_first_fit_best_gsnr", ORDERS[3]),
    ):
        assert select_heuristic_action(name, env) == select_band_first_fit_action(env, band_order=order)


def test_unknown_bands_are_skipped_and_missing_ones_come_last() -> None:
    env = _env(**LAZY)
    slot = env.heuristic_context().decode_action(select_band_first_fit_action(env, band_order=("E", "S"))).initial_slot
    assert _band(env, slot) == "S"
    assert select_band_first_fit_action(env, band_order=()) == select_band_first_fit_action(
        env, band_order=("L", "C", "S")
    )
    with pytest.raises(ValueError, match="band_order"):
        select_band_first_fit_action(env, band_order="C")


def test_actions_are_valid_in_the_mask() -> None:
    env = _env(steps=30, enable_observation=False)
    for _ in range(30):
        action = select_band_first_fit_action(env)
        assert env.action_masks()[action] == 1
        assert np.count_nonzero(env.action_masks()) > 1
        env.step(action)
