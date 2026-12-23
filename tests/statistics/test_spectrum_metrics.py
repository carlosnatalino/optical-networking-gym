from __future__ import annotations

import numpy as np
import pytest

from optical_networking_gym import (
    BandPlan,
    MaskMode,
    RuntimeState,
    build_scenario,
    make_env,
    select_band_first_fit_action,
    spectrum_metrics,
)
from optical_networking_gym.runtime.request_analysis import (
    GLOBAL_FEATURE_NAMES,
    PATH_FEATURE_NAMES,
    PATH_MOD_FEATURE_NAMES,
)

SMALL = {"k_paths": 2, "episode_length": 50}


def _state(preset: str = "nobel_eu_multiband_cls") -> RuntimeState:
    env = make_env(config=build_scenario(preset, **SMALL))
    env.reset(seed=1)
    return env.simulator.state


def test_empty_multiband_network_is_not_fragmented() -> None:
    metrics = spectrum_metrics(_state())
    assert list(metrics) == ["all", "L", "C", "S"]
    for values in metrics.values():
        assert values.utilisation == values.utilisation_max == 0.0
        assert values.entropy == values.external_fragmentation == 0.0
        assert values.compactness == values.rss == pytest.approx(1.0)
        # One free block out of the 192 that a band of 384 slots can have.
        assert values.free_blocks == pytest.approx(1 / 192)


def test_metrics_per_band() -> None:
    state = _state()
    links = state.slot_allocation.shape[0]
    state.slot_allocation[:, 424:808] = 7  # C band full
    state.slot_allocation[0, 100:200] = 8  # a block inside the L band of one link
    metrics = spectrum_metrics(state)
    assert metrics["C"].utilisation == 1.0
    assert metrics["S"].utilisation == 0.0
    assert metrics["L"].utilisation == pytest.approx(100 / 384 / links)
    assert metrics["L"].utilisation_max == pytest.approx(100 / 384)
    # Free blocks of 100 and 184 slots on that link.
    assert metrics["L"].external_fragmentation == pytest.approx((1 - 184 / 284) / links)
    assert metrics["L"].rss == pytest.approx((np.hypot(100, 184) / 284 + links - 1) / links)
    assert metrics["S"].entropy == 0.0
    # Gaps count in no ratio: the overall utilisation refers to 1152 slots.
    occupied = np.count_nonzero(state.slot_allocation >= 0)
    assert metrics["all"].utilisation == pytest.approx(occupied / (links * 1152))
    assert metrics["all"].external_fragmentation == pytest.approx(metrics["L"].external_fragmentation / 3)


def test_single_band_network() -> None:
    env = make_env(scenario="jocn_benchmark", overrides=SMALL)
    env.reset(seed=1)
    state = env.simulator.state
    state.slot_allocation[:, :160] = 3
    metrics = spectrum_metrics(state)
    assert list(metrics) == ["all"]
    assert metrics["all"].utilisation == pytest.approx(0.5)


def test_observation_features_leave_out_the_guard_gaps() -> None:
    env = make_env(config=build_scenario("nobel_eu_multiband_cl", **SMALL))
    observation, _ = env.reset(seed=1)
    assert env.observation_space.contains(observation)
    analysis = env.simulator.current_analysis
    features = dict(zip(GLOBAL_FEATURE_NAMES, analysis.global_features.tolist()))
    assert features["free_slots_ratio"] == 1.0
    assert features["network_util_max"] == features["mean_link_entropy"] == 0.0
    assert features["mean_link_external_fragmentation"] == 0.0
    assert features["mean_link_compactness"] == 1.0
    path = dict(zip(PATH_FEATURE_NAMES, analysis.path_features[0].tolist()))
    assert path["path_common_free_ratio"] == path["path_common_largest_block_ratio"] == 1.0
    assert path["path_common_entropy"] == 0.0
    assert path["path_route_rss"] == 1.0
    ratio = PATH_MOD_FEATURE_NAMES.index("resource_candidate_ratio")
    np.testing.assert_allclose(analysis.path_mod_features[:, :, ratio], 1.0, rtol=1e-6)
    # Damage is measured inside the band of the candidate: a lightpath at either
    # end of a band splits no free block, one inside a band does.
    slots = int(analysis.required_slots_by_path_mod[0, 0])
    damage = analysis.fragmentation_damage_num_blocks_by_start[0, 0]
    assert damage[0] == damage[384 - slots] == damage[424] == damage[808 - slots] == 0.0
    assert damage[100] == damage[600] == pytest.approx(1 / 384)


def test_observation_stays_in_its_space_during_an_episode() -> None:
    env = make_env(config=build_scenario("nobel_eu_multiband_cls", k_paths=2, episode_length=25, load=2000.0))
    observation, _ = env.reset(seed=2)
    for _ in range(25):
        assert env.observation_space.contains(observation)
        assert np.all(np.isfinite(observation))
        observation, _, terminated, _, info = env.step(select_band_first_fit_action(env))
        assert 0.0 <= info["fragmentation_shannon_entropy"] <= 1.0
    assert terminated


def test_metrics_of_a_plan_with_one_band_match_the_plain_grid() -> None:
    """A band plan with a single band is a plain grid for the statistics."""
    lazy = {"mask_mode": MaskMode.RESOURCE_ONLY, "modulations_to_consider": 6, "episode_length": 30, "k_paths": 2}
    banded = make_env(config=build_scenario("nobel_eu_multiband_c", band_plan=BandPlan.c(), load=100.0, **lazy))
    plain = make_env(
        scenario="jocn_benchmark",
        overrides={**lazy, "num_spectrum_resources": 384, "bit_rates": (100, 200, 400), "load": 100.0},
    )
    one, _ = banded.reset(seed=5)
    other, _ = plain.reset(seed=5)
    for _ in range(30):
        np.testing.assert_allclose(one, other, atol=1e-6)
        action = int(np.flatnonzero(banded.action_masks())[0])
        one, _, _, _, _ = banded.step(action)
        other, _, _, _, _ = plain.step(action)
    assert spectrum_metrics(banded.simulator.state)["all"].entropy == pytest.approx(
        spectrum_metrics(plain.simulator.state)["all"].entropy, abs=1e-6
    )
