"""Utilisation, fragmentation and observation of multi-core networks: per core, and never
counting the boundary between two cores as fragmentation."""

from __future__ import annotations

import numpy as np
import pytest

from optical_networking_gym import (
    MaskMode,
    MultiCoreFibre,
    build_scenario,
    crosstalk_per_slot,
    make_env,
    select_core_first_fit_action,
    spectrum_metrics,
)
from optical_networking_gym.runtime.request_analysis import (
    GLOBAL_FEATURE_NAMES,
    PATH_FEATURE_NAMES,
    PATH_MOD_FEATURE_NAMES,
    PATH_SLOT_FEATURE_NAMES,
)

SMALL = {"k_paths": 2, "num_spectrum_resources": 24, "episode_length": 80}


def test_empty_multicore_network_is_not_fragmented(make_network) -> None:
    metrics = spectrum_metrics(make_network(7, slots=20).state)
    assert list(metrics) == ["all", *(f"core_{core}" for core in range(7))]
    for values in metrics.values():
        assert values.utilisation == values.utilisation_max == 0.0
        assert values.entropy == values.external_fragmentation == 0.0
        assert values.compactness == values.rss == pytest.approx(1.0)
        # One free block out of the 10 that a core of 20 slots can have.
        assert values.free_blocks == pytest.approx(1 / 10)


def test_metrics_of_a_core_are_those_of_a_single_core_fibre(make_network) -> None:
    network = make_network(3, slots=20, links_km=(100.0, 100.0))
    network.add(1, 2, 4, service_id=1)
    network.add(1, 10, 2, service_id=2, path=network.path(0))
    network.add(2, 0, 20, service_id=3, path=network.path(1))
    metrics = spectrum_metrics(network.state)
    single = make_network(None, slots=20, links_km=(100.0, 100.0))
    single.add(0, 2, 4, service_id=1)
    single.add(0, 10, 2, service_id=2, path=single.path(0))
    assert metrics["core_1"] == spectrum_metrics(single.state)["all"]
    assert metrics["core_0"].utilisation == 0.0
    assert metrics["core_2"].utilisation == pytest.approx(0.5)
    assert metrics["core_2"].utilisation_max == 1.0
    for field in (
        "utilisation",
        "entropy",
        "external_fragmentation",
        "compactness",
        "free_blocks",
        "rss",
    ):
        mean = np.mean([getattr(metrics[f"core_{core}"], field) for core in range(3)])
        assert getattr(metrics["all"], field) == pytest.approx(mean, rel=1e-6)
    reserved = np.count_nonzero(network.state.slot_allocation != -1)
    assert metrics["all"].utilisation == pytest.approx(
        reserved / network.state.slot_allocation.size
    )


def test_crosstalk_per_slot(make_network) -> None:
    network = make_network(7, slots=20, links_km=(100.0, 100.0))
    assert crosstalk_per_slot(network.state) == 0.0
    network.add(0, 0, 4, service_id=1, path=network.path(0))
    assert crosstalk_per_slot(network.state) == 0.0
    network.add(1, 2, 4, service_id=2, path=network.path(0))
    # 2 overlapping slots, seen from both cores, over 8 lit slots; the other link is dark.
    assert crosstalk_per_slot(network.state) == pytest.approx(0.5 * (2 * 2) / 8)
    network.add(3, 0, 4, service_id=3, path=network.path(0))  # not adjacent to 0 or 1
    assert crosstalk_per_slot(network.state) == pytest.approx(0.5 * 4 / 12)
    full = make_network(7, slots=20)
    full.light(range(7))
    assert crosstalk_per_slot(full.state) == pytest.approx((6 * 3 + 6) / 7)
    assert crosstalk_per_slot(make_network(None).state) == 0.0


def _observed(fibre: object, steps: int = 0, **options: object):
    env = make_env(
        config=build_scenario(
            "nobel_eu_multicore_4", multicore_fibre=fibre, load=300.0, **SMALL, **options
        )
    )
    observation, _ = env.reset(seed=1)
    for _ in range(steps):
        observation, _, _, _, _ = env.step(
            select_core_first_fit_action(env, search="spectrum_first")
        )
    return env, observation


def test_observation_of_an_empty_network_does_not_depend_on_the_cores() -> None:
    """Apart from its size: the features of the network, the paths and the formats are those
    of a single-core network, and the slots repeat for every core."""
    single, _ = _observed(1)
    multi, observation = _observed(4)
    assert multi.observation_space.shape == observation.shape
    assert multi.observation_space.contains(observation)
    a, b = single.simulator.current_analysis, multi.simulator.current_analysis
    np.testing.assert_allclose(b.request_features, a.request_features)
    np.testing.assert_allclose(b.global_features, a.global_features, atol=1e-7)
    np.testing.assert_allclose(b.path_features, a.path_features, atol=1e-7)
    starts = [
        PATH_MOD_FEATURE_NAMES.index(name)
        for name in ("first_qot_start_norm", "last_qot_start_norm")
    ]
    same = [index for index in range(len(PATH_MOD_FEATURE_NAMES)) if index not in starts]
    damage = [index for index, name in enumerate(PATH_MOD_FEATURE_NAMES) if "damage" in name]
    kept = [index for index in same if index not in damage]
    np.testing.assert_allclose(
        b.path_mod_features[:, :, kept], a.path_mod_features[:, :, kept], atol=1e-6
    )
    np.testing.assert_allclose(
        b.path_slot_features, np.tile(a.path_slot_features, (1, 4, 1)), atol=1e-7
    )


def test_free_blocks_do_not_span_two_cores() -> None:
    env, observation = _observed(MultiCoreFibre(4, None), steps=60)
    assert np.all(np.isfinite(observation))
    assert env.observation_space.contains(observation)
    analysis = env.simulator.current_analysis
    slots = SMALL["num_spectrum_resources"]
    length = PATH_SLOT_FEATURE_NAMES.index("common_block_length_norm")
    right = PATH_SLOT_FEATURE_NAMES.index("right_free_span_norm")
    for core in range(4):
        part = analysis.path_slot_features[:, core * slots : (core + 1) * slots]
        assert part[:, :, length].max() <= 1.0
        np.testing.assert_array_equal(part[:, -1, right], 0.0)  # nothing to the right of a core
    metrics = spectrum_metrics(env.simulator.state)
    features = dict(zip(GLOBAL_FEATURE_NAMES, analysis.global_features))
    assert features["network_util_mean"] == pytest.approx(metrics["all"].utilisation)
    assert features["mean_link_entropy"] == pytest.approx(metrics["all"].entropy, rel=1e-5)
    assert features["free_slots_ratio"] == pytest.approx(1.0 - metrics["all"].utilisation, rel=1e-6)
    free = analysis.path_features[0, PATH_FEATURE_NAMES.index("path_common_free_ratio")]
    assert free == pytest.approx(analysis.common_free_masks[0].mean(), rel=1e-6)


def test_fragmentation_damage_is_evaluated_inside_the_core() -> None:
    """Taking the last slots of a core leaves its other slots in one block, although slots
    of the next core follow; a hole in the middle cuts the block in two."""
    env, _ = _observed(MultiCoreFibre(4, None), bit_rates=(100,))
    analysis = env.simulator.current_analysis
    slots = SMALL["num_spectrum_resources"]
    width = int(analysis.required_slots_by_path_mod[0, 0])
    damage = analysis.fragmentation_damage_num_blocks_by_start[0, 0]
    for core in range(4):
        assert damage[core * slots] == 0.0
        assert damage[(core + 1) * slots - width] == 0.0
        assert damage[core * slots + 5] == pytest.approx(1.0 / (4 * slots / 2))


def test_pure_python_features_match_the_compiled_ones(monkeypatch: pytest.MonkeyPatch) -> None:
    from optical_networking_gym.runtime import request_analysis

    def features() -> list[np.ndarray]:
        env, _ = _observed(MultiCoreFibre(4, -60.0), steps=40)
        analysis = env.simulator.current_analysis
        return [
            analysis.global_features, analysis.path_features, analysis.path_mod_features, analysis.path_slot_features,
            analysis.fragmentation_damage_num_blocks_by_start, analysis.fragmentation_damage_largest_block_by_start,
        ]  # fmt: skip

    compiled = features()
    for name in dir(request_analysis):
        if name.endswith("_kernel") and name.startswith("_"):
            monkeypatch.setattr(request_analysis, name, None)
    for left, right in zip(compiled, features()):
        np.testing.assert_allclose(left, right, atol=1e-6)


def test_lean_analysis_has_the_same_start_slots() -> None:
    full, _ = _observed(4, steps=30)
    lean, _ = _observed(
        4,
        steps=30,
        mask_mode=MaskMode.RESOURCE_AND_QOT,
        analysis_detail="resources",
        enable_observation=False,
    )
    a, b = full.simulator.current_analysis, lean.simulator.current_analysis
    np.testing.assert_array_equal(a.resource_valid_starts, b.resource_valid_starts)
    np.testing.assert_array_equal(a.qot_valid_starts, b.qot_valid_starts)
    np.testing.assert_array_equal(a.osnr_margin_by_start, b.osnr_margin_by_start)
