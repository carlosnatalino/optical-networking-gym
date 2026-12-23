from __future__ import annotations

import dataclasses

import numpy as np
import pytest

from optical_networking_gym import (
    Band,
    BandPlan,
    FibreModel,
    ScenarioConfig,
    build_scenario,
    build_scenario_grid,
    list_scenarios,
)

MULTIBAND = {"nli_interferer_psd": "actual", "nli_modulation_correction": "cfm2"}


def _config(plan: BandPlan | None, **overrides: object) -> ScenarioConfig:
    fields: dict[str, object] = {
        "scenario_id": "band_plan",
        "topology_id": "ring_4",
        "k_paths": 2,
        "num_spectrum_resources": 384 if plan is None else plan.num_slots,
        "band_plan": plan,
        **MULTIBAND,
        **overrides,
    }
    return ScenarioConfig(**fields)  # type: ignore[arg-type]


@pytest.mark.parametrize(
    ("plan", "edges", "usable", "total"),
    [
        (BandPlan.c(), {"C": (191.3, 196.1)}, 384, 384),
        (BandPlan.c_l(), {"L": (186.0, 190.8), "C": (191.3, 196.1)}, 768, 808),
        (BandPlan.c_l_s(), {"L": (186.0, 190.8), "C": (191.3, 196.1), "S": (196.6, 201.4)}, 1152, 1232),
        (BandPlan.c_l_s_wide(), {"L": (184.5, 190.5), "C": (190.9, 196.9), "S": (197.3, 205.3)}, 1600, 1664),
    ],
    ids=str,
)
def test_standard_plans(plan: BandPlan, edges, usable: int, total: int) -> None:
    assert plan.num_usable_slots == usable
    assert plan.num_slots == total
    assert plan.band_names == tuple(edges)
    for name, (lower, upper) in edges.items():
        assert plan.band_edges(name) == pytest.approx((lower * 1e12, upper * 1e12), rel=1e-12)
        assert plan.band_centre(name) == pytest.approx((lower + upper) / 2 * 1e12, rel=1e-12)
    assert plan.frequency_end == pytest.approx(list(edges.values())[-1][1] * 1e12, rel=1e-12)
    assert int(plan.usable_mask().sum()) == usable


def test_guard_gap_geometry() -> None:
    plan = BandPlan.c_l()
    assert plan.bands[1].slot_start - plan.bands[0].slot_end == 40  # 500 GHz
    assert plan.band_index_at(0) == 0
    assert plan.band_index_at(383) == 0
    assert plan.band_index_at(384) is None  # guard gap
    assert plan.band_index_at(423) is None
    assert plan.band_index_at(424) == 1
    assert plan.band_index_at(plan.num_slots) is None
    assert plan.contains_block(380, 384)
    assert not plan.contains_block(380, 385)  # into the gap
    assert not plan.contains_block(380, 430)  # across two bands
    assert not plan.contains_block(5, 5)
    # One guard slot after a lightpath, except at the end of a band.
    assert plan.occupied_slot_end(0, 4) == 5
    assert plan.occupied_slot_end(379, 4) == 384
    assert plan.occupied_slot_end(380, 4) == 384
    assert plan.occupied_slot_end(804, 4) == 808


def test_adjacent_bands_are_still_separate() -> None:
    plan = BandPlan("adjacent", (Band("L", 0, 10), Band("C", 10, 10)), frequency_start=190e12)
    assert not plan.contains_block(8, 12)
    assert plan.occupied_slot_end(8, 2) == 10


def test_copies_with_other_parameters() -> None:
    plan = BandPlan.c_l_s().with_noise_figures({"S": 7.0, "C": None}).with_launch_power({"S": 3.0}, {"L": 0.3})
    assert [band.noise_figure_db for band in plan.bands] == [5.0, None, 7.0]
    assert [band.launch_power_offset_db for band in plan.bands] == [0.0, 0.0, 3.0]
    assert [band.launch_power_tilt_db_per_thz for band in plan.bands] == [0.3, 0.0, 0.0]
    with pytest.raises(ValueError, match="unknown band"):
        plan.with_launch_power({"E": 1.0})
    with pytest.raises(ValueError, match="unknown band"):
        plan.with_noise_figures({"E": 6.0})
    with pytest.raises(ValueError, match="unknown band"):
        plan.band("E")


def test_other_slot_widths() -> None:
    plan = BandPlan.c_l(slot_bandwidth=6.25e9)
    assert plan.num_slots == 1616
    with pytest.raises(ValueError, match="grid"):
        BandPlan.from_frequencies("x", {"C": (191.3, 196.1), "L": (186.0, 190.803)})


@pytest.mark.parametrize(
    ("bands", "match"),
    [
        ((), "at least one band"),
        ((Band("C", 1, 4),), "slot 0"),
        ((Band("C", 0, 4), Band("C", 6, 4)), "unique"),
        ((Band("L", 0, 4), Band("C", 3, 4)), "overlap"),
        ((Band("L", 0, 4), Band("C", 20, 4), Band("S", 10, 4)), "sorted"),
    ],
)
def test_invalid_plans(bands: tuple[Band, ...], match: str) -> None:
    with pytest.raises(ValueError, match=match):
        BandPlan("bad", bands, frequency_start=190e12)


@pytest.mark.parametrize(
    "fields",
    [
        {"name": ""},
        {"slot_start": -1},
        {"num_slots": 0},
        {"noise_figure_db": 0.0},
        {"launch_power_offset_db": float("nan")},
        {"launch_power_tilt_db_per_thz": float("inf")},
    ],
)
def test_invalid_bands(fields: dict[str, object]) -> None:
    with pytest.raises(ValueError):
        Band(**{"name": "C", "slot_start": 0, "num_slots": 4, **fields})  # type: ignore[arg-type]


def test_scenario_takes_the_grid_from_the_plan() -> None:
    plan = BandPlan.c_l()
    config = _config(plan)
    assert config.frequency_start == plan.frequency_start
    assert config.bandwidth == pytest.approx(808 * 12.5e9)
    assert config.num_usable_slots == 768
    assert config.occupied_slot_end(380, 4) == 384
    assert dataclasses.replace(config, load=10.0).frequency_start == plan.frequency_start
    # Without a plan the grid is one band.
    single = _config(None)
    assert single.num_usable_slots == 384
    assert single.occupied_slot_end(380, 4) == 384
    assert single.occupied_slot_end(0, 4) == 5


@pytest.mark.parametrize(
    ("overrides", "match"),
    [
        ({"num_spectrum_resources": 800}, "num_spectrum_resources"),
        ({"frequency_start": 190e12}, "frequency_start"),
        ({"frequency_slot_bandwidth": 6.25e9}, "frequency_slot_bandwidth"),
        ({"nli_interferer_psd": "cut"}, "nli_interferer_psd"),
        ({"nli_modulation_correction": "egn_xci"}, "egn_xci"),
        ({"nli_include_interferers": False}, "link_loading"),
        ({"link_loading": "half"}, "link_loading"),
        ({"loading_channel_bandwidth": 0.0}, "loading_channel_bandwidth"),
        ({"launch_power_reference_bandwidth": -1.0}, "launch_power_reference_bandwidth"),
        ({"fibre": FibreModel(dispersion=4.0)}, "dispersion"),
    ],
)
def test_unsupported_multiband_options_are_rejected(overrides: dict[str, object], match: str) -> None:
    with pytest.raises(ValueError, match=match):
        _config(BandPlan.c_l(), **overrides)


@pytest.mark.parametrize(
    "overrides",
    [
        {"fibre": FibreModel()},
        {"link_loading": "full"},
        {"loading_channel_bandwidth": 50e9},
        {"launch_power_reference_bandwidth": 75e9},
    ],
)
def test_multiband_options_need_a_band_plan(overrides: dict[str, object]) -> None:
    with pytest.raises(ValueError, match="band_plan"):
        _config(None, **overrides)


@pytest.mark.parametrize("edges", [{"O": (225.0, 230.0)}, {"E": (207.0, 211.0)}, {"U": (178.0, 183.0)}])
def test_bands_outside_the_model_are_rejected(edges: dict[str, tuple[float, float]]) -> None:
    with pytest.raises(ValueError, match="O band"):
        _config(BandPlan.from_frequencies("bad", edges))


def test_structure_key_covers_the_multiband_options() -> None:
    base = _config(BandPlan.c_l())
    variants = [
        _config(BandPlan.c_l().with_launch_power({"L": 1.0})),
        _config(BandPlan.c_l(), fibre=FibreModel(dispersion=17.0)),
        _config(BandPlan.c_l(), link_loading="full"),
        _config(BandPlan.c_l(), launch_power_reference_bandwidth=75e9),
    ]
    keys = {config.runtime_structure_key() for config in (base, *variants)}
    assert len(keys) == 5
    assert _config(BandPlan.c_l()).runtime_structure_key() == base.runtime_structure_key()


def test_presets() -> None:
    names = [name for name in list_scenarios() if "multiband" in name]
    assert names == [
        "nobel_eu_multiband_c",
        "nobel_eu_multiband_cl",
        "nobel_eu_multiband_cls",
        "nobel_eu_multiband_cls_wide",
    ]
    for name in names:
        config = build_scenario(name)
        assert config.scenario_id == name
        assert config.band_plan is not None
        assert config.num_spectrum_resources == config.band_plan.num_slots


def test_build_scenario_derives_the_grid_from_a_band_plan_override() -> None:
    config = build_scenario("nobel_eu_multiband_cl", band_plan=BandPlan.c_l_s())
    assert config.num_spectrum_resources == 1232
    assert config.bandwidth == pytest.approx(15.4e12)
    # A single-band preset also needs the physics options of the multi-band model.
    with pytest.raises(ValueError, match="nli_interferer_psd"):
        build_scenario("nobel_eu_baseline", band_plan=BandPlan.c_l())
    config = build_scenario("nobel_eu_baseline", band_plan=BandPlan.c_l(), **MULTIBAND)
    assert config.num_spectrum_resources == 808
    grid = build_scenario_grid("nobel_eu_multiband_cl", {"band_plan": [BandPlan.c(), BandPlan.c_l()]})
    assert [item.scenario_id for item in grid] == [
        "nobel_eu_multiband_cl_band_planC",
        "nobel_eu_multiband_cl_band_planCplusL",
    ]


def test_usable_mask_matches_the_bands() -> None:
    plan = BandPlan.c_l_s_wide()
    mask = plan.usable_mask()
    assert np.array_equal(np.flatnonzero(~mask), np.r_[480:512, 992:1024])
