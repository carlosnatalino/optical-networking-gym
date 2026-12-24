"""Core layouts, multi-core fibres and their presets, conversion of published crosstalk
values, and validation of the multi-core options of a scenario."""

from __future__ import annotations

from dataclasses import replace
import math

import numpy as np
import pytest

from optical_networking_gym import (
    CORE_LAYOUTS,
    MULTICORE_FIBRES,
    CoreLayout,
    Modulation,
    MultiCoreFibre,
    ScenarioConfig,
    build_scenario,
    build_scenario_grid,
    make_env,
    xt_db_per_km_from_geometry,
    xt_db_per_km_from_measurement,
)
from optical_networking_gym.config.multicore import DEFAULT_XT_DB_PER_KM, DEFAULT_XT_SLOPE_DB_PER_NM

# -- layouts --------------------------------------------------------------------

# Neighbours per core in index order (from the outside of the fibre to its centre). The
# counts are published: 3, 4 and 7 cores in most papers, 13 and 19 in the caption of Fig. 8
# of Arpanaei et al. (JOCN 2024). Those of the 12-core star are read from Fig. 5(c) of Teng
# et al. (JOCN 2024), which does not state them.
NEIGHBOUR_COUNTS = {
    "single": [0],
    "triangle3": [2] * 3,
    "square4": [2] * 4,
    "hexagon7": [3] * 6 + [6],
    "star12": [2] * 6 + [4] * 6,
    "star13": [2] * 6 + [5] * 6 + [6],
    "hexagon19": [3] * 6 + [4] * 6 + [6] * 7,
}


@pytest.mark.parametrize("name", CORE_LAYOUTS)
def test_builtin_layouts_are_symmetric_with_the_published_neighbour_counts(name: str) -> None:
    layout = CORE_LAYOUTS[name]
    adjacency = np.array(layout.adjacency)
    np.testing.assert_array_equal(adjacency, adjacency.T)
    assert not adjacency.diagonal().any()
    assert set(np.unique(adjacency)) <= {0.0, 1.0}
    assert list(layout.neighbour_counts) == NEIGHBOUR_COUNTS[name]
    assert list(layout.neighbour_weights) == NEIGHBOUR_COUNTS[name]
    # The most exposed cores come last, whatever the layout.
    assert list(layout.neighbour_counts) == sorted(layout.neighbour_counts)


def test_seven_core_layout_is_a_ring_around_the_last_core() -> None:
    layout = CoreLayout.resolve(7)
    assert layout.positions is not None
    assert layout.positions[6] == (0.0, 0.0)
    for core in range(6):
        assert set(layout.neighbours(core)) == {(core - 1) % 6, (core + 1) % 6, 6}


def test_nineteen_core_layout_matches_a_published_adjacency() -> None:
    """The adjacency list of the SimComp simulator (MIT licence, centre core first), up to
    the numbering of the cores: same edges per core and the same neighbours of neighbours."""
    published = {
        0: [1, 2, 3, 4, 5, 6], 1: [2, 0, 6, 7, 8, 9], 2: [3, 0, 1, 9, 10, 11], 3: [4, 0, 2, 11, 12, 13],
        4: [15, 5, 0, 3, 13, 14], 5: [16, 17, 6, 0, 4, 15], 6: [17, 18, 7, 1, 0, 5], 7: [8, 1, 6, 18],
        8: [9, 1, 7], 9: [10, 2, 1, 8], 10: [11, 2, 9], 11: [12, 3, 2, 10], 12: [13, 3, 11], 13: [14, 4, 3, 12],
        14: [15, 4, 13], 15: [16, 5, 4, 14], 16: [17, 5, 15], 17: [18, 6, 5, 16], 18: [17, 6, 7],
    }  # fmt: skip
    theirs = np.zeros((19, 19))
    for core, others in published.items():
        theirs[core, others] = 1.0
    ours = np.array(CoreLayout.resolve(19).adjacency)
    assert ours.sum() == theirs.sum() == 2 * 42
    # The spectrum of the adjacency matrix does not depend on the numbering.
    np.testing.assert_allclose(np.linalg.eigvalsh(ours), np.linalg.eigvalsh(theirs), atol=1e-9)


def test_ring_layouts() -> None:
    assert CoreLayout.ring(12).neighbour_counts == (2,) * 12
    assert CoreLayout.resolve("ring6") == CoreLayout.ring(6)
    with pytest.raises(ValueError, match="at least 3"):
        CoreLayout.ring(2)


def test_groups_hold_no_adjacent_cores() -> None:
    assert CoreLayout.resolve(7).groups() == ((0, 2, 4), (1, 3, 5), (6,))
    for layout in (*CORE_LAYOUTS.values(), CoreLayout.ring(5), CoreLayout.ring(12)):
        groups = layout.groups()
        assert sorted(core for group in groups for core in group) == list(range(layout.num_cores))
        for group in groups:
            assert not any(other in layout.neighbours(core) for core in group for other in group)
        assert len(groups) <= 3  # a hexagonal lattice has three colours


def test_explicit_adjacency_can_be_weighted() -> None:
    layout = CoreLayout.resolve([[0, 1, 0.1], [1, 0, 0.5], [0.1, 0.5, 0]])
    assert layout.name == "custom"
    assert layout.neighbour_counts == (2, 2, 2)
    assert layout.neighbour_weights == pytest.approx((1.1, 1.5, 0.6))
    assert CoreLayout.resolve(np.array(layout.adjacency)) == layout
    assert hash(layout) == hash(CoreLayout.resolve(layout.adjacency))


@pytest.mark.parametrize(
    ("layout", "message"),
    [
        (5, "no built-in layout with 5 cores"),
        ("hexagon9", "unknown core layout"),
        (3.5, "cannot interpret"),
        (True, "cannot interpret"),
        ([[0, 1], [0, 0]], "symmetric"),
        ([[1, 1], [1, 0]], "diagonal"),
        ([[0, -1], [-1, 0]], "non-negative"),
        ([[0, math.nan], [math.nan, 0]], "finite"),
        ([[0, 1]], "square"),
        ([["a", "b"], ["b", "a"]], "matrix of numbers"),
    ],
)
def test_invalid_layouts(layout: object, message: str) -> None:
    with pytest.raises(ValueError, match=message):
        MultiCoreFibre(layout)  # type: ignore[arg-type]


def test_layouts_reject_inconsistent_positions_and_sizes() -> None:
    with pytest.raises(ValueError, match="one position per core"):
        CoreLayout("bad", ((0.0, 1.0), (1.0, 0.0)), ((0.0, 0.0),))
    with pytest.raises(ValueError, match="no hexagonal layout with 8"):
        CoreLayout.hexagonal(8)


# -- fibres -----------------------------------------------------------------------


def test_the_number_of_cores_is_enough() -> None:
    fibre = MultiCoreFibre(7)
    assert fibre.num_cores == 7
    assert fibre.xt_db_per_km == DEFAULT_XT_DB_PER_KM == -60.0
    assert fibre.xt_slope_db_per_nm == DEFAULT_XT_SLOPE_DB_PER_NM == 0.12
    assert fibre.fan_in_out_loss_db == 0.0
    assert fibre.fan_in_out_xt_db is None
    assert MultiCoreFibre.resolve(7) == MultiCoreFibre.resolve("hexagon7") == fibre
    assert MultiCoreFibre.resolve(fibre) is fibre
    assert str(fibre) == "hexagon7_-60dB"


def test_a_fibre_without_crosstalk() -> None:
    for value in (None, -math.inf):
        fibre = MultiCoreFibre(4, value)
        assert fibre.xt_db_per_km == -math.inf
        assert not fibre.has_crosstalk
        assert str(fibre) == "square4_noxt"
    # The devices alone can cause crosstalk; a single core or a bundle cannot.
    assert MultiCoreFibre(4, None, fan_in_out_xt_db=-50.0).has_crosstalk
    assert not MultiCoreFibre(1).has_crosstalk
    assert not MultiCoreFibre([[0, 0], [0, 0]]).has_crosstalk


def test_crosstalk_of_a_fibre_length() -> None:
    fibre = MultiCoreFibre(7, -60.0, 0.1)
    assert fibre.crosstalk_db(1000.0, lit_neighbours=6) == pytest.approx(-22.218, abs=1e-3)
    assert fibre.crosstalk_db(1000.0, lit_neighbours=3) == pytest.approx(-25.229, abs=1e-3)
    assert fibre.crosstalk_db(1.0, wavelength_nm=1625.0) == pytest.approx(-52.5)
    assert fibre.crosstalk_db(0.0) == -math.inf


@pytest.mark.parametrize(
    ("options", "message"),
    [
        ({"xt_db_per_km": 0.0}, "negative number of dB"),
        ({"xt_db_per_km": 60.0}, "negative number of dB"),
        ({"xt_db_per_km": math.nan}, "negative number of dB"),
        ({"xt_slope_db_per_nm": math.inf}, "slope"),
        ({"fan_in_out_loss_db": -1.0}, "fan_in_out_loss_db"),
        ({"fan_in_out_xt_db": 1.0}, "fan_in_out_xt_db"),
    ],
)
def test_invalid_fibres(options: dict[str, float], message: str) -> None:
    with pytest.raises(ValueError, match=message):
        MultiCoreFibre(7, **options)
    with pytest.raises(ValueError, match="single-core"):
        MultiCoreFibre(1, fan_in_out_loss_db=0.5)


def test_unknown_fibre_name_lists_the_presets() -> None:
    with pytest.raises(ValueError, match="hayashi_2013_7core"):
        MultiCoreFibre.resolve("smf28")


# Mean crosstalk per pair of adjacent cores in dB/km at 1550 nm, as listed in the reports
# the presets were taken from (P: published, D: derived from published parameters, F: read
# from a figure).
PRESETS = {
    "luis_2020_4core": (4, -60.0, 8 / 75),  # P
    "luis_2020_7core": (7, -59.3, 0.17),  # P (-42 dB over 53.7 km)
    "hayashi_2013_7core": (7, -69.74, 8.8 / 75),  # P (-61.3 dB over 6.99 km)
    "wang_2026_4core": (4, -68.0, 0.12),  # P (-48 dB/100 km)
    "teng_2024_3core": (3, -67.0, 0.0),  # D
    "teng_2024_7core": (7, -61.6, 0.0),  # D
    "teng_2024_12core": (12, -60.3, 0.0),  # D
    "klinkowski_2020_7core_low": (7, -61.0, 0.0),  # P
    "klinkowski_2020_7core_medium": (7, -57.0, 0.0),  # P
    "klinkowski_2020_7core_high": (7, -51.0, 0.0),  # P
    "brasileiro_2019_7core": (7, -70.0, 0.0),  # D
    "lacerda_2024_7core": (7, -51.9, 0.0),  # P (6.4e-9 1/m)
    "rottondi_2019_19core": (19, -42.0, 0.0),  # P (-25 dB per 50 km)
    "rottondi_2019_19core_future": (19, -57.0, 0.0),  # P (-40 dB per 50 km)
    "arpanaei_2024_4core": (4, -82.5, 0.0),  # F
    "arpanaei_2024_7core": (7, -115.5, 0.0),  # F
    "arpanaei_2024_13core": (13, -70.0, 0.0),  # F
    "arpanaei_2024_19core": (19, -49.0, 0.0),  # F
}


def test_fibre_presets() -> None:
    assert set(MULTICORE_FIBRES) == set(PRESETS)
    for name, (cores, xt, slope) in PRESETS.items():
        fibre = MULTICORE_FIBRES[name]
        assert (fibre.name, fibre.num_cores) == (name, cores)
        assert fibre.xt_db_per_km == pytest.approx(xt, abs=0.05)
        assert fibre.xt_slope_db_per_nm == pytest.approx(slope)


# -- conversions ----------------------------------------------------------------


def test_measurement_conversions() -> None:
    assert xt_db_per_km_from_measurement(-48.0, 100.0) == pytest.approx(-68.0)
    # Total of the centre core of a 7-core fibre, and value per pair, of the same fibre
    # (Hayashi, Table 5.2, 6.99 km). The six measured pairs are not equal, hence 0.5 dB.
    total = xt_db_per_km_from_measurement(-53.1, 6.99, lit_neighbours=6)
    assert total == pytest.approx(xt_db_per_km_from_measurement(-61.3, 6.99), abs=0.5)
    with pytest.raises(ValueError, match="positive"):
        xt_db_per_km_from_measurement(-40.0, 0.0)


def test_geometry_conversion() -> None:
    options = {"coupling_coefficient": 1e-3, "bend_radius_m": 0.055, "core_pitch_m": 40e-6}
    # 2 kappa^2 R / (beta Lambda) = 6.875e-10 1/m.
    assert xt_db_per_km_from_geometry(**options, propagation_constant=4e6) == pytest.approx(
        10 * math.log10(6.875e-10 * 1e3)
    )
    # beta = 2 pi n / lambda: a higher index means a *lower* crosstalk.
    default = xt_db_per_km_from_geometry(**options)
    beta = 2 * math.pi * 1.44 / 1550e-9
    assert default == pytest.approx(
        xt_db_per_km_from_geometry(**options, propagation_constant=beta)
    )
    assert xt_db_per_km_from_geometry(**options, refractive_index=1.5) < default
    with pytest.raises(ValueError, match="bend_radius_m"):
        xt_db_per_km_from_geometry(**{**options, "bend_radius_m": 0.0})
    with pytest.raises(ValueError, match="propagation_constant"):
        xt_db_per_km_from_geometry(**options, propagation_constant=-1.0)


# -- scenarios --------------------------------------------------------------------


def _config(**options: object) -> ScenarioConfig:
    fields: dict[str, object] = {
        "scenario_id": "multicore",
        "topology_id": "ring_4",
        "k_paths": 2,
        "num_spectrum_resources": 40,
        "modulations": (Modulation("QPSK", 5_000.0, 2, 6.72, -17.0),),
    }
    fields.update(options)
    return ScenarioConfig(**fields)  # type: ignore[arg-type]


def test_scenario_slot_axis() -> None:
    config = _config(multicore_fibre=7)
    assert config.num_cores == 7
    assert config.num_spectrum_resources == 40  # per core
    assert config.slots_per_link == config.num_usable_slots == config.num_start_slots == 280
    assert config.bandwidth == 40 * 12.5e9  # of one core
    assert config.core_and_slot(6 * 40 + 3) == (6, 3)
    assert config.slot_index(6, 3) == 6 * 40 + 3
    assert [segment.slot_start for segment in config.link_segments] == [
        40 * core for core in range(7)
    ]
    assert config.start_segments == config.link_segments
    # The guard slot disappears at the end of every core, not only of the last one.
    assert config.occupied_slot_end(41, 3) == 45
    assert config.occupied_slot_end(77, 3) == 80
    assert config.occupied_slot_end(277, 3) == 280


def test_scenario_slot_axis_with_core_switching() -> None:
    config = _config(multicore_fibre=7, core_switching="first_fit")
    assert config.slots_per_link == 280
    assert config.num_start_slots == 40
    assert len(config.link_segments) == 7
    assert len(config.start_segments) == 1


def test_single_core_scenarios_have_one_grid() -> None:
    for fibre in (None, 1):
        config = _config(multicore_fibre=fibre)
        assert config.num_cores == 1
        assert config.slots_per_link == config.num_start_slots == config.num_usable_slots == 40
        assert config.occupied_slot_end(10, 3) == 14
        assert config.occupied_slot_end(37, 3) == 40


def test_multicore_options_need_a_multicore_fibre() -> None:
    for name, value in (
        ("xt_loading", "full"),
        ("xt_margin_db", 1.0),
        ("xt_constraint", "threshold"),
        ("core_switching", "first_fit"),
    ):
        with pytest.raises(ValueError, match=f"{name} is an option of the multi-core model"):
            _config(**{name: value})
        config = _config(multicore_fibre=4, **{name: value})
        assert config.runtime_structure_key() != _config(multicore_fibre=4).runtime_structure_key()


@pytest.mark.parametrize(
    ("options", "message"),
    [
        ({"xt_loading": "half"}, "xt_loading"),
        ({"xt_constraint": "both"}, "xt_constraint"),
        ({"core_switching": "random"}, "core_switching"),
        ({"xt_margin_db": -1.0}, "xt_margin_db"),
        ({"xt_margin_db": math.inf}, "xt_margin_db"),
        ({"multicore_fibre": 6}, "no built-in layout"),
    ],
)
def test_invalid_multicore_options(options: dict[str, object], message: str) -> None:
    with pytest.raises(ValueError, match=message):
        _config(**{"multicore_fibre": 7, **options})


def test_a_threshold_needs_a_limit_for_every_format() -> None:
    formats = (Modulation("QPSK", 5_000.0, 2, 6.72, -17.0), Modulation("16QAM", 500.0, 4, 13.24))
    with pytest.raises(ValueError, match="missing: 16QAM"):
        _config(multicore_fibre=7, xt_constraint="threshold", modulations=formats)
    _config(multicore_fibre=7, modulations=formats)  # the noise needs no limit


def test_scenarios_resolve_the_fibre_once() -> None:
    config = _config(multicore_fibre="hayashi_2013_7core")
    assert config.multicore_fibre is MULTICORE_FIBRES["hayashi_2013_7core"]
    assert replace(config, load=10.0, traffic_source=None).multicore_fibre is config.multicore_fibre


def test_scenario_axes_sweep_the_fibre() -> None:
    fibres = [1, 4, "hayashi_2013_7core", MultiCoreFibre(7, -55.0)]
    grid = build_scenario_grid("nobel_eu_baseline", axes={"multicore_fibre": fibres})
    assert [config.num_cores for config in grid] == [1, 4, 7, 7]
    assert len({config.scenario_id for config in grid}) == 4


def test_make_env_accepts_a_number_of_cores() -> None:
    by_name = make_env("ring_4", multicore_fibre=3, num_spectrum_resources=20, k_paths=2)
    by_scenario = make_env(scenario="ring4_quickstart", multicore_fibre="triangle3")
    for env, slots in ((by_name, 20), (by_scenario, 24)):
        config = env.simulator.config
        assert config.num_cores == 3
        assert env.action_space.n == 2 * config.resolved_modulations_to_consider * 3 * slots + 1


def test_multicore_presets() -> None:
    for name, cores in (
        ("nobel_eu_multicore_4", 4),
        ("nobel_eu_multicore_7", 7),
        ("nobel_eu_multicore_19", 19),
    ):
        config = build_scenario(name)
        single = build_scenario("jocn_benchmark")
        assert (config.num_cores, config.num_spectrum_resources) == (cores, 320)
        # Everything else is the single-core preset, so the two can be compared.
        same = {"scenario_id", "multicore_fibre", "load", "traffic_source"}
        for field in ScenarioConfig.__dataclass_fields__:
            if field not in same:
                assert getattr(config, field) == getattr(single, field), field
    assert build_scenario("nsfnet_multicore_7").topology_id == "nsfnet_chen"
    for cores, slots in ((3, 100), (7, 320), (12, 320)):
        config = build_scenario(f"nsfnet_teng_2024_{cores}core")
        assert (config.num_cores, config.num_spectrum_resources) == (cores, slots)
        assert (config.qot_constraint, config.xt_loading, config.xt_constraint) == (
            "DIST",
            "full",
            "threshold",
        )
        assert (min(config.bit_rates or ()), max(config.bit_rates or ())) == (25, 100)
