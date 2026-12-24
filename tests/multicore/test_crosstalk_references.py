"""The crosstalk of the QoT engine against published values, measurements and the
coupled-power equations.

Each test states where its numbers come from: *published* (printed in the source),
*digitised* (read from a figure) or *derived* (computed from published parameters with the
formula given in the test). The full references are in ``config/multicore.py`` unless they
are given here.
"""

from __future__ import annotations

import math

import numpy as np
import pytest

from optical_networking_gym import MULTICORE_FIBRES, CoreLayout, Modulation, MultiCoreFibre

C = 299_792_458.0
WIDTH = 4


def _at_wavelength(nm: float) -> dict[str, float]:
    """Scenario option that centres a channel of ``WIDTH`` slots at slot 0 on ``nm``."""
    return {"frequency_start": C / (nm * 1e-9) - 0.5 * WIDTH * 12.5e9}


def _xt_db(network, core: int = 0) -> float:
    return 10.0 * math.log10(network.xt(core, 0, WIDTH))


# -- theory -------------------------------------------------------------------------


@pytest.mark.parametrize("cores", [3, 4, 7, 13, 19])
def test_linear_form_against_the_coupled_power_equations(make_network, cores: int) -> None:
    """``dP_m/dz = sum_n h (P_n - P_m)`` (Koshiba et al., Opt. Express 19(26), B102, 2011,
    Eq. (11)) solved exactly for equal launch powers. The crosstalk of a core, received over
    remaining power, is ``K h L`` with the ``h`` of ``xt_db_per_km``; the variants that print
    ``2 h L`` in the exponent of the saturating form are 3 dB off."""
    layout = CoreLayout.resolve(cores)
    length, xt_db_per_km = 100.0, -55.0
    network = make_network(MultiCoreFibre(cores, xt_db_per_km, 0.0), links_km=(length,))
    network.light(range(cores))
    coupling = 10.0 ** (xt_db_per_km / 10.0) * length * np.array(layout.adjacency)
    values, vectors = np.linalg.eigh(coupling - np.diag(coupling.sum(axis=1)))
    transfer = vectors @ np.diag(np.exp(values)) @ vectors.T
    for core in range(cores):
        exact = (transfer[core].sum() - transfer[core, core]) / transfer[core, core]
        assert network.xt(core) == pytest.approx(exact, rel=5e-3)


def test_linear_form_against_the_saturating_one() -> None:
    """Error of ``K h L`` with respect to ``K (1 - e^(-(K+1) h L)) / (1 + K e^(-(K+1) h L))``
    ([Teng_2024_DeepreinforcementlearningbasedRMSCASpace], Eq. (2)), as stated in the docs."""
    for crosstalk_db, tolerance_db in ((-20.0, 0.02), (-10.0, 0.2)):
        for neighbours in (1, 2, 3, 4, 5, 6):
            exponent = math.exp(-(neighbours + 1) * 10 ** (crosstalk_db / 10) / neighbours)
            exact = neighbours * (1 - exponent) / (1 + neighbours * exponent)
            assert crosstalk_db == pytest.approx(10 * math.log10(exact), abs=tolerance_db)


# -- measured fibres ------------------------------------------------------------------


@pytest.mark.parametrize(
    ("wavelength", "after_span", "after_80km"),
    [(1550.0, -53.1, -42.5), (1565.0, -51.0, -40.4), (1625.0, -44.5, -34.0)],
)
def test_centre_core_of_a_measured_seven_core_fibre(
    make_network, wavelength: float, after_span: float, after_80km: float
) -> None:
    """Published total crosstalk of the centre core after 6.99 km and 80 km
    ([Hayashi_2013_MulticoreFiberHighcapacity], Table 5.2). The preset is the mean over the
    pairs of cores, which are not all equal, and its slope is the mean one from 1550 to
    1625 nm, hence the differences of 0.4 to 0.8 dB."""
    for length, published in ((6.99, after_span), (80.0, after_80km)):
        network = make_network(
            "hayashi_2013_7core", links_km=(length,), **_at_wavelength(wavelength)
        )
        network.light(range(6))
        assert _xt_db(network, core=6) == pytest.approx(published, abs=0.8)


def test_standard_cladding_four_core_fibre(make_network) -> None:
    """Two neighbours over 1600 km at 1550 and 1625 nm: -24.95 and -16.95 dB, derived from
    the published -60 and -52 dB/km of [Luis_2020_CrosstalkImpactPerformance], Table I."""
    for wavelength, expected in ((1550.0, -24.95), (1625.0, -16.95)):
        network = make_network(
            "luis_2020_4core", links_km=(1600.0,), xt_loading="full", **_at_wavelength(wavelength)
        )
        assert _xt_db(network) == pytest.approx(expected, abs=0.01)


def test_measured_reach_of_a_four_core_fibre(make_network) -> None:
    """-46 dB per pair after 20 km at 1605 nm and two neighbours give the -18 dB that the
    paper equates with 6300 km (published; Y. Sagae et al., IEICE Trans. Commun.
    E103-B(11), 1199, 2020)."""
    fibre = MultiCoreFibre(4, -46.0 - 10 * math.log10(20.0), 0.0)
    network = make_network(fibre, links_km=(6300.0,), xt_loading="full")
    assert _xt_db(network) == pytest.approx(-18.0, abs=0.05)


# -- network studies --------------------------------------------------------------------


# Published maximum transmission distances (km) of BPSK, QPSK, 8QAM and 16QAM without
# crosstalk and per reference level [Klinkowski_2020_MachineLearningAssisted], Table II, for
# the centre core (six neighbours) and the outer ones (three).
KLINKOWSKI_SNR_DB = (6.8, 9.8, 14.3, 16.5)
KLINKOWSKI_DARK = (7706, 3853, 1360, 816)
KLINKOWSKI_REACH = {
    ("high", 6): (639, 319, 113, 68),
    ("medium", 6): (2039, 1020, 360, 216),
    ("low", 6): (3645, 1829, 646, 387),
    ("high", 3): (1180, 590, 208, 125),
    ("medium", 3): (3225, 1612, 569, 341),
    ("low", 3): (4961, 2481, 876, 525),
}


@pytest.mark.parametrize(("level", "neighbours"), KLINKOWSKI_REACH)
def test_reach_table_of_klinkowski(make_network, level: str, neighbours: int) -> None:
    """``MDL = SNR_span / SNR_req x 100 km`` (Eq. (3)) with the crosstalk of the engine as
    noise, margin of 8 dB included. The ASE and NLI of a span come from the row without
    crosstalk. All 24 entries agree within 10 km."""
    network = make_network(f"klinkowski_2020_7core_{level}", xt_loading="full", xt_margin_db=8.0)
    crosstalk = network.xt(core=6 if neighbours == 6 else 0)
    for snr_db, dark, published in zip(
        KLINKOWSKI_SNR_DB, KLINKOWSKI_DARK, KLINKOWSKI_REACH[level, neighbours]
    ):
        required = 10.0 ** (snr_db / 10.0)
        other_noise = 100.0 / (dark * required)
        assert 100.0 / (required * (other_noise + crosstalk)) == pytest.approx(published, abs=10.0)


# Published reaches (km) for 1 to 6 lit neighbours at 28 GBd over 4 THz
# [Rottondi_2019_CrosstalkAwareCore], Table I: -25 dB and -40 dB per span and neighbour.
ROTTONDI_REACH = {
    "QPSK": ((1100, 600, 400, 300, 250, 200), (4650, 4200, 3850, 3550, 3300, 3050)),
    "8QAM": ((400, 200, 150, 100, 100, 50), (1850, 1650, 1500, 1400, 1300, 1200)),
    "16QAM": ((200, 100, 50, 50, 50, 0), (1000, 900, 800, 750, 700, 650)),
    "32QAM": ((100, 50, 0, 0, 0, 0), (500, 450, 400, 400, 350, 300)),
    "64QAM": ((50, 0, 0, 0, 0, 0), (250, 200, 200, 150, 150, 150)),
}
# Two numbers per format fitted to the table: required SNR (dB) and unrounded reach (km)
# without crosstalk (published, rounded down to 50 km: 5200, 2050, 1100, 550, 250).
ROTTONDI_FIT = {
    "QPSK": (10.36, 5200.0),
    "8QAM": (14.44, 2064.0),
    "16QAM": (17.02, 1112.0),
    "32QAM": (19.84, 580.0),
    "64QAM": (22.28, 274.0),
}


def test_reach_versus_lit_neighbours_of_rottondi(make_network) -> None:
    """Crosstalk as additive noise reproduces the 60 published reaches, with the crosstalk
    of the engine for one 50 km span and an increasing number of lit neighbours."""
    centre = 18
    neighbours = CoreLayout.resolve(19).neighbours(centre)
    for column, fibre in enumerate(("rottondi_2019_19core", "rottondi_2019_19core_future")):
        network = make_network(fibre, links_km=(50.0,))
        for lit, core in enumerate(neighbours, start=1):
            network.light([core], first_id=100 + lit)
            crosstalk = network.xt(core=centre)
            for name, published in ROTTONDI_REACH.items():
                snr_db, dark_reach = ROTTONDI_FIT[name]
                reach = 1.0 / (1.0 / dark_reach + crosstalk * 10.0 ** (snr_db / 10.0) / 50.0)
                assert 50 * math.floor(reach / 50.0) == published[column][lit - 1], (
                    fibre,
                    name,
                    lit,
                )


def test_crosstalk_versus_distance_of_brasileiro(make_network) -> None:
    """Published data labels of Fig. 8 of [Brasileiro_2019_SurveyCrosstalkRouting]: mean, in
    dB, over the cores of a fully lit 7-core fibre. The paper writes ``2 h L`` in the
    exponent, so its values are 3.01 dB above the model; ``h`` is doubled here to compare."""
    preset = MULTICORE_FIBRES["brasileiro_2019_7core"]
    doubled = MultiCoreFibre(7, preset.xt_db_per_km + 10 * math.log10(2.0), 0.0)
    published = {
        250: -37.808, 500: -34.797, 1000: -31.786, 2000: -28.775, 4000: -25.763, 8000: -22.748, 10000: -21.777,
    }  # fmt: skip
    for length, value in published.items():
        for fibre, offset in ((doubled, 0.0), (preset, -10 * math.log10(2.0))):
            network = make_network(fibre, links_km=(float(length),), xt_loading="full")
            mean = np.mean([_xt_db(network, core) for core in range(7)])
            assert mean == pytest.approx(value + offset, abs=0.02), length


@pytest.mark.parametrize(
    ("aggregate", "reaches"),
    [
        (-84.7, (4_683_271, 2_347_195, 589_589, 148_098)),  # 7 cores
        (-61.9, (24_322, 12_190, 3_062, 769)),  # 12 cores
        (-54.8, (4_755, 2_383, 599, 150)),  # 19 cores
    ],
)
def test_threshold_reach_of_rumipamba(
    make_network, aggregate: float, reaches: tuple[int, ...]
) -> None:
    """Published crosstalk-limited reaches (km) of BPSK, QPSK, 16QAM and 64QAM: R.
    Rumipamba-Zambrano et al., ONDM 2017, Table II, ``L = 10^((T - W - 4)/10)`` with the
    thresholds ``T`` of the simulator, a margin of 4 dB, and the measured crosstalk ``W``
    from all the other cores together (one effective neighbour here). ``W`` is printed with
    one decimal, i.e. +-1.2 % of the reach; the 12 reaches agree within 1 %."""
    formats = [
        Modulation(name, 1e9, efficiency, inband_xt=threshold)
        for name, efficiency, threshold in (
            ("BPSK", 1, -14.0),
            ("QPSK", 2, -17.0),
            ("16QAM", 4, -23.0),
            ("64QAM", 6, -29.0),
        )
    ]
    for modulation, reach in zip(formats, reaches):
        for length, feasible in ((0.99 * reach, True), (1.01 * reach, False)):
            network = make_network(
                MultiCoreFibre([[0, 1], [1, 0]], aggregate, 0.0),
                links_km=(length,),
                span_km=1e8,
                modulations=tuple(formats),
                qot_constraint="DIST",
                xt_loading="full",
                xt_constraint="threshold",
                xt_margin_db=4.0,
            )
            fits = network.engine.meets_xt_threshold(
                network.state,
                path=network.path(),
                modulation=modulation,
                service_num_slots=WIDTH,
                candidate_starts=np.array([0]),
            )
            assert fits.tolist() == [feasible], (modulation.name, length)


# Crosstalk (dB) of the fibres of [Teng_2024_DeepreinforcementlearningbasedRMSCASpace]
# with all the neighbours lit, derived from its Table 3 and Eq. (2) with beta = 4e6 1/m.
TENG_XT_DB = {
    (3, 0): {100: -44.0, 500: -37.0, 1000: -34.0, 2000: -31.0, 4000: -28.0},
    (7, 0): {100: -36.9, 500: -29.9, 1000: -26.9, 2000: -23.8, 4000: -20.8},
    (7, 6): {100: -33.8, 500: -26.9, 1000: -23.8, 2000: -20.8, 4000: -17.8},
    (12, 0): {100: -37.3, 500: -30.3, 1000: -27.3, 2000: -24.3, 4000: -21.3},
    (12, 6): {100: -34.3, 500: -27.3, 1000: -24.3, 2000: -21.3, 4000: -18.3},
}


@pytest.mark.parametrize(("cores", "core"), TENG_XT_DB)
def test_worst_case_crosstalk_of_teng(make_network, cores: int, core: int) -> None:
    for length, expected in TENG_XT_DB[cores, core].items():
        network = make_network(
            f"teng_2024_{cores}core", links_km=(float(length),), xt_loading="full"
        )
        assert _xt_db(network, core) == pytest.approx(expected, abs=0.1)


def test_crosstalk_limited_reach_of_teng(make_network) -> None:
    """Longest links the centre core of the 7-core fibre can serve with the published
    thresholds of Table 1: 484, 767, 1926 and 3424 km for 32QAM, 16QAM, 8QAM and QPSK
    (derived), just below the published reaches of 500, 1000, 2000 and 4000 km."""
    limits = {
        "32QAM": (5, -27.0, 483.7),
        "16QAM": (4, -25.0, 766.6),
        "8QAM": (3, -21.0, 1925.6),
        "QPSK": (2, -18.5, 3424.3),
    }
    for name, (efficiency, threshold, reach) in limits.items():
        modulation = Modulation(name, 1e5, efficiency, inband_xt=threshold)
        for length, feasible in ((reach - 0.5, True), (reach + 0.5, False)):
            network = make_network(
                "teng_2024_7core",
                links_km=(length,),
                modulations=(modulation,),
                qot_constraint="DIST",
                xt_loading="full",
                xt_constraint="threshold",
            )
            candidate = network.candidate(core=6, modulation=modulation)
            assert (
                network.engine.evaluate_candidate(network.state, candidate).meets_threshold
                is feasible
            )


# -- crosstalk as noise ------------------------------------------------------------------


@pytest.mark.parametrize(
    ("snr_db", "crosstalk_db", "penalty_db"),
    [
        (20.0, -27.0, 0.790),  # derived: 10 log10(1 + SNR mu)
        (20.0, -23.85, 1.50),  # derived: 7-core fibre of Teng et al., centre, 1000 km
        # Published crosstalk for a penalty of 0.1, 0.5 and 1 dB after one 80 km span
        # (Hayashi, Sec. 5.4), which imply an SNR of 30.4 dB without crosstalk.
        (30.4, -46.8, 0.1),
        (30.4, -39.6, 0.5),
        (30.4, -36.3, 1.0),
    ],
)
def test_penalty_of_the_crosstalk(
    make_network, snr_db: float, crosstalk_db: float, penalty_db: float
) -> None:
    """The engine adds the crosstalk to 1/GSNR. The SNR without crosstalk is set with a
    transceiver term on a link that adds almost no other noise."""
    options = {
        "links_km": (1.0,),
        "span_km": 1.0,
        "nli_modulation_correction": "gn",
        "transceiver_osnr_db": snr_db,
    }
    reference = make_network(MultiCoreFibre(3, None), **options).gsnr()
    assert reference == pytest.approx(snr_db, abs=0.05)
    fibre = MultiCoreFibre(3, crosstalk_db - 10 * math.log10(2.0), 0.0)
    network = make_network(fibre, xt_loading="full", **options)
    assert _xt_db(network) == pytest.approx(crosstalk_db)
    assert reference - network.gsnr() == pytest.approx(penalty_db, abs=0.03)


def test_thresholds_are_the_crosstalk_that_costs_one_db(make_network) -> None:
    """``mu = (1 - 10^(-0.1)) / SNR_req`` at a BER of 1e-3 gives -16.7, -23.7, -26.7 and
    -29.9 dB for QPSK, 16, 32 and 64QAM (published: [Hayashi_2013_MulticoreFiberHighcapacity],
    Table 4.2). The thresholds of the simulator are this ladder in steps of 3 dB, so
    checking them on top of the GSNR counts the crosstalk twice."""
    published = {
        "QPSK": (1.0, -16.7, -17.0),
        "16QAM": (5.0, -23.7, -23.0),
        "32QAM": (10.0, -26.7, -26.0),
        "64QAM": (21.0, -29.9, -29.0),
    }
    for chi, threshold_db, simulator_db in published.values():
        required = chi * 10.0**0.98
        crosstalk = (1.0 - 10.0**-0.1) / required
        assert 10 * math.log10(crosstalk) == pytest.approx(threshold_db, abs=0.05)
        assert simulator_db == pytest.approx(threshold_db, abs=1.0)
        # A lightpath exactly at the required SNR loses 1 dB, i.e. fails by 1 dB.
        assert 10 * math.log10(1.0 / (1.0 - required * crosstalk)) == pytest.approx(1.0)


def test_outage_margin() -> None:
    """Crosstalk of a narrow-band signal follows a chi-squared law with four degrees of
    freedom, ``P(X > a mu) = (1 + 2 a) e^(-2 a)``: 7.7 dB above the mean for 1e-4 (published:
    [Hayashi_2013_MulticoreFiberHighcapacity], Table 4.3), the 8 dB of Klinkowski et al."""
    ratio = 10.0**0.769
    assert (1.0 + 2.0 * ratio) * math.exp(-2.0 * ratio) == pytest.approx(1e-4, rel=0.01)


def test_partial_overlap_and_unequal_powers(make_network) -> None:
    """A 50 GHz channel of power P over 80 km at 1e-6 1/km, with a neighbour of the same
    band and power, and another one of 100 GHz and 2 P that overlaps half of it: 80e-6 x
    (1 + 2 x 25/100) = 1.2e-4, -39.21 dB (derived, from Eqs. (5)-(7) of
    [LacerdaJr_2024_NewAlgorithmMitigate])."""
    network = make_network(
        MultiCoreFibre(3, -60.0, 0.0), links_km=(80.0,), nli_interferer_psd="actual"
    )
    network.add(1, 10, 4, service_id=1, power_dbm=0.0)
    network.add(2, 12, 8, service_id=2, power_dbm=10 * math.log10(2.0))
    assert network.xt(0, 10, 4, power_dbm=0.0) == pytest.approx(1.2e-4, rel=1e-9)
