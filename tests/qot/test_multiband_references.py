"""The multi-band kernel against published models and reference points.

Three references of ``optical/reference_models.py`` (numerical integration of
the GN islands, CFM5, the UCL closed form) and three sets of numbers obtained
elsewhere: the UCL code, split-step simulations of the UCL papers, and GNPy.
The tolerances are the differences found when the model was developed, rounded
up; a change that breaks them changes the physics.
"""

from __future__ import annotations

import math

import numpy as np
import pytest

from optical_networking_gym import BandPlan, FibreModel, RamanGainSpectrum
from optical_networking_gym.optical.fibre import REFERENCE_FREQUENCY
from optical_networking_gym.optical.kernels import qot_kernel
from optical_networking_gym.optical.reference_models import (
    SpanLoad,
    cfm5_nli,
    island_integral_nli,
    raman_power_profile,
    ucl_nli,
)


def db(value: np.ndarray | float) -> np.ndarray:
    return 10.0 * np.log10(value)


def plan_load(plan: BandPlan, launch_power_dbm: float, share: float = 1.0) -> SpanLoad:
    """64 GBd channels every 75 GHz over the bands of a plan, 80 km span; with
    ``share < 1`` a random subset of them."""
    frequencies = np.concatenate(
        [
            np.arange(lower + 37.5e9, upper - 37.4e9, 75e9)
            for lower, upper in (plan.band_edges(name) for name in plan.band_names)
        ]
    )
    if share < 1.0:
        rng = np.random.default_rng(1)
        count = int(share * frequencies.shape[0])
        frequencies = np.sort(rng.choice(frequencies, count, replace=False))
    count = frequencies.shape[0]
    power = 1e-3 * 10 ** (launch_power_dbm / 10)
    return SpanLoad(FibreModel(), 80.0, 0.2, frequencies, np.full(count, 64e9), np.full(count, power))


@pytest.mark.parametrize("plan", [BandPlan.c(), BandPlan.c_l(), BandPlan.c_l_s(), BandPlan.c_l_s_wide()], ids=str)
@pytest.mark.parametrize(("launch_power_dbm", "share"), [(0.0, 1.0), (0.0, 0.3), (2.0, 1.0)])
def test_kernel_matches_the_reference_models(evaluate_line, plan, launch_power_dbm, share) -> None:
    load = plan_load(plan, launch_power_dbm, share)
    channels = np.linspace(0, load.frequencies.shape[0] - 1, 7).astype(int).tolist()
    result = evaluate_line(load, channels)
    profile = raman_power_profile(load)

    # The asinh form slightly overestimates the interference of close
    # neighbours, as CFM1 and CFM5 do: the bias is positive.
    integral = island_integral_nli(load, profile, channels)
    error = db(result.nli / integral)
    assert np.all(error > -0.10)
    assert np.all(error < 0.25)

    cfm5 = cfm5_nli(load, profile, channels)
    assert np.all(np.abs(db(result.nli / cfm5)) < 0.15)
    assert np.all(np.abs(db(cfm5 / integral)) < 0.25)

    # The UCL form relies on the triangular Raman gain: beyond 15 THz or at high
    # power it is no longer a reference (see the next test).
    if plan.num_slots * plan.slot_bandwidth <= 15.5e12 and launch_power_dbm <= 0.0:
        assert np.all(np.abs(db(result.nli / ucl_nli(load, channels=channels))) < 0.35)


@pytest.mark.parametrize("fill", [0.95, 0.35])
def test_mixed_widths_at_constant_power_density(evaluate_line, fill: float) -> None:
    """Lightpaths of 25 to 200 GHz over C+L+S, as in the simulator."""
    plan, rng = BandPlan.c_l_s(), np.random.default_rng(0)
    centres, slots = [], []
    for band in plan.bands:
        start = band.slot_start
        while True:
            width = int(rng.choice([2, 3, 4, 6, 8, 16]))
            if start + width > band.slot_end:
                break
            if rng.random() < fill:
                centres.append(plan.frequency_start + plan.slot_bandwidth * (start + width / 2))
                slots.append(width)
            start += width + 1
    bandwidths = plan.slot_bandwidth * np.array(slots)
    load = SpanLoad(FibreModel(), 80.0, 0.2, np.array(centres), bandwidths, 1e-3 * bandwidths / 75e9)
    channels = np.linspace(0, bandwidths.shape[0] - 1, 10).astype(int).tolist()
    integral = island_integral_nli(load, raman_power_profile(load), channels)
    error = db(evaluate_line(load, channels).nli / integral)
    assert np.all((error > -0.10) & (error < 0.30))


def test_ucl_closed_form_is_not_valid_at_20_thz() -> None:
    """Why the triangular Raman gain is not used: at 20 THz the UCL form is off
    by about 1 dB, while the kernel stays within 0.25 dB (previous test)."""
    load = plan_load(BandPlan.c_l_s_wide(), 0.0)
    channels = np.linspace(0, load.frequencies.shape[0] - 1, 7).astype(int).tolist()
    integral = island_integral_nli(load, raman_power_profile(load), channels)
    assert float(np.max(np.abs(db(ucl_nli(load, channels=channels) / integral)))) > 0.8


# --- system of Table I of the UCL papers -------------------------------------
# 251 channels of 40.004 GHz every 40.005 GHz centred at 1550 nm, 100 km spans,
# 0.2 dB/km, D = 17 ps/(nm km), S = 0.067 ps/(nm^2 km), no beta4, gamma = 1.2
# 1/(W km), Raman slope 0.028 1/(W km THz) [Semrau_2019_ClosedFormISRS, Table I].

SPACING = 40.005e9
FREQUENCIES = REFERENCE_FREQUENCY + SPACING * (np.arange(251) - 125)


def ucl_system(launch_power_dbm: float | None) -> SpanLoad:
    """The system at a launch power per channel; ``None`` switches ISRS off."""
    fibre = FibreModel(
        dispersion=17.0,
        dispersion_slope=0.067,
        # Cancels beta4, which the UCL papers do not include.
        dispersion_curvature=-(6 * 17.0 + 6 * 0.067 * 1550) / 1550**2,
        nonlinear_coefficient=1.2,
        raman_gain=RamanGainSpectrum.none() if launch_power_dbm is None else RamanGainSpectrum.triangular(),
        attenuation_profile="flat",
        nonlinearity_profile="flat",
    )
    power = 1e-3 * 10 ** ((launch_power_dbm or 0.0) / 10)
    return SpanLoad(fibre, 100.0, 0.2, FREQUENCIES, np.full(251, 40.004e9), np.full(251, power))


def nearest(offsets_thz: list[float]) -> list[int]:
    return [int(np.argmin(np.abs(FREQUENCIES - REFERENCE_FREQUENCY - x * 1e12))) for x in offsets_thz]


@pytest.mark.parametrize(
    ("launch_power_dbm", "expected"),
    [
        (None, [27.7112, 29.0977, 29.9725, 30.3241, 30.5798, 30.4666, 29.0871]),
        (0.0, [29.4714, 30.7815, 30.7623, 30.3393, 29.7824, 28.6520, 27.1894]),
        (2.0, [30.4226, 31.6911, 31.2276, 30.3791, 29.3502, 27.6713, 26.2086]),
    ],
)
def test_ucl_reference_matches_the_authors_code(launch_power_dbm, expected) -> None:
    """``ucl_nli`` against the output of github.com/dsemrau/ISRSGNmodel (commit
    761d79b, 1 span, incoherent). The code rounds the speed of light to 3e8 m/s,
    which explains the remaining 0.003 dB."""
    load = ucl_system(launch_power_dbm)
    slope = 0.0 if launch_power_dbm is None else 0.028
    channels = [0, 12, 75, 125, 175, 237, 250]
    eta = ucl_nli(load, raman_slope_per_w_km_thz=slope, channels=channels) / load.powers[0] ** 2
    assert db(eta) == pytest.approx(expected, abs=0.005)


@pytest.mark.parametrize(
    ("launch_power_dbm", "expected"),
    [
        (None, [28.99, 29.56, 30.05, 30.79, 30.85, 30.43]),
        (0.0, [30.89, 31.14, 30.92, 29.78, 29.36, 28.69]),
        (2.0, [32.08, 32.08, 31.39, 29.27, 28.64, 27.92]),
    ],
)
def test_kernel_matches_split_step_with_isrs(evaluate_line, launch_power_dbm, expected) -> None:
    """NLI coefficient after one span against split-step simulations with
    Gaussian signals. Values digitised from the figure "NLI coefficient after one
    span", panel (a), of arXiv:1808.07940 (reading accuracy about 0.02 dB)."""
    load = ucl_system(launch_power_dbm)
    channels = nearest([-4.8, -4.0, -2.4, 2.4, 4.0, 4.8])
    eta = evaluate_line(load, channels).nli / load.powers[0] ** 2
    assert db(eta) == pytest.approx(expected, abs=0.20)


def test_kernel_matches_split_step_after_six_spans(evaluate_line) -> None:
    """Six spans without ISRS, Gaussian signals (digitised from arXiv:1808.07940).
    The self-channel NLI accumulates coherently as ``n^(1 + eps)`` with ``eps =
    0.15``, the value the paper gives for this system."""
    load = ucl_system(None)
    channels = nearest([-4.8, -4.0, -2.4, 2.4, 4.0, 4.8])
    result = evaluate_line(load, channels, spans=6)
    eta = (result.sci * 6**0.15 + result.xci) / load.powers[0] ** 2
    assert db(eta) == pytest.approx([37.01, 37.58, 38.12, 38.80, 38.83, 38.44], abs=0.20)


@pytest.mark.parametrize(
    ("launch_power_dbm", "expected"),
    [
        (None, [35.46, 36.03, 36.38, 36.84, 37.13, 37.20]),
        (0.0, [37.40, 37.60, 37.24, 36.73, 36.20, 35.76]),
    ],
)
def test_cfm2_factors_match_split_step_with_64qam(evaluate_line, launch_power_dbm, expected) -> None:
    """Six spans of 64QAM with the CFM2 factors, against split-step simulations
    digitised from arXiv:1808.07940 (reading accuracy about 0.02 dB)."""
    load = ucl_system(launch_power_dbm)
    channels = nearest([-4.8, -4.0, -2.4, 0.0, 2.4, 4.0])
    eta = evaluate_line(load, channels, spans=6, phi=13.0 / 21.0).nli / load.powers[0] ** 2
    assert db(eta) == pytest.approx(expected, abs=0.20)


# --- GNPy ---------------------------------------------------------------------
# NLI of the generalised GN model integrated numerically by GNPy 3.0.1
# ("ggn_spectrally_separated", perturbative Raman solver of order 4), computed for
# this project: one 75 km span, -1 dBm per channel, 64 GBd channels every 75 GHz
# starting at 185.9 (L), 191.2 (C) and 196.5 THz (S), D = 16.8 ps/(nm km), S =
# 0.058 ps/(nm^2 km), gamma = 1.27 1/(W km) at 1550 nm, GNPy's Raman spectrum of
# standard fibre. Rows: frequency (THz), ISRS gain (dB), SNR_NLI (dB).

GNPY_LOSS = (
    (185.0, 0.219), (185.9, 0.219), (187.5, 0.2135), (189.0, 0.2113), (190.5, 0.2105), (192.7, 0.2125),
    (194.5, 0.2155), (196.2, 0.219), (199.6, 0.2275), (201.4, 0.232), (204.0, 0.2415),
)  # fmt: skip
GNPY_RESULTS = {
    "C": [(191.237, 0.30, 38.49), (193.637, -0.01, 36.63), (195.962, -0.32, 37.89)],
    "C+L": [
        (185.938, 1.07, 39.10), (188.338, 0.51, 37.23), (190.662, 0.02, 37.71),
        (191.237, -0.10, 37.66), (193.637, -0.62, 36.66), (195.962, -1.22, 38.06),
    ],
    "C+L+S": [
        (185.938, 2.31, 37.92), (188.338, 1.57, 36.21), (190.662, 0.72, 36.88),
        (191.237, 0.51, 36.88), (193.637, -0.27, 36.01), (195.962, -1.09, 36.84),
        (196.537, -1.33, 36.88), (198.938, -2.35, 36.24), (201.262, -3.12, 37.68),
    ],
}  # fmt: skip


@pytest.mark.parametrize(("bands", "starts"), [("C", [191.2]), ("C+L", [185.9, 191.2]), ("C+L+S", [185.9, 191.2, 196.5])])
def test_kernel_matches_gnpy(evaluate_line, bands, starts) -> None:
    """The default Raman spectrum is used: its 0.40 1/(W km) peak reproduces the
    ISRS gain of GNPy's measured spectrum within 0.1 dB."""
    frequencies = np.concatenate([(start + 0.0375 + 0.075 * np.arange(64)) * 1e12 for start in starts])
    count = frequencies.shape[0]
    fibre = FibreModel(dispersion=16.8, nonlinear_coefficient=1.27, attenuation_profile=GNPY_LOSS)
    loss = float(np.interp(REFERENCE_FREQUENCY / 1e12, *np.array(GNPY_LOSS).T))
    load = SpanLoad(fibre, 75.0, loss, frequencies, np.full(count, 64e9), np.full(count, 10**-0.1 * 1e-3))
    rows = np.array(GNPY_RESULTS[bands])
    channels = [int(np.argmin(np.abs(frequencies / 1e12 - f))) for f in rows[:, 0]]
    result = evaluate_line(load, channels, margin_hz=0.3e12)
    fibre_loss_db = 10 / math.log(10) * load.loss[channels] * load.length
    assert fibre_loss_db - result.gain_db == pytest.approx(rows[:, 1], abs=0.12)
    assert -db(result.nli) == pytest.approx(rows[:, 2], abs=0.15)


# --- reduction to the single-band kernel --------------------------------------


@pytest.mark.parametrize(
    ("length_km", "difference_db"), [(40.0, (0.40, 0.52)), (80.0, (0.04, 0.10)), (300.0, (-0.001, 0.001))]
)
def test_reduces_to_the_single_band_kernel(evaluate_line, length_km, difference_db) -> None:
    """Without Raman gain, with constant fibre parameters and equal bandwidths,
    the model is the single-band GN model up to the treatment of the span end.

    The single-band kernel weights the NLI with ``l_eff = (1 - t)/a`` (``t =
    exp(-a L)``), where the power profile gives ``2 I2 = (1 - t^2)/a``, i.e. ``1 +
    t`` times more: 0.11 dB at 80 km. The finite length also raises the effective
    loss in the argument of the asinh, which lowers the interference of close
    neighbours, so the net difference at 80 km is 0.08 dB. It vanishes for long
    spans. Against the numerical integral the new kernel is the better one
    on short spans.
    """
    count, bandwidth, power = 40, 50e9, 1e-3
    frequencies = 192e12 + bandwidth * np.arange(count)
    fibre = FibreModel.flat()
    load = SpanLoad(fibre, length_km, 0.2, frequencies, np.full(count, bandwidth), np.full(count, power))
    channels = [0, 20, 39]
    result = evaluate_line(load, channels)

    # The kernel is exactly CFM1 with the moments of the finite span.
    alpha = 0.2 * math.log(10) / 10 / 1e3
    t = math.exp(-alpha * length_km * 1e3)
    square, loss = (1 - t**2) / (2 * alpha), alpha * (1 + t) / (1 - t)
    beta = abs(fibre.beta2)
    offset = frequencies[None, :] - frequencies[channels][:, None]
    slope = math.pi**2 * beta * bandwidth / loss
    terms = np.arcsinh(slope * (offset + bandwidth / 2)) - np.arcsinh(slope * (offset - bandwidth / 2))
    prefactor = 16 / 27 * (1.3e-3 * power / bandwidth) ** 2 * square / (math.pi * beta)
    # The self-channel term, 2 asinh(slope B/2), counts once and not twice.
    expected = prefactor * (np.sum(terms, axis=1) - 0.5 * terms[np.arange(3), channels])
    np.testing.assert_allclose(result.nli, expected, rtol=1e-10)

    legacy = np.array(
        [
            qot_kernel.accumulate_link_noise(
                np.array([length_km]),
                np.array([alpha / 2]),
                np.ones(1),
                np.arange(count, dtype=np.int32),
                frequencies,
                np.full(count, bandwidth),
                np.zeros(count),
                current_service_id=channel,
                center_frequency=float(frequencies[channel]),
                bandwidth=bandwidth,
                launch_power=power,
                include_nli=True,
            )
            for channel in channels
        ]
    )
    np.testing.assert_allclose(result.ase, legacy[:, 1], rtol=1e-9)
    difference = db(result.nli / legacy[:, 2])
    assert np.all((difference > difference_db[0]) & (difference < difference_db[1]))

    if length_km <= 80.0:
        integral = island_integral_nli(load, raman_power_profile(load), channels)
        assert np.all(np.abs(db(result.nli / integral)) < 0.18)
        if length_km == 40.0:
            assert np.all(db(legacy[:, 2] / integral) < -0.25)


def test_interferer_bandwidth_does_not_enter_the_slope(evaluate_line) -> None:
    """The argument of the asinh uses the bandwidth of the channel under test, as
    in CFM1/CFM2 and CFM5: with a 32 GHz channel next to a 128 GHz one the model
    stays close to the numerical integral also at low dispersion."""
    fibre = FibreModel.flat(dispersion=4.0)
    frequencies = np.array([193.0e12, 193.08e12])
    load = SpanLoad(fibre, 80.0, 0.2, frequencies, np.array([32e9, 128e9]), np.array([1e-3, 4e-3]))
    integral = island_integral_nli(load, raman_power_profile(load), [0])
    assert float(db(evaluate_line(load, [0]).nli / integral)[0]) == pytest.approx(0.0, abs=0.35)
