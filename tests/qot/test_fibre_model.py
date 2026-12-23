from __future__ import annotations

import math

import numpy as np
import pytest

from optical_networking_gym import FibreModel, RamanGainSpectrum
from optical_networking_gym.optical.fibre import (
    MAX_FREQUENCY,
    MIN_FREQUENCY,
    REFERENCE_FREQUENCY,
    SPEED_OF_LIGHT,
)


def test_defaults_match_the_single_band_kernel_at_1550_nm() -> None:
    fibre = FibreModel()
    assert -fibre.beta2 * 1e27 == pytest.approx(21.3, abs=0.001)
    assert float(fibre.gamma(REFERENCE_FREQUENCY, REFERENCE_FREQUENCY)) == pytest.approx(1.3e-3, rel=1e-12)
    assert float(fibre.relative_attenuation(REFERENCE_FREQUENCY)) == pytest.approx(1.0, rel=1e-12)
    assert float(fibre.dispersion_at(REFERENCE_FREQUENCY)) == pytest.approx(16.7, rel=1e-12)


def test_dispersion_conversion() -> None:
    """D = 17, S = 0.067 is beta2 = -21.68 ps^2/km and beta3 = 0.1447 ps^3/km
    (parameters of the UCL papers)."""
    fibre = FibreModel(dispersion=17.0, dispersion_slope=0.067)
    assert fibre.beta2 * 1e27 == pytest.approx(-21.68, abs=0.01)
    assert fibre.beta3 * 1e39 == pytest.approx(0.1447, abs=0.0001)


def test_dispersion_expansion_follows_a_linear_dispersion() -> None:
    fibre = FibreModel()
    wavelength_nm = np.array([1460.0, 1500.0, 1530.0, 1565.0, 1600.0, 1625.0])
    expected = 16.7 + 0.058 * (wavelength_nm - 1550.0)
    actual = fibre.dispersion_at(SPEED_OF_LIGHT / (wavelength_nm * 1e-9))
    np.testing.assert_allclose(actual, expected, rtol=0.015)


def test_effective_dispersion_is_symmetric_and_reduces_to_beta2() -> None:
    fibre = FibreModel()
    f_i, f_k = 187e12, 200e12
    assert float(fibre.beta2_effective(f_i, f_k)) == pytest.approx(float(fibre.beta2_effective(f_k, f_i)), rel=1e-12)
    # Close to the mean of beta2 at the two frequencies (equal up to beta4).
    mean = 0.5 * (fibre.beta2_effective(f_i, f_i) + fibre.beta2_effective(f_k, f_k))
    assert float(fibre.beta2_effective(f_i, f_k)) == pytest.approx(float(mean), rel=0.02)


def test_flat_fibre_is_constant() -> None:
    fibre = FibreModel.flat()
    f = np.linspace(186e12, 201e12, 7)
    np.testing.assert_allclose(fibre.beta2_effective(f, f[::-1]), fibre.beta2, rtol=1e-9)
    np.testing.assert_array_equal(fibre.relative_attenuation(f), 1.0)
    np.testing.assert_allclose(fibre.gamma(f, f[::-1]), 1.3e-3, rtol=1e-12)
    np.testing.assert_array_equal(fibre.raman_coupling(f), 0.0)


def test_loss_and_effective_area_versus_frequency() -> None:
    fibre = FibreModel()
    f = np.array([186.0, 190.0, 193.4, 196.1, 201.4, 205.3]) * 1e12
    loss = 0.2 * fibre.relative_attenuation(f)
    # Lowest loss near 1560 nm, about 0.02 dB/km more at the top of the S band.
    assert int(np.argmin(loss)) in (1, 2)
    assert loss[4] == pytest.approx(0.223, abs=0.002)
    area = fibre.effective_area_um2(f)
    assert np.all(np.diff(area) < 0.0)
    assert float(fibre.effective_area_um2(REFERENCE_FREQUENCY)) == pytest.approx(81.1, abs=0.1)
    # gamma rises with frequency: about 1.18 at 186 THz and 1.44 at 201.4 THz.
    gamma = 1e3 * fibre.gamma(f, f)
    assert gamma[0] == pytest.approx(1.18, abs=0.01)
    assert gamma[4] == pytest.approx(1.44, abs=0.01)


def test_tables_are_scaled_to_the_reference() -> None:
    table = ((185.0, 0.40), (195.0, 0.36), (205.0, 0.44))
    fibre = FibreModel(attenuation_profile=table, nonlinearity_profile=((185.0, 85.0), (205.0, 75.0)))
    f = np.array([185e12, REFERENCE_FREQUENCY, 205e12])
    loss = fibre.relative_attenuation(f)
    assert loss[1] == pytest.approx(1.0)
    assert loss[2] / loss[0] == pytest.approx(0.44 / 0.40)
    area = fibre.effective_area_um2(f)
    assert area[2] / area[0] == pytest.approx(75.0 / 85.0)
    fibre.validate_range(186e12, 204e12)
    with pytest.raises(ValueError, match="attenuation_profile covers"):
        FibreModel(attenuation_profile=table).validate_range(184e12, 200e12)
    assert hash(fibre) == hash(
        FibreModel(attenuation_profile=[list(p) for p in table], nonlinearity_profile=((185.0, 85.0), (205.0, 75.0)))
    )


def test_silica_raman_spectrum() -> None:
    """Shape of the ten-Lorentzian fit (values computed from Table I of
    [Vanholsbeeck_2005_RamanInducedPowerTilt])."""
    spectrum = RamanGainSpectrum.silica(0.4)
    offsets = np.linspace(0.0, 42e12, 4201)
    gain = spectrum.gain(offsets) * 1e3
    assert float(gain.max()) == pytest.approx(0.4, rel=1e-4)
    assert offsets[int(np.argmax(gain))] / 1e12 == pytest.approx(13.7, abs=0.05)
    assert spectrum.gain(np.array([5e12, 10e12, 15e12, 20e12])) * 1e3 / 0.4 == pytest.approx(
        [0.29, 0.68, 0.84, 0.08], abs=0.01
    )
    assert np.all(gain >= 0.0)


def test_other_raman_spectra() -> None:
    offsets = np.array([0.0, 5e12, 14e12, 16e12])
    triangular = RamanGainSpectrum.triangular(0.028, cutoff_thz=15.0)
    assert triangular.gain(offsets) * 1e3 == pytest.approx([0.0, 0.14, 0.392, 0.0])
    table = RamanGainSpectrum.from_table([0.0, 10.0, 15.0], [0.0, 0.3, 0.2])
    assert table.gain(offsets) * 1e3 == pytest.approx([0.0, 0.15, 0.22, 0.0])
    assert np.all(RamanGainSpectrum.none().gain(offsets) == 0.0)


def test_raman_coupling_moves_power_to_lower_frequencies() -> None:
    f = np.array([186e12, 193e12, 200e12])
    coupling = FibreModel().raman_coupling(f)
    assert np.all(np.diag(coupling) == 0.0)
    assert np.all(coupling[np.triu_indices(3, 1)] > 0.0)  # gain from higher frequencies
    assert np.all(coupling[np.tril_indices(3, -1)] < 0.0)
    # The pump loses f_pump/f_signal > 1 times the power the signal gains.
    assert -coupling[2, 0] / coupling[0, 2] == pytest.approx(200 / 186)
    symmetric = FibreModel().raman_coupling(f, photon_energy=False)
    np.testing.assert_allclose(symmetric, -symmetric.T, rtol=1e-12)


@pytest.mark.parametrize(
    ("low", "high", "match"),
    [
        (MIN_FREQUENCY * 0.99, 195e12, "1450-1675 nm"),
        (190e12, MAX_FREQUENCY * 1.01, "O band"),
    ],
)
def test_validity_range(low: float, high: float, match: str) -> None:
    FibreModel().validate_range(MIN_FREQUENCY, MAX_FREQUENCY)
    with pytest.raises(ValueError, match=match):
        FibreModel().validate_range(low, high)


def test_low_dispersion_fibre_is_rejected() -> None:
    nzdsf = FibreModel(dispersion=4.0, dispersion_slope=0.09)
    nzdsf.validate_range(191e12, 193e12)
    with pytest.raises(ValueError, match="dispersion"):
        nzdsf.validate_range(191e12, 201e12)


@pytest.mark.parametrize(
    "fields",
    [
        {"dispersion": math.nan},
        {"nonlinear_coefficient": 0.0},
        {"attenuation_profile": "linear"},
        {"nonlinearity_profile": "silica"},
        {"attenuation_profile": ((190.0, 0.2),)},
        {"attenuation_profile": ((190.0, 0.2), (189.0, 0.2))},
        {"attenuation_profile": ((190.0, -0.2), (200.0, 0.2))},
        {"attenuation_profile": ((200.0, 0.2), (205.0, 0.2))},
        {"attenuation_profile": ((190.0, math.inf), (200.0, 0.2))},
    ],
)
def test_invalid_fibres(fields: dict[str, object]) -> None:
    with pytest.raises(ValueError):
        FibreModel(**fields)  # type: ignore[arg-type]


@pytest.mark.parametrize(
    "build",
    [
        lambda: RamanGainSpectrum(kind="square"),
        lambda: RamanGainSpectrum.silica(-1.0),
        lambda: RamanGainSpectrum.triangular(cutoff_thz=0.0),
        lambda: RamanGainSpectrum.from_table([0.0, 1.0], [0.1, -0.1]),
    ],
)
def test_invalid_raman_spectra(build) -> None:
    with pytest.raises(ValueError):
        build()
