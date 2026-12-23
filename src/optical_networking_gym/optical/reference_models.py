"""Reference models of the nonlinear interference (NLI) of one span, to validate
the multi-band QoT kernel.

These are slow, plain NumPy implementations that share no code with
``kernels/multiband_kernel``. The simulator never calls them; the test-suite and
``docs/docs/multiband.md`` compare the kernel with them:

* :func:`raman_power_profile`: the coupled Raman equations solved for every
  channel on a fine grid (the kernel uses coarse frequency nodes);
* :func:`island_integral_nli`: direct numerical integration of the GN model over
  the self- and cross-channel islands with that power profile;
* :func:`cfm5_nli`: the closed form CFM5 as published
  [Poggiolini_2022_ClosedFormExpressionsUWB], with the loss-profile fit of
  [RanjbarZefreh_2020_RealTimeClosedForm];
* :func:`ucl_nli`: the closed-form ISRS GN model of UCL
  [Semrau_2019_ClosedFormISRS].

All of them assume Gaussian signals, neglect four-wave mixing between three
distinct channels, and return ``P_NLI/P_i`` per span, both referred to the span
input. References are listed at the end of the file.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
import math

import numpy as np

from .fibre import FibreModel

_DB_PER_NEPER = 10.0 / math.log(10.0)


@dataclass(frozen=True)
class SpanLoad:
    """One span and the channels launched into it.

    Attributes:
        fibre: Fibre model.
        length_km: Span length.
        attenuation_db_per_km: Fibre loss at 1550 nm.
        frequencies: Channel centre frequencies (Hz), one per channel.
        bandwidths: Channel bandwidths (Hz).
        powers: Launch powers in the fibre (W).
    """

    fibre: FibreModel
    length_km: float
    attenuation_db_per_km: float
    frequencies: np.ndarray
    bandwidths: np.ndarray
    powers: np.ndarray

    @property
    def length(self) -> float:
        """Span length (m)."""
        return self.length_km * 1e3

    @property
    def loss(self) -> np.ndarray:
        """Power attenuation of every channel (1/m)."""
        reference = self.attenuation_db_per_km / _DB_PER_NEPER / 1e3
        return reference * self.fibre.relative_attenuation(self.frequencies)

    @property
    def power_densities(self) -> np.ndarray:
        """Launch power spectral densities (W/Hz)."""
        return self.powers / self.bandwidths

    def selected(self, channels: Sequence[int] | None) -> list[int]:
        """Indices of the channels to evaluate (all of them by default)."""
        return list(range(self.frequencies.shape[0])) if channels is None else list(channels)


@dataclass(frozen=True)
class PowerProfile:
    """Normalised power profile ``p[k, m] = P_k(z_m)/P_k(0)`` of every channel."""

    z: np.ndarray
    p: np.ndarray

    @property
    def gain_db(self) -> np.ndarray:
        """Gain that restores the launch power of every channel (dB)."""
        return np.asarray(-_DB_PER_NEPER * np.log(self.p[:, -1]))


# --- power profile -----------------------------------------------------------


def raman_power_profile(load: SpanLoad, *, steps: int = 240, photon_energy: bool = True) -> PowerProfile:
    """Solve the coupled Raman equations
    [Lasagni_2023_GeneralizedRamanScattering, Eq. (1)] channel by channel.

    Fourth-order Runge-Kutta on the logarithm of the powers, with half of the
    steps in the first quarter of the span. See ``FibreModel.raman_coupling``
    for the photon-energy factor.
    """
    dense = steps // 2
    z = np.concatenate(
        [
            np.linspace(0.0, 0.25 * load.length, dense, endpoint=False),
            np.linspace(0.25 * load.length, load.length, steps - dense + 1),
        ]
    )
    coupling = load.fibre.raman_coupling(load.frequencies, photon_energy=photon_energy)
    loss = load.loss

    def slope(log_power: np.ndarray) -> np.ndarray:
        return coupling @ np.exp(log_power) - loss

    start = np.log(load.powers)
    current = start
    history = [start]
    for h in np.diff(z):
        k1 = slope(current)
        k2 = slope(current + 0.5 * h * k1)
        k3 = slope(current + 0.5 * h * k2)
        k4 = slope(current + h * k3)
        current = current + (h / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
        history.append(current)
    return PowerProfile(z=z, p=np.exp(np.array(history).T - start[:, None]))


# --- numerical integration ---------------------------------------------------


def island_integral_nli(
    load: SpanLoad, profile: PowerProfile, channels: Sequence[int] | None = None
) -> np.ndarray:
    """NLI from the numerical integration of the GN model over the SPM and XPM
    islands, with an arbitrary power profile.

    In a span, the interference of channel ``k`` on the centre of channel ``i``
    is ``(16/27) (2 - delta_ik) gamma^2 (P_k/B_k)^2 K`` with
    [Semrau_2019_ClosedFormISRS, Eqs. (8)-(9)]

        K = int int |mu(4 pi^2 beta_ik f1 (f2 + f_k - f_i))|^2 df1 df2
        mu(theta) = int_0^L p_k(z) exp(j theta z) dz

    over ``|f1| <= B_i/2``, ``|f2| <= B_k/2``, ``|f1 + f2| <= B_k/2``. The inner
    integral follows from the cumulative integral of ``|mu|^2``, tabulated once
    per interferer; the outer one uses Gauss-Legendre quadrature.
    """
    selected = load.selected(channels)
    f, bandwidth = load.frequencies, load.bandwidths
    span = float(np.max(f) - np.min(f)) + float(np.max(bandwidth))
    beta_max = float(np.max(np.abs(load.fibre.beta2_effective(f, f))))
    theta_max = 4.0 * math.pi**2 * beta_max * 0.5 * float(np.max(bandwidth)) * span
    knee = 25.0 * float(np.max(load.loss))
    theta = np.concatenate(
        [np.linspace(0.0, knee, 500), np.geomspace(knee, max(theta_max, 2.0 * knee), 501)[1:]]
    )
    cumulative = np.stack([_cumulative_mixing(profile.z, p, theta) for p in profile.p])

    nodes, weights = np.polynomial.legendre.leggauss(32)
    result = np.empty(len(selected), dtype=np.float64)
    for position, i in enumerate(selected):
        total = 0.0
        for k in range(f.shape[0]):
            beta = float(np.abs(load.fibre.beta2_effective(f[i], f[k])))
            offset = abs(float(f[k] - f[i]))
            area = 0.0
            # Split at f2 = 0, where the integrand of the SPM island has a kink.
            for lower, upper in ((-0.5 * bandwidth[k], 0.0), (0.0, 0.5 * bandwidth[k])):
                f2 = 0.5 * (upper - lower) * nodes + 0.5 * (upper + lower)
                low = np.maximum(-0.5 * bandwidth[i], -0.5 * bandwidth[k] - f2)
                high = np.minimum(0.5 * bandwidth[i], 0.5 * bandwidth[k] - f2)
                rate = 4.0 * math.pi**2 * beta * (f2 + offset)
                inner = _odd_interp(rate * high, theta, cumulative[k]) - _odd_interp(
                    rate * low, theta, cumulative[k]
                )
                area += float(np.sum(0.5 * (upper - lower) * weights * inner / rate))
            gamma = float(load.fibre.gamma(f[i], f[k]))
            total += (1.0 if k == i else 2.0) * (gamma * load.power_densities[k]) ** 2 * area
        result[position] = 16.0 / 27.0 * total
    return result


def _cumulative_mixing(z: np.ndarray, p: np.ndarray, theta: np.ndarray) -> np.ndarray:
    """``int_0^theta |mu(t)|^2 dt``, with ``p`` taken as exponential between grid
    points so that the integral over ``z`` is exact for each segment."""
    log_slope = np.log(p[1:] / p[:-1]) / np.diff(z)
    phasor = p[None, :] * np.exp(1j * theta[:, None] * z[None, :])
    segments = (phasor[:, 1:] - phasor[:, :-1]) / (log_slope[None, :] + 1j * theta[:, None])
    efficiency = np.abs(np.sum(segments, axis=1)) ** 2
    steps = 0.5 * (efficiency[1:] + efficiency[:-1]) * np.diff(theta)
    return np.concatenate([[0.0], np.cumsum(steps)])


def _odd_interp(x: np.ndarray, grid: np.ndarray, values: np.ndarray) -> np.ndarray:
    return np.asarray(np.sign(x) * np.interp(np.abs(x), grid, values))


# --- CFM5 --------------------------------------------------------------------


def fit_cfm5_loss(load: SpanLoad, profile: PowerProfile) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Fit the loss profile ``alpha(z) = a0 + a1 exp(-s z)`` (field loss, 1/m) of
    every channel [Poggiolini_2022_ClosedFormExpressionsUWB, Eq. (1)].

    For a given ``s``, ``a0`` and ``a1`` solve the weighted least-squares problem
    of [RanjbarZefreh_2020_RealTimeClosedForm, Eq. (30)] on ``ln p`` (weight
    ``p^2``); ``s`` is searched over 1 to 4 times the field loss, as proposed
    there.
    """
    z, p = profile.z, profile.p
    field_loss = 0.5 * load.loss
    weight = p**2
    target = np.log(p)
    best = np.full(p.shape[0], np.inf)
    a0, a1, s = np.zeros_like(best), np.zeros_like(best), np.zeros_like(best)
    for scale in np.linspace(1.0, 4.0, 121):
        rate = scale * field_loss
        ramp = (1.0 - np.exp(-rate[:, None] * z[None, :])) / rate[:, None]
        zz = _integrate(weight * z**2, z)
        ze = _integrate(weight * z * ramp, z)
        ee = _integrate(weight * ramp**2, z)
        zy = -0.5 * _integrate(weight * z * target, z)
        ey = -0.5 * _integrate(weight * ramp * target, z)
        determinant = zz * ee - ze**2
        fitted_a0 = (ee * zy - ze * ey) / determinant
        fitted_a1 = (zz * ey - ze * zy) / determinant
        residual = target + 2.0 * fitted_a0[:, None] * z + 2.0 * fitted_a1[:, None] * ramp
        error = _integrate(weight * residual**2, z)
        better = error < best
        best = np.where(better, error, best)
        a0 = np.where(better, fitted_a0, a0)
        a1 = np.where(better, fitted_a1, a1)
        s = np.where(better, rate, s)
    return a0, a1, s


def _integrate(values: np.ndarray, z: np.ndarray) -> np.ndarray:
    """Trapezoidal rule along the last axis."""
    return np.asarray(np.sum(0.5 * (values[..., 1:] + values[..., :-1]) * np.diff(z), axis=-1))


def cfm5_nli(load: SpanLoad, profile: PowerProfile, channels: Sequence[int] | None = None) -> np.ndarray:
    """NLI of CFM5 [Poggiolini_2022_ClosedFormExpressionsUWB, Eqs. (2)-(6)] for
    Gaussian signals (``rho = 1``)."""
    a0, a1, s = fit_cfm5_loss(load, profile)
    ratio = 2.0 * a1 / s
    order = int(np.max(np.floor(10.0 * np.abs(ratio)))) + 1  # Eq. (6)
    # The sum over q does not depend on the channel under test.
    series = np.empty((order + 1, a0.shape[0]), dtype=np.float64)
    for k in range(order + 1):
        series[k] = sum(
            ratio**q / (math.factorial(q) * (4.0 * a0 + (k + q) * s)) for q in range(order + 1)
        )
        series[k] *= np.exp(-2.0 * ratio) * ratio**k / math.factorial(k)

    f, bandwidth = load.frequencies, load.bandwidths
    selected = load.selected(channels)
    result = np.empty(len(selected), dtype=np.float64)
    for position, n in enumerate(selected):
        beta = np.abs(load.fibre.beta2_effective(f[n], f))  # Eq. (3)
        gamma = load.fibre.gamma(f[n], f)  # Eq. (4)
        multiplicity = np.where(np.arange(f.shape[0]) == n, 1.0, 2.0)
        psi = np.zeros(f.shape[0], dtype=np.float64)
        for k in range(order + 1):  # Eq. (5)
            slope = math.pi**2 * beta * bandwidth[n] / (2.0 * a0 + k * s)
            offset = f - f[n]
            psi += series[k] * (
                np.arcsinh(slope * (offset + 0.5 * bandwidth))
                - np.arcsinh(slope * (offset - 0.5 * bandwidth))
            )
        terms = multiplicity * (gamma * load.power_densities) ** 2 * psi / (2.0 * math.pi * beta)
        result[position] = 16.0 / 27.0 * float(np.sum(terms))
    return result


# --- UCL closed form ---------------------------------------------------------


def ucl_nli(
    load: SpanLoad, *, raman_slope_per_w_km_thz: float = 0.028, channels: Sequence[int] | None = None
) -> np.ndarray:
    """NLI of the UCL closed form [Semrau_2019_ClosedFormISRS, Eqs. (10)-(11)].

    It assumes a triangular Raman gain (total bandwidth up to about 15 THz),
    weak ISRS and ``exp(-alpha L) << 1``. Each channel uses its own loss and the
    fibre's ``gamma(f_i, f_k)``.

    In the published formula the frequency in ``T`` is relative to the centre of
    a uniformly loaded spectrum. Here it is relative to the power-weighted mean
    frequency of the channels, which is the first-order expansion of the general
    solution for an arbitrary load. That generalisation is a derivation made for
    this project, not part of the paper; the two coincide for a uniform load.
    """
    f, bandwidth, power = load.frequencies, load.bandwidths, load.powers
    total_power = float(np.sum(power))
    centroid = float(np.sum(power * f)) / total_power
    slope = raman_slope_per_w_km_thz * 1e-3 / 1e12  # 1/(W m Hz)
    alpha = load.loss
    outer = 2.0 * alpha  # A = alpha + alpha_bar with alpha_bar = alpha
    tilt = (outer - total_power * slope * (f - centroid)) ** 2
    denominator = 3.0 * alpha**2  # alpha_bar (2 alpha + alpha_bar)

    selected = load.selected(channels)
    result = np.empty(len(selected), dtype=np.float64)
    for position, i in enumerate(selected):
        beta = np.abs(load.fibre.beta2_effective(f[i], f))
        gamma = load.fibre.gamma(f[i], f)

        phase = 1.5 * math.pi**2 * beta[i]
        spm = (tilt[i] - alpha[i] ** 2) / alpha[i] * math.asinh(
            phase * bandwidth[i] ** 2 / (math.pi * alpha[i])
        ) + (outer[i] ** 2 - tilt[i]) / outer[i] * math.asinh(
            phase * bandwidth[i] ** 2 / (math.pi * outer[i])
        )
        spm *= 4.0 / 9.0 * (gamma[i] * power[i] / bandwidth[i]) ** 2 * math.pi / (phase * denominator[i])

        k = np.arange(f.shape[0]) != i
        phase_xpm = 2.0 * math.pi**2 * np.abs(f[k] - f[i]) * beta[k]
        xpm = (tilt[k] - alpha[k] ** 2) / alpha[k] * np.arctan(phase_xpm * bandwidth[i] / alpha[k]) + (
            outer[k] ** 2 - tilt[k]
        ) / outer[k] * np.arctan(phase_xpm * bandwidth[i] / outer[k])
        xpm *= 32.0 / 27.0 * (gamma[k] * power[k]) ** 2 / (bandwidth[k] * phase_xpm * denominator[k])
        result[position] = float(spm) + float(np.sum(xpm))
    return result


__all__ = [
    "PowerProfile",
    "SpanLoad",
    "cfm5_nli",
    "fit_cfm5_loss",
    "island_integral_nli",
    "raman_power_profile",
    "ucl_nli",
]

# References
# [Lasagni_2023_GeneralizedRamanScattering] C. Lasagni, P. Serena, A. Bononi, and
#     J.-C. Antona, "A Generalized Raman Scattering Model for Real-Time SNR Estimation of
#     Multi-Band Systems," J. Lightw. Technol., vol. 41, no. 11, pp. 3407-3416, 2023,
#     doi: 10.1109/JLT.2023.3250751.
# [Poggiolini_2022_ClosedFormExpressionsUWB] P. Poggiolini and M. Ranjbar-Zefreh, "Closed
#     Form Expressions of the Nonlinear Interference for UWB Systems," in Proc. European
#     Conf. Optical Communication (ECOC), 2022, arXiv:2207.01001.
# [RanjbarZefreh_2020_RealTimeClosedForm] M. Ranjbar Zefreh and P. Poggiolini, "A
#     Real-Time Closed-Form Model for Nonlinearity Modeling in Ultra-Wide-Band Optical
#     Fiber Links Accounting for Inter-channel Stimulated Raman Scattering and
#     Co-Propagating Raman Amplification," arXiv:2006.03088, 2020.
# [Semrau_2019_ClosedFormISRS] D. Semrau, R. I. Killey, and P. Bayvel, "A Closed-Form
#     Approximation of the Gaussian Noise Model in the Presence of Inter-Channel
#     Stimulated Raman Scattering," J. Lightw. Technol., vol. 37, no. 9, pp. 1924-1936,
#     2019, doi: 10.1109/JLT.2019.2895237.
