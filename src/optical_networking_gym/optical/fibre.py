"""Frequency-dependent parameters of the fibre, for the multi-band QoT model.

The single-band QoT kernel uses constant fibre parameters, which holds over one
band. Over 10-20 THz all of them change with frequency, and the lightpaths also
exchange power through stimulated Raman scattering (SRS). :class:`FibreModel`
holds

* the **attenuation profile**, as a shape relative to 1550 nm. The loss
  coefficient of every span (``Span.attenuation_db_per_km``) stays the value at
  1550 nm, so topologies, inventories and span updates keep their meaning;
* the **dispersion**, as ``beta2``, ``beta3`` and ``beta4`` at 1550 nm;
* the **nonlinearity coefficient** ``gamma(f_i, f_k)``, from the effective area
  versus frequency;
* the **Raman gain spectrum** (:class:`RamanGainSpectrum`).

The defaults describe standard single-mode fibre (ITU-T G.652.D) and match the
single-band kernel at 1550 nm: ``D = 16.7 ps/(nm km)`` is ``|beta2| = 21.3
ps^2/km`` and ``gamma = 1.3 /W/km``. Every default is documented where it is
defined; the references are listed at the end of the file.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
import math

import numpy as np

SPEED_OF_LIGHT = 299_792_458.0
REFERENCE_WAVELENGTH = 1550e-9
REFERENCE_FREQUENCY = SPEED_OF_LIGHT / REFERENCE_WAVELENGTH

# Range over which the model is offered: the S, C, L and U bands (1450-1675 nm).
# * The O band is excluded on purpose: the closed form keeps only self- and
#   cross-channel terms, and at the zero-dispersion wavelength such a model misses
#   the NLI by 1.8 dB on average and up to 3.5 dB
#   [Jarmolovicius_2024_OptimisingOtoU, Table I, "SSFM vs. GN-CFM"].
# * The E band is excluded because the expansion of the dispersion around 1550 nm
#   no longer holds: up to ``beta4`` it is within 2 % of a linear ``D(lambda)`` at
#   1450 nm, but 10 % off at 1400 nm and 31 % off at 1360 nm.
MIN_FREQUENCY = SPEED_OF_LIGHT / 1675e-9
MAX_FREQUENCY = SPEED_OF_LIGHT / 1450e-9
# The PoliTo closed-form models lose accuracy gradually below about
# 3 ps/(nm km) [Jiang_2025_ExperimentalTestClosedForm, Sec. II].
MIN_ABS_DISPERSION_PS_NM_KM = 3.0

# Quadratic fit of the measured loss of a low-loss single-mode fibre over the E,
# S, C and L bands, in dB/km with the wavelength in nm
# [Lasagni_2023_GeneralizedRamanScattering, Sec. II]. Only its shape relative to
# 1550 nm is used.
_LOSS_FIT_COEFFICIENTS = (3.7685e-6, -7.3764e-5, 0.162)

# Step-index fibre behind the effective-area profile: core radius 4.2 um,
# cladding index 1.45 and relative index step 0.31 %
# [DAmico_2022_ScalableDisaggregatedGGN, Sec. III-C]. Only its shape relative to
# 1550 nm is used.
_CORE_RADIUS = 4.2e-6
_CORE_INDEX = 1.45
_INDEX_STEP = 0.0031

# Ten-Lorentzian fit of the imaginary part of the Raman susceptibility of silica:
# rows of (F_j, Omega_j / 2 pi [THz], Delta_j / 2 pi [THz])
# [Vanholsbeeck_2005_RamanInducedPowerTilt, Eq. (6) and Table I].
_SILICA_RAMAN_LINES = np.array(
    [
        [-1.5690, 0.0532, 1.2745],
        [5.6979, 4.1560, 7.4252],
        [-6.5340, 5.2066, 5.2615],
        [4.7408, 6.4445, 4.8111],
        [-2.0005, 7.2368, 3.7719],
        [0.1426, 14.9782, 0.6586],
        [5.9511, 15.7841, 4.2635],
        [-3.2483, 16.3591, 2.2120],
        [-2.4842, 18.2431, 5.4013],
        [0.4010, 24.4251, 1.3313],
    ],
    dtype=np.float64,
)

_THZ = 1e12
_PER_KM = 1e-3  # 1/km -> 1/m

Table = tuple[tuple[float, float], ...]


def _silica_susceptibility(offset_thz: np.ndarray) -> np.ndarray:
    """``Im[chi_R]`` of silica at the given pump-Stokes offsets (THz), Eq. (6) of
    [Vanholsbeeck_2005_RamanInducedPowerTilt] (up to a constant factor)."""
    strength, centre, width = _SILICA_RAMAN_LINES.T
    offset = np.asarray(offset_thz, dtype=np.float64)[..., None]
    numerator = 2.0 * offset * strength * centre * width**2
    denominator = (width**2 + centre**2) ** 2 + offset**2 * (
        offset**2 + 2.0 * width**2 - 2.0 * centre**2
    )
    return np.asarray(np.sum(numerator / denominator, axis=-1))


# Peak of the expression above, at an offset of 13.7 THz.
_SILICA_SUSCEPTIBILITY_PEAK = float(
    np.max(_silica_susceptibility(np.linspace(13.0, 14.5, 1501)))
)


def _as_table(name: str, points: Sequence[Sequence[float]]) -> Table:
    """Validated ``(abscissa, value)`` table as nested tuples (hashable)."""
    table = tuple((float(x), float(y)) for x, y in points)
    if len(table) < 2:
        raise ValueError(f"{name} needs at least two (abscissa, value) points")
    if not all(math.isfinite(x) and math.isfinite(y) for x, y in table):
        raise ValueError(f"{name} must hold finite numbers")
    if any(upper[0] <= lower[0] for lower, upper in zip(table, table[1:])):
        raise ValueError(f"{name} must be sorted by strictly increasing abscissa")
    return table


def _interpolate(table: Table, x: np.ndarray) -> np.ndarray:
    abscissae, values = np.array(table, dtype=np.float64).T
    return np.asarray(np.interp(x, abscissae, values))


@dataclass(frozen=True, slots=True)
class RamanGainSpectrum:
    """Raman gain efficiency ``g(f_pump - f_signal)``, in 1/(W km).

    The gain is averaged over the relative polarisation of pump and signal and
    divided by the effective area, as measured in transmission fibres. Its
    dependence on the pump frequency (proportional to ``f_pump`` and to the
    inverse of the pump-signal effective area, a few percent over C+L+S) is
    neglected, as in Sec. III-D of [DAmico_2022_ScalableDisaggregatedGGN]. Use
    the constructors rather than the fields.
    """

    kind: str = "silica"
    scale: float = 0.40
    cutoff_thz: float = math.inf
    table: Table = ()

    def __post_init__(self) -> None:
        if self.kind not in {"silica", "triangular", "table", "none"}:
            raise ValueError(f"unknown Raman gain spectrum {self.kind!r}")
        if not (math.isfinite(self.scale) and self.scale >= 0.0):
            raise ValueError("the Raman gain must be finite and non-negative")
        if self.cutoff_thz <= 0.0:
            raise ValueError("cutoff_thz must be positive")
        if self.kind == "table":
            table = _as_table("the Raman gain table", self.table)
            if table[0][0] < 0.0 or any(gain < 0.0 for _, gain in table):
                raise ValueError("the Raman gain table must hold non-negative offsets and gains")
            object.__setattr__(self, "table", table)

    @classmethod
    def silica(cls, peak_per_w_km: float = 0.40) -> RamanGainSpectrum:
        """Analytic silica spectrum of [Vanholsbeeck_2005_RamanInducedPowerTilt]
        scaled to a peak value.

        Reported peaks for standard single-mode fibre lie between 0.385 and 0.42
        1/(W km): 0.385 [Sambo_2020_ProvisioningMultiBand, Fig. 4], 0.4135
        (data set of [Buglia_2024_ClosedFormRamanAmplification]) and 0.4195 for a
        1454 nm pump (GNPy). The default is the middle of that range.
        """
        return cls(kind="silica", scale=peak_per_w_km)

    @classmethod
    def triangular(
        cls, slope_per_w_km_thz: float = 0.028, cutoff_thz: float = math.inf
    ) -> RamanGainSpectrum:
        """Gain that grows linearly with the offset, up to an optional cut-off.

        This is the approximation behind the closed-form ISRS models, with the
        slope of standard single-mode fibre
        [Semrau_2019_ModulationFormatCorrection, Table II]. It holds up to
        offsets of about 15 THz. Meant for comparisons and tests.
        """
        return cls(kind="triangular", scale=slope_per_w_km_thz, cutoff_thz=cutoff_thz)

    @classmethod
    def from_table(
        cls, offsets_thz: Sequence[float], gains_per_w_km: Sequence[float]
    ) -> RamanGainSpectrum:
        """Tabulated spectrum, interpolated linearly and zero beyond the table."""
        return cls(kind="table", table=tuple(zip(offsets_thz, gains_per_w_km, strict=True)))

    @classmethod
    def none(cls) -> RamanGainSpectrum:
        """No Raman gain: every channel decays with its own fibre loss."""
        return cls(kind="none", scale=0.0)

    def gain(self, offset: np.ndarray | float) -> np.ndarray:
        """Gain (1/(W m)) at pump-signal frequency offsets (Hz, non-negative)."""
        offset_thz = np.asarray(offset, dtype=np.float64) / _THZ
        if self.kind == "silica":
            shape = _silica_susceptibility(offset_thz) / _SILICA_SUSCEPTIBILITY_PEAK
            gain_per_w_km = self.scale * np.maximum(shape, 0.0)
        elif self.kind == "triangular":
            gain_per_w_km = np.where(offset_thz <= self.cutoff_thz, self.scale * offset_thz, 0.0)
        elif self.kind == "table":
            inside = offset_thz <= self.table[-1][0]
            gain_per_w_km = np.where(inside, _interpolate(self.table, offset_thz), 0.0)
        else:
            gain_per_w_km = np.zeros_like(offset_thz)
        return np.asarray(gain_per_w_km * _PER_KM)


@dataclass(frozen=True, slots=True)
class FibreModel:
    """Fibre of every span of the network, as a function of frequency.

    Attributes:
        dispersion: Dispersion ``D`` at 1550 nm, ps/(nm km). The default is the
            ``|beta2| = 21.3 ps^2/km`` of the single-band kernel.
        dispersion_slope: ``dD/dlambda`` at 1550 nm, ps/(nm^2 km); default from
            [WON_2023_TechnoEconomicAnalysis].
        dispersion_curvature: ``d2D/dlambda2`` at 1550 nm, ps/(nm^3 km).
        nonlinear_coefficient: ``gamma`` at 1550 nm, 1/(W km).
        nonlinear_index: Kerr index ``n2`` (m^2/W)
            [DAmico_2022_ScalableDisaggregatedGGN]. It converts between
            ``gamma`` and the effective area.
        raman_gain: Raman gain spectrum.
        attenuation_profile: Shape of the loss versus frequency: ``"silica"``
            (fit of [Lasagni_2023_GeneralizedRamanScattering]), ``"flat"``, or a
            table of ``(THz, dB/km)`` points. Only the shape matters: it is
            scaled to the loss of each span at 1550 nm.
        nonlinearity_profile: Effective area versus frequency: ``"step_index"``
            (Gaussian mode of a step-index fibre), a table of ``(THz, um^2)``
            points (scaled like the attenuation), or ``"flat"`` for a constant
            ``gamma``.
    """

    dispersion: float = 16.7
    dispersion_slope: float = 0.058
    dispersion_curvature: float = 0.0
    nonlinear_coefficient: float = 1.3
    nonlinear_index: float = 2.6e-20
    raman_gain: RamanGainSpectrum = field(default_factory=RamanGainSpectrum.silica)
    attenuation_profile: str | Table = "silica"
    nonlinearity_profile: str | Table = "step_index"

    def __post_init__(self) -> None:
        for name in ("dispersion", "dispersion_slope", "dispersion_curvature"):
            if not math.isfinite(getattr(self, name)):
                raise ValueError(f"{name} must be finite")
        for name in ("nonlinear_coefficient", "nonlinear_index"):
            value = getattr(self, name)
            if not (math.isfinite(value) and value > 0.0):
                raise ValueError(f"{name} must be finite and positive")
        self._normalise_profile("attenuation_profile", ("silica", "flat"))
        self._normalise_profile("nonlinearity_profile", ("step_index", "flat"))

    def _normalise_profile(self, name: str, keywords: tuple[str, ...]) -> None:
        value = getattr(self, name)
        if isinstance(value, str):
            if value not in keywords:
                raise ValueError(f"{name} must be one of {', '.join(keywords)} or a table, got {value!r}")
            return
        table = _as_table(name, value)
        if any(point <= 0.0 for _, point in table):
            raise ValueError(f"{name} must hold positive values")
        if not table[0][0] * _THZ <= REFERENCE_FREQUENCY <= table[-1][0] * _THZ:
            raise ValueError(f"{name} must cover 1550 nm ({REFERENCE_FREQUENCY / _THZ:.2f} THz)")
        object.__setattr__(self, name, table)

    @classmethod
    def flat(
        cls,
        *,
        dispersion: float = 16.7,
        nonlinear_coefficient: float = 1.3,
        raman_gain: RamanGainSpectrum | None = None,
    ) -> FibreModel:
        """Fibre with constant loss, ``beta2`` and ``gamma`` and, by default, no
        Raman gain: the assumptions of the single-band kernel."""
        wavelength_nm = REFERENCE_WAVELENGTH * 1e9
        return cls(
            dispersion=dispersion,
            # D = -2 pi c beta2 / lambda^2 with a constant beta2.
            dispersion_slope=-2.0 * dispersion / wavelength_nm,
            dispersion_curvature=6.0 * dispersion / wavelength_nm**2,
            nonlinear_coefficient=nonlinear_coefficient,
            raman_gain=RamanGainSpectrum.none() if raman_gain is None else raman_gain,
            attenuation_profile="flat",
            nonlinearity_profile="flat",
        )

    # -- dispersion -------------------------------------------------------
    # Conversions of [Jarmolovicius_2024_OptimisingOtoU, Eqs. (1)-(3)].

    @property
    def beta2(self) -> float:
        """Group-velocity dispersion at 1550 nm, s^2/m."""
        d, _, _ = self._dispersion_si()
        return -d * REFERENCE_WAVELENGTH**2 / (2.0 * math.pi * SPEED_OF_LIGHT)

    @property
    def beta3(self) -> float:
        """Third-order dispersion at 1550 nm, s^3/m."""
        d, slope, _ = self._dispersion_si()
        wavelength = REFERENCE_WAVELENGTH
        return (
            wavelength**3
            * (2.0 * d + slope * wavelength)
            / (2.0 * math.pi * SPEED_OF_LIGHT) ** 2
        )

    @property
    def beta4(self) -> float:
        """Fourth-order dispersion at 1550 nm, s^4/m."""
        d, slope, curvature = self._dispersion_si()
        wavelength = REFERENCE_WAVELENGTH
        return (
            -(wavelength**4)
            * (6.0 * d + 6.0 * slope * wavelength + curvature * wavelength**2)
            / (2.0 * math.pi * SPEED_OF_LIGHT) ** 3
        )

    def _dispersion_si(self) -> tuple[float, float, float]:
        """``(D, S, dS/dlambda)`` in s/m^2, s/m^3 and s/m^4."""
        return self.dispersion * 1e-6, self.dispersion_slope * 1e3, self.dispersion_curvature * 1e12

    def beta2_effective(self, frequency_i: np.ndarray | float, frequency_k: np.ndarray | float) -> np.ndarray:
        """Dispersion (s^2/m, signed) that governs the interference of channel
        ``k`` on channel ``i``: Eq. (3) of
        [Poggiolini_2022_ClosedFormExpressionsUWB]. With ``f_i = f_k`` it is
        ``beta2`` at that frequency."""
        x_i = np.asarray(frequency_i, dtype=np.float64) - REFERENCE_FREQUENCY
        x_k = np.asarray(frequency_k, dtype=np.float64) - REFERENCE_FREQUENCY
        return np.asarray(
            self.beta2
            + math.pi * self.beta3 * (x_i + x_k)
            + (2.0 * math.pi**2 / 3.0) * self.beta4 * (x_i**2 + x_i * x_k + x_k**2)
        )

    def dispersion_at(self, frequency: np.ndarray | float) -> np.ndarray:
        """Dispersion ``D`` in ps/(nm km) at a frequency (Hz)."""
        f = np.asarray(frequency, dtype=np.float64)
        beta2 = self.beta2_effective(f, f)
        return np.asarray(-2.0 * math.pi * f**2 / SPEED_OF_LIGHT * beta2 * 1e6)

    # -- loss, nonlinearity, Raman gain -----------------------------------

    def relative_attenuation(self, frequency: np.ndarray | float) -> np.ndarray:
        """Loss coefficient (dB/km) at a frequency over its value at 1550 nm."""
        f = np.asarray(frequency, dtype=np.float64)
        if self.attenuation_profile == "flat":
            return np.ones_like(f)
        if self.attenuation_profile == "silica":
            quadratic, linear, constant = _LOSS_FIT_COEFFICIENTS
            detuning_nm = (SPEED_OF_LIGHT / f - REFERENCE_WAVELENGTH) * 1e9
            return np.asarray((quadratic * detuning_nm**2 + linear * detuning_nm + constant) / constant)
        return self._relative_table(self.attenuation_profile, f)

    def relative_effective_area(self, frequency: np.ndarray | float) -> np.ndarray:
        """Effective area at a frequency over its value at 1550 nm."""
        f = np.asarray(frequency, dtype=np.float64)
        if self.nonlinearity_profile == "flat":
            return np.ones_like(f)
        if self.nonlinearity_profile == "step_index":
            return np.asarray(_step_index_area(f) / _step_index_area(REFERENCE_FREQUENCY))
        return self._relative_table(self.nonlinearity_profile, f)

    def gamma_frequency_factor(self, frequency: np.ndarray | float) -> np.ndarray:
        """Explicit frequency factor of ``gamma(f_i, f_k)``, ``f_i / f_ref``
        (1 for a constant ``gamma``)."""
        f = np.asarray(frequency, dtype=np.float64)
        if self.nonlinearity_profile == "flat":
            return np.ones_like(f)
        return np.asarray(f / REFERENCE_FREQUENCY)

    def gamma(self, frequency_i: np.ndarray | float, frequency_k: np.ndarray | float) -> np.ndarray:
        """Nonlinearity coefficient (1/(W m)) for the interference of channel
        ``k`` on channel ``i``: ``(2 pi f_i / c) 2 n2 / (Aeff(f_i) + Aeff(f_k))``,
        Eq. (4) of [Poggiolini_2022_ClosedFormExpressionsUWB], written relative
        to its value at 1550 nm."""
        area = self.relative_effective_area(frequency_i) + self.relative_effective_area(frequency_k)
        return np.asarray(
            self.nonlinear_coefficient * _PER_KM * self.gamma_frequency_factor(frequency_i) * 2.0 / area
        )

    def effective_area_um2(self, frequency: np.ndarray | float) -> np.ndarray:
        """Effective area (um^2) implied by ``nonlinear_coefficient`` and
        ``nonlinear_index`` at 1550 nm, times the profile."""
        reference = (
            2.0
            * math.pi
            * self.nonlinear_index
            / (REFERENCE_WAVELENGTH * self.nonlinear_coefficient * _PER_KM)
        )
        return np.asarray(reference * 1e12 * self.relative_effective_area(frequency))

    def raman_coupling(self, frequencies: np.ndarray, *, photon_energy: bool = True) -> np.ndarray:
        """Matrix ``C[i, j]`` (1/(W m)) of the coupled Raman equations

            d ln P_i / dz = -alpha_i + sum_j C[i, j] P_j

        with ``C[i, j] = g(f_j - f_i)`` for ``f_j > f_i`` (gain) and
        ``-(f_i / f_j) g(f_i - f_j)`` for ``f_j < f_i`` (depletion).

        The photon-energy factor on the depletion is printed inconsistently in
        the literature: [Lasagni_2023_GeneralizedRamanScattering, Eq. (1)] and
        [Zischler_2025_ClosedFormISRS, Eq. (1)] use a ratio above one, while
        Eq. (1) of [Buglia_2024_ClosedFormRamanAmplification] prints its inverse
        for the pumps. A photon lost at ``f_i`` creates one at ``f_j < f_i``, so
        the power lost is ``f_i / f_j > 1`` times the power gained, the form used
        here. ``photon_energy=False`` drops the factor; the total power is then
        conserved up to the fibre loss, which the tests check.
        """
        f = np.asarray(frequencies, dtype=np.float64)
        offset = f[None, :] - f[:, None]  # f_j - f_i
        gain = self.raman_gain.gain(np.abs(offset))
        depletion = gain * (f[:, None] / f[None, :]) if photon_energy else gain
        return np.where(offset > 0.0, gain, np.where(offset < 0.0, -depletion, 0.0))

    # -- validity ---------------------------------------------------------

    def validate_range(self, frequency_min: float, frequency_max: float) -> None:
        """Raise ``ValueError`` unless the model holds over a frequency range."""
        if frequency_min < MIN_FREQUENCY or frequency_max > MAX_FREQUENCY:
            raise ValueError(
                f"the multi-band model covers {MIN_FREQUENCY / _THZ:.1f}-{MAX_FREQUENCY / _THZ:.1f} THz "
                f"(1450-1675 nm), got {frequency_min / _THZ:.2f}-{frequency_max / _THZ:.2f} THz; "
                "the O band is excluded because a closed form with self- and cross-channel "
                "interference only does not hold near zero dispersion, and the E band because the "
                "dispersion expansion around 1550 nm is not accurate there"
            )
        for name, table in (
            ("attenuation_profile", self.attenuation_profile),
            ("nonlinearity_profile", self.nonlinearity_profile),
        ):
            if not isinstance(table, str) and not (
                table[0][0] * _THZ <= frequency_min and frequency_max <= table[-1][0] * _THZ
            ):
                raise ValueError(
                    f"{name} covers {table[0][0]:g}-{table[-1][0]:g} THz, "
                    f"not {frequency_min / _THZ:.2f}-{frequency_max / _THZ:.2f} THz"
                )
        dispersion = self.dispersion_at(np.linspace(frequency_min, frequency_max, 201))
        lowest = float(np.min(np.abs(dispersion)))
        if lowest < MIN_ABS_DISPERSION_PS_NM_KM or np.any(np.sign(dispersion) != np.sign(dispersion[0])):
            raise ValueError(
                f"the dispersion falls to {lowest:.2f} ps/(nm km) within "
                f"{frequency_min / _THZ:.2f}-{frequency_max / _THZ:.2f} THz; the closed-form model "
                f"needs at least {MIN_ABS_DISPERSION_PS_NM_KM:g} ps/(nm km)"
            )

    @staticmethod
    def _relative_table(table: str | Table, frequency: np.ndarray) -> np.ndarray:
        assert not isinstance(table, str)  # keywords are handled by the callers
        reference = _interpolate(table, np.asarray(REFERENCE_FREQUENCY / _THZ))
        return np.asarray(_interpolate(table, frequency / _THZ) / reference)


def _step_index_area(frequency: np.ndarray | float) -> np.ndarray:
    """Effective area ``pi w^2`` (m^2) of a Gaussian mode of radius ``w = a /
    sqrt(ln V)``, with the normalised frequency ``V = (2 pi / lambda) a n1
    sqrt(2 Delta)`` [DAmico_2022_ScalableDisaggregatedGGN, Eqs. (5)-(6)]."""
    normalised_frequency = (
        2.0
        * math.pi
        * np.asarray(frequency, dtype=np.float64)
        / SPEED_OF_LIGHT
        * _CORE_RADIUS
        * _CORE_INDEX
        * math.sqrt(2.0 * _INDEX_STEP)
    )
    return np.asarray(math.pi * _CORE_RADIUS**2 / np.log(normalised_frequency))


__all__ = [
    "FibreModel",
    "MAX_FREQUENCY",
    "MIN_ABS_DISPERSION_PS_NM_KM",
    "MIN_FREQUENCY",
    "REFERENCE_FREQUENCY",
    "REFERENCE_WAVELENGTH",
    "RamanGainSpectrum",
    "SPEED_OF_LIGHT",
]

# References
# [Buglia_2024_ClosedFormRamanAmplification] H. Buglia, M. Jarmolovicius, L. Galdino,
#     R. I. Killey, and P. Bayvel, "A Closed-Form Expression for the Gaussian Noise Model
#     in the Presence of Raman Amplification," J. Lightw. Technol., vol. 42, no. 2,
#     pp. 636-648, 2024, doi: 10.1109/JLT.2023.3315127; data set doi: 10.5522/04/21696401.
# [DAmico_2022_ScalableDisaggregatedGGN] A. D'Amico, B. Correia, E. London, E. Virgillito,
#     G. Borraccini, A. Napoli, and V. Curri, "Scalable and Disaggregated GGN
#     Approximation Applied to a C+L+S Optical Network," J. Lightw. Technol., vol. 40,
#     no. 11, pp. 3499-3511, 2022, doi: 10.1109/JLT.2022.3162134.
# [Jarmolovicius_2024_OptimisingOtoU] M. Jarmolovicius, D. Semrau, H. Buglia,
#     M. Shevchenko, F. M. Ferreira, E. Sillekens, P. Bayvel, and R. I. Killey, "Optimising
#     O-to-U Band Transmission Using Fast ISRS Gaussian Noise Numerical Integral Model,"
#     J. Lightw. Technol., vol. 42, no. 20, pp. 7095-7103, 2024,
#     doi: 10.1109/JLT.2024.3417696, arXiv:2401.18022.
# [Jiang_2025_ExperimentalTestClosedForm] Y. Jiang, A. Nespola, S. Straullu, F. Forghieri,
#     S. Piciaccia, A. Tanzi, M. Ranjbar Zefreh, G. Bosco, and P. Poggiolini, "Experimental
#     Test of a Closed-Form EGN Model Over C+L Bands," J. Lightw. Technol., vol. 43, no. 2,
#     pp. 439-449, 2025, doi: 10.1109/JLT.2024.3455752.
# [Lasagni_2023_GeneralizedRamanScattering] C. Lasagni, P. Serena, A. Bononi, and
#     J.-C. Antona, "A Generalized Raman Scattering Model for Real-Time SNR Estimation of
#     Multi-Band Systems," J. Lightw. Technol., vol. 41, no. 11, pp. 3407-3416, 2023,
#     doi: 10.1109/JLT.2023.3250751.
# [Poggiolini_2022_ClosedFormExpressionsUWB] P. Poggiolini and M. Ranjbar-Zefreh, "Closed
#     Form Expressions of the Nonlinear Interference for UWB Systems," in Proc. European
#     Conf. Optical Communication (ECOC), 2022, arXiv:2207.01001.
# [Sambo_2020_ProvisioningMultiBand] N. Sambo, A. Ferrari, A. Napoli, N. Costa, J. Pedro,
#     B. Sommerkorn-Krombholz, P. Castoldi, and V. Curri, "Provisioning in Multi-Band
#     Optical Networks," J. Lightw. Technol., vol. 38, no. 9, pp. 2598-2605, 2020,
#     doi: 10.1109/JLT.2020.2983227.
# [Semrau_2019_ModulationFormatCorrection] D. Semrau, E. Sillekens, R. I. Killey, and
#     P. Bayvel, "A Modulation Format Correction Formula for the Gaussian Noise Model in
#     the Presence of Inter-Channel Stimulated Raman Scattering," J. Lightw. Technol.,
#     vol. 37, no. 19, pp. 5122-5131, 2019, doi: 10.1109/JLT.2019.2929461.
# [Vanholsbeeck_2005_RamanInducedPowerTilt] F. Vanholsbeeck, S. Coen, P. Emplit,
#     M. Haelterman, and T. Sylvestre, "Raman-Induced Power Tilt in Arbitrarily Large
#     Wavelength-Division-Multiplexed Systems," IEEE Photon. Technol. Lett., vol. 17,
#     no. 1, pp. 88-90, 2005, doi: 10.1109/LPT.2004.837726.
# [WON_2023_TechnoEconomicAnalysis] Wideband Optical Networks (WON), "Deliverable D1.3:
#     Techno-economic analysis of wideband optical transmission," H2020-MSCA-ITN project,
#     grant agreement 814276, 2023.
# [Zischler_2025_ClosedFormISRS] L. A. Zischler et al., "Closed-form Expression for the
#     Power Profile in Wideband Systems with Inter-channel Stimulated Raman Scattering,"
#     arXiv:2508.00093, 2025.
