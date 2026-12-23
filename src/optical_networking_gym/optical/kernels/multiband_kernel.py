"""Pure-Python twin of ``multiband_kernel.pyx`` (used when the extension is not built).

QoT kernel of the multi-band model: closed-form GN model with inter-channel
stimulated Raman scattering (ISRS) and frequency-dependent fibre parameters.

Power profile of a link state
-----------------------------
The normalised power profile of channel ``k`` in a span is ``p_k(z) =
exp(-alpha_k z + y_k(z))``, with ``alpha_k`` the fibre loss at its own frequency
(power, 1/m) and ``y_k`` the Raman log gain, the solution of the coupled Raman
equations [Lasagni_2023_GeneralizedRamanScattering, Eq. (1)]

    dy_k/dz = sum_j C_kj P_j exp(-alpha_j z + y_j)

(``C`` is ``FibreModel.raman_coupling``). ``y`` varies slowly with frequency, so
it is solved on coarse frequency nodes about 0.5 THz apart: the power of each
channel is split linearly between its two neighbouring nodes, which preserves
the total power and its centroid, and the results are interpolated linearly back
to the channel frequencies. The fibre loss of each channel is kept exact. Along
the fibre, a fourth-order Runge-Kutta scheme takes ``RAMAN_STEPS`` uniform steps
of the effective length ``s(z) = (1 - exp(-alpha_ref z))/alpha_ref``, i.e. short
steps near the span input, where the power is high, and long ones at its end.

Only two moments of ``p_k`` and its value at the span end matter:

    Leff_k = int_0^L p_k dz      I2_k = int_0^L p_k^2 dz      G_k = 1/p_k(L)
    a_k = 2 I2_k / Leff_k^2      (effective loss; alpha_k for exp(-alpha_k z), L -> inf)

They are stored per node *relative to their values without Raman scattering*,
which are known in closed form, so the model is exact when the Raman gain is off.

Noise
-----
All noise-to-signal ratios (NSR) are linear. Per span,

    NSR_ASE = F h f_i B_i (G_i L_in L_out - 1) / P_i

    P_NLI/P_i = (16/27) { gamma_ii^2 g_i^2 rho_i I2_i/(pi beta_ii)
                              asinh(pi^2 beta_ii B_i^2 / (2 a_i))
        + sum_{k != i} 2 gamma_ik^2 g_k^2 rho_k I2_k/(2 pi beta_ik)
            [ asinh(pi^2 beta_ik B_i (f_k - f_i + B_k/2)/a_k)
            - asinh(pi^2 beta_ik B_i (f_k - f_i - B_k/2)/a_k) ] }

with ``g = P/(L_in B)`` the power spectral density in the fibre, ``beta_ik`` the
absolute value of Eq. (3) and ``gamma_ik`` Eq. (4) of
[Poggiolini_2022_ClosedFormExpressionsUWB]. ``G`` includes the ISRS tilt: every
amplifier restores the launch power of each channel (ideal equalisation), as the
multi-band network studies cited in ``docs/docs/multiband.md`` assume.

**Status of the NLI formula.** The structure (one asinh for the self-channel
term, one asinh difference per interferer, CUT bandwidth ``B_i`` in the
argument, ``gamma_ik``, ``beta_ik`` and ``rho``) is that of the published CFM5
[Poggiolini_2022_ClosedFormExpressionsUWB, Eqs. (2)-(5)]. The *two-moment*
treatment of the power profile, i.e. using ``I2_k`` and ``a_k`` where CFM5 fits
``alpha(z)`` and expands in a double series, was **derived for this project and
is not a published formula**. Its anchors are published:

* for ``p = exp(-alpha z)`` and a long span it is CFM1/CFM2
  [RanjbarZefreh_2020_AccurateClosedFormRealTime];
* for strong dispersion the asinh difference tends to a logarithm and the term
  is the cross-channel kernel of the polynomial closed-form model
  [Poggiolini_2026_PolynomialClosedForm, Eq. (24)], in which, by Parseval, the
  whole profile enters only through ``I2_k``;
* for zero dispersion the four-wave-mixing efficiency tends to ``Leff_k^2`` for
  any profile, and ``a_k = 2 I2_k/Leff_k^2`` gives the kernel the limit that CFM1
  has there, ``Leff_k^2`` times ``pi/4`` of the area ``B_i B_k``.

``optical/reference_models.py`` holds CFM5, the UCL closed form and a direct
numerical integration, and the tests check this kernel against all three.
Four-wave mixing between three distinct channels is neglected, as in every
closed form above.

Implementation notes
--------------------
* For two arguments of the same sign, ``asinh(u) - asinh(v) =
  ln[(u + sqrt(1 + u^2))/(v + sqrt(1 + v^2))]``: one logarithm instead of two
  asinh. The term is even in ``f_k - f_i``, so ``|f_k - f_i|`` is used.
* The part of an interferer that overlaps the channel under test is left out.
  Lightpaths never overlap; the rule matters for the static comb of a fully
  loaded link, whose channels under the lightpath are replaced by it.
* Spans of a link with the same fibre parameters form a *group* and are
  evaluated once; a homogeneous link costs the same whatever its span count.

Modulation format
-----------------
``rho`` are the CFM2 factors of [RanjbarZefreh_2020_AccurateClosedFormRealTime,
Eq. (11)] (see ``optical/cfm2.py``), or 1 for Gaussian signals. CFM5 and the
polynomial model use this family of factors unchanged outside the C band. The
accumulated dispersion of each channel follows from ``beta2`` at its own
frequency.

References are listed at the end of the file.
"""

from __future__ import annotations

from collections.abc import Sequence
import math

import numpy as np

from optical_networking_gym.optical.cfm2 import CFM2_COEFFICIENTS

# Steps of the Raman solver (even: the moments use Simpson's rule on the same
# steps). With eight steps the error is set by the spacing of the frequency
# nodes, not by the steps (tests/qot/test_multiband_raman.py).
RAMAN_STEPS = 8

# Columns of the channel table (``LineModel.channels``), one row per possible
# channel centre frequency.
CHANNEL_FREQUENCY = 0  # Hz
CHANNEL_ATTENUATION = 1  # fibre loss relative to 1550 nm
CHANNEL_EFFECTIVE_AREA = 2  # effective area relative to 1550 nm
CHANNEL_GAMMA = 3  # explicit frequency factor of gamma
CHANNEL_POWER = 4  # launch-power factor of the band (offset and tilt), linear
CHANNEL_BAND = 5  # index of the band (column of the noise-figure table)
N_CHANNEL_FIELDS = 6

# Rows of ``LinkState.profile`` (relative to the span without Raman scattering).
PROFILE_GAIN = 0  # amplifier gain G = 1/p(L)
PROFILE_SQUARE = 1  # I2 = int p^2 dz
PROFILE_LOSS = 2  # effective loss a = 2 I2 / Leff^2
N_PROFILE_FIELDS = 3

_H_PLANCK = 6.626e-34
_PI_SQUARED = math.pi * math.pi
_A = (0.0, *CFM2_COEFFICIENTS)  # a1..a18 as _A[1].._A[18]


class LineModel:
    """State-independent inputs shared by every link of the network.

    Args:
        channels: ``(n_positions, N_CHANNEL_FIELDS)`` table of the possible
            channel positions (see the ``CHANNEL_*`` columns).
        reference_frequency: Frequency of the dispersion coefficients (Hz).
        beta2, beta3, beta4: Dispersion coefficients (SI units).
        gamma: Nonlinearity coefficient at the reference, 1/(W m).
        node_start, node_spacing: Frequency grid of the Raman solver (Hz).
        node_attenuation: Fibre loss at the nodes relative to 1550 nm.
        raman_coupling: ``(n_nodes, n_nodes)`` matrix ``C`` of the module
            docstring, 1/(W m).
        cfm2: Apply the CFM2 modulation-format factors.
    """

    def __init__(
        self,
        channels: np.ndarray,
        *,
        reference_frequency: float,
        beta2: float,
        beta3: float,
        beta4: float,
        gamma: float,
        node_start: float,
        node_spacing: float,
        node_attenuation: np.ndarray,
        raman_coupling: np.ndarray,
        cfm2: bool,
    ) -> None:
        self.channels = np.ascontiguousarray(channels, dtype=np.float64)
        self.node_attenuation = np.ascontiguousarray(node_attenuation, dtype=np.float64)
        self.raman_coupling = np.ascontiguousarray(raman_coupling, dtype=np.float64)
        self.n_nodes = int(self.node_attenuation.shape[0])
        if self.channels.ndim != 2 or self.channels.shape[1] != N_CHANNEL_FIELDS:
            raise ValueError(f"channels must have {N_CHANNEL_FIELDS} columns")
        if self.n_nodes < 2:
            raise ValueError("the Raman solver needs at least two frequency nodes")
        if self.raman_coupling.shape != (self.n_nodes, self.n_nodes):
            raise ValueError("raman_coupling must be a square matrix over the nodes")
        self.reference_frequency = float(reference_frequency)
        self.beta2 = float(beta2)
        self.beta3 = float(beta3)
        self.beta4 = float(beta4)
        self.gamma = float(gamma)
        self.node_start = float(node_start)
        self.node_spacing = float(node_spacing)
        self.cfm2 = bool(cfm2)

    def _beta_effective(self, x_i: np.ndarray | float, x_k: np.ndarray | float) -> np.ndarray:
        """``|beta_ik|`` for two frequencies relative to the reference, Eq. (3)
        of [Poggiolini_2022_ClosedFormExpressionsUWB]."""
        return np.asarray(
            np.abs(
                self.beta2
                + math.pi * self.beta3 * (x_i + x_k)
                + (2.0 * _PI_SQUARED / 3.0) * self.beta4 * (x_i * x_i + x_i * x_k + x_k * x_k)
            )
        )

    def _node_position(self, frequency: np.ndarray | float) -> tuple[np.ndarray, np.ndarray]:
        """Lower node index and fractional position of a frequency."""
        position = (np.asarray(frequency, dtype=np.float64) - self.node_start) / self.node_spacing
        node = np.clip(np.floor(position), 0, self.n_nodes - 2).astype(np.intp)
        return node, position - node


class SpanGroups:
    """Spans of one link, grouped by identical fibre and lumped losses.

    Args:
        span_group: Group of every span of the link, in span order.
        span_start_km: Distance from the start of the link to each span input.
        attenuation: Fibre loss of each group at 1550 nm (power, 1/m).
        length: Fibre length of each group (m).
        input_loss, output_loss: Lumped losses of each group (linear).
        noise_figure: ``(n_groups, n_bands)`` sum of the linear noise figures of
            the amplifiers of the group, per band.
    """

    def __init__(
        self,
        span_group: np.ndarray,
        span_start_km: np.ndarray,
        attenuation: np.ndarray,
        length: np.ndarray,
        input_loss: np.ndarray,
        output_loss: np.ndarray,
        noise_figure: np.ndarray,
    ) -> None:
        self.span_group = np.ascontiguousarray(span_group, dtype=np.intp)
        self.span_start_km = np.ascontiguousarray(span_start_km, dtype=np.float64)
        self.attenuation = np.ascontiguousarray(attenuation, dtype=np.float64)
        self.length = np.ascontiguousarray(length, dtype=np.float64)
        self.input_loss = np.ascontiguousarray(input_loss, dtype=np.float64)
        self.output_loss = np.ascontiguousarray(output_loss, dtype=np.float64)
        self.noise_figure = np.ascontiguousarray(noise_figure, dtype=np.float64)
        self.n_spans = int(self.span_group.shape[0])
        self.n_groups = int(self.attenuation.shape[0])
        self.n_bands = int(self.noise_figure.shape[1]) if self.noise_figure.ndim == 2 else 0
        if self.span_start_km.shape[0] != self.n_spans:
            raise ValueError("span_start_km must have one entry per span")
        for values in (self.length, self.input_loss, self.output_loss, self.noise_figure):
            if values.shape[0] != self.n_groups:
                raise ValueError("every group parameter must have one entry per group")
        if self.n_spans and (self.span_group.min() < 0 or self.span_group.max() >= self.n_groups):
            raise ValueError("span_group refers to an unknown group")

    def _sum_by_group(self, values: np.ndarray) -> np.ndarray:
        """Sum ``values`` (one row per span) over the spans of each group."""
        result = np.zeros((self.n_groups, *values.shape[1:]), dtype=np.float64)
        np.add.at(result, self.span_group, values)
        return result


class LinkState:
    """Interferers of a link and their effect on it (power profile and NLI weights).

    Building one solves the Raman equations of every span group, so it is done
    once per change of the link and shared by all candidates evaluated on it.

    Args:
        line: The line model.
        spans: The spans of the link.
        service_ids: Service id of every interferer (negative for a loading
            channel, which is never skipped as "the lightpath itself").
        positions: Row of each interferer in ``line.channels``.
        bandwidths: Bandwidths (Hz).
        launch_powers: Launch powers at the amplifier output (W).
        phi: EGN modulation-format constants (0 for Gaussian signals).
        start_km: Distance from the start of each interferer's route to the
            start of this link (dispersion already accumulated).

    Attributes:
        profile: ``(n_groups, N_PROFILE_FIELDS, n_nodes)`` moments of the power
            profile relative to a span without Raman scattering.
        weight: ``(n_interferers, n_groups)`` ``g_k^2 I2_k sum_spans(rho_k)``.
        effective_loss: ``(n_interferers, n_groups)`` ``a_k`` (1/m).
    """

    def __init__(
        self,
        line: LineModel,
        spans: SpanGroups,
        service_ids: np.ndarray,
        positions: np.ndarray,
        bandwidths: np.ndarray,
        launch_powers: np.ndarray,
        phi: np.ndarray,
        start_km: np.ndarray,
    ) -> None:
        self.spans = spans
        self.service_ids = np.ascontiguousarray(service_ids, dtype=np.int64)
        rows = np.ascontiguousarray(positions, dtype=np.intp)
        bandwidth = np.ascontiguousarray(bandwidths, dtype=np.float64)
        power = np.ascontiguousarray(launch_powers, dtype=np.float64)
        phi_values = np.ascontiguousarray(phi, dtype=np.float64)
        start = np.ascontiguousarray(start_km, dtype=np.float64)
        self.n_interferers = int(self.service_ids.shape[0])
        for values in (rows, bandwidth, power, phi_values, start):
            if values.shape != (self.n_interferers,):
                raise ValueError("every interferer array must have one entry per service id")
        if self.n_interferers and (rows.min() < 0 or rows.max() >= line.channels.shape[0]):
            raise ValueError("an interferer position is outside the channel table")

        channels = line.channels[rows]
        frequency = channels[:, CHANNEL_FREQUENCY]
        self.detuning = frequency - line.reference_frequency
        self.half_bandwidth = 0.5 * bandwidth
        self.effective_area = channels[:, CHANNEL_EFFECTIVE_AREA]

        node, fraction = line._node_position(frequency)
        node_power = np.zeros(line.n_nodes, dtype=np.float64)
        np.add.at(node_power, node, power * (1.0 - fraction))
        np.add.at(node_power, node + 1, power * fraction)
        self.profile = np.stack(
            [
                _raman_profile(line, spans.attenuation[g], spans.length[g], node_power / spans.input_loss[g])
                for g in range(spans.n_groups)
            ]
        )

        attenuation = channels[:, CHANNEL_ATTENUATION][:, None] * spans.attenuation[None, :]
        square, loss = _raman_free_moments(attenuation, spans.length[None, :])
        square = square * _at_nodes(self.profile[:, PROFILE_SQUARE, :], node, fraction)
        self.effective_loss = loss * _at_nodes(self.profile[:, PROFILE_LOSS, :], node, fraction)

        if line.cfm2:
            # Eq. (11) of [RanjbarZefreh_2020_AccurateClosedFormRealTime]; the
            # dispersion follows from beta2 at the interferer's own frequency
            # (ps^2/km, hence the factor 1e27).
            distance_km = spans.span_start_km[:, None] + start[None, :]
            dispersion = 1e27 * line._beta_effective(self.detuning, self.detuning) * distance_km
            constant = _A[1] + _A[2] * phi_values ** _A[3] + _A[4] * phi_values ** _A[5]
            scale = _A[4] * phi_values ** _A[5] * _A[6]
            rho = spans._sum_by_group(constant + scale * (dispersion + _A[7]) ** _A[8]).T
        else:
            rho = np.bincount(spans.span_group, minlength=spans.n_groups).astype(np.float64)[None, :]
        density = power[:, None] / (spans.input_loss[None, :] * bandwidth[:, None])
        self.weight = density**2 * square * rho


def _raman_free_moments(attenuation: np.ndarray, length: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """``I2`` and ``a`` of ``p = exp(-alpha z)`` over a span of finite length."""
    transmission = np.exp(-attenuation * length)
    square = (1.0 - transmission * transmission) / (2.0 * attenuation)
    loss = attenuation * (1.0 + transmission) / (1.0 - transmission)
    return square, loss


def _at_nodes(values: np.ndarray, node: np.ndarray, fraction: np.ndarray) -> np.ndarray:
    """Interpolate ``(n_groups, n_nodes)`` node values to ``(n_channels, n_groups)``."""
    return ((1.0 - fraction) * values[:, node] + fraction * values[:, node + 1]).T


def _raman_profile(
    line: LineModel, attenuation: float, length: float, node_power: np.ndarray
) -> np.ndarray:
    """Solve the Raman equations of one span and reduce them to the moments."""
    profile = np.ones((N_PROFILE_FIELDS, line.n_nodes), dtype=np.float64)
    if not node_power.any():
        return profile
    # With s = (1 - exp(-alpha_ref z))/alpha_ref, dy/ds = C (P e) where e =
    # exp(-(alpha - alpha_ref) z + y) varies slowly along the span.
    excess_loss = attenuation * (line.node_attenuation - 1.0)
    step = (1.0 - math.exp(-attenuation * length)) / attenuation / RAMAN_STEPS

    def distance(half_steps: int) -> float:
        return -math.log(1.0 - attenuation * (0.5 * half_steps * step)) / attenuation

    def slope(half_steps: int, log_gain: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        envelope = np.exp(-excess_loss * distance(half_steps) + log_gain)
        return line.raman_coupling @ (node_power * envelope), envelope

    y = np.zeros(line.n_nodes, dtype=np.float64)
    moments = np.zeros((4, line.n_nodes), dtype=np.float64)
    for index in range(RAMAN_STEPS + 1):
        k1, envelope = slope(2 * index, y)
        # Simpson's rule in s for int p dz = int e ds and
        # int p^2 dz = int e^2 (1 - alpha_ref s) ds, with and without Raman gain.
        weight = 1.0 if index in (0, RAMAN_STEPS) else (4.0 if index % 2 else 2.0)
        decay = 1.0 - attenuation * index * step
        passive = np.exp(-excess_loss * distance(2 * index))
        moments[0] += weight * envelope
        moments[1] += weight * decay * envelope**2
        moments[2] += weight * passive
        moments[3] += weight * decay * passive**2
        if index == RAMAN_STEPS:
            break
        k2, _ = slope(2 * index + 1, y + 0.5 * step * k1)
        k3, _ = slope(2 * index + 1, y + 0.5 * step * k2)
        k4, _ = slope(2 * index + 2, y + step * k3)
        y = y + (step / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)

    effective_length = moments[0] / moments[2]
    profile[PROFILE_GAIN] = np.exp(-y)
    profile[PROFILE_SQUARE] = moments[1] / moments[3]
    profile[PROFILE_LOSS] = profile[PROFILE_SQUARE] / effective_length**2
    return profile


class _Channel:
    """Channel under test: everything that does not depend on the link."""

    def __init__(
        self, line: LineModel, row: np.ndarray, bandwidth: float, launch_power: float, phi: float
    ) -> None:
        self.frequency = float(row[CHANNEL_FREQUENCY])
        self.attenuation = float(row[CHANNEL_ATTENUATION])
        self.effective_area = float(row[CHANNEL_EFFECTIVE_AREA])
        self.band = int(row[CHANNEL_BAND])
        self.bandwidth = bandwidth
        self.power = launch_power
        self.detuning = self.frequency - line.reference_frequency
        self.beta = float(line._beta_effective(self.detuning, self.detuning))
        node, fraction = line._node_position(self.frequency)
        self.node = int(node)
        self.fraction = float(fraction)
        # (16/27)/pi (2 gamma_ref f_i/f_ref)^2: gamma_ik = gamma_ref (f_i/f_ref)
        # 2/(A_i + A_k) with relative effective areas.
        self.prefactor = 16.0 / (27.0 * math.pi) * (2.0 * line.gamma * float(row[CHANNEL_GAMMA])) ** 2
        # CFM2 factor of the self-channel term: rho = constant + scale (b + a17)^a18.
        self.rho_constant = 1.0
        self.rho_scale = 0.0
        if line.cfm2:
            scale = _A[12] * phi ** _A[13]
            self.rho_constant = (
                _A[9] + _A[10] * phi ** _A[11] + scale * (1.0 + _A[14] * (bandwidth * 1e-12) ** _A[15])
            )
            self.rho_scale = scale * _A[16]


def _own_noise(line: LineModel, link: LinkState, start_km: float, channel: _Channel) -> tuple[float, float]:
    """ASE and self-channel NSR of the channel on one link."""
    spans = link.spans
    attenuation = channel.attenuation * spans.attenuation
    transmission = np.exp(-attenuation * spans.length)
    square, loss = _raman_free_moments(attenuation, spans.length)
    left, right = 1.0 - channel.fraction, channel.fraction
    at_node = left * link.profile[:, :, channel.node] + right * link.profile[:, :, channel.node + 1]

    gain = spans.input_loss * spans.output_loss * at_node[:, PROFILE_GAIN] / transmission
    ase = (
        _H_PLANCK
        * channel.frequency
        * channel.bandwidth
        * float(np.sum(spans.noise_figure[:, channel.band] * (gain - 1.0)))
        / channel.power
    )

    rho = np.full(spans.n_spans, channel.rho_constant, dtype=np.float64)
    if channel.rho_scale != 0.0:
        dispersion = 1e27 * channel.beta * (start_km + spans.span_start_km)
        rho += channel.rho_scale * (dispersion + _A[17]) ** _A[18]
    density = channel.power / (spans.input_loss * channel.bandwidth)
    argument = (
        _PI_SQUARED * channel.beta * channel.bandwidth**2 / (2.0 * loss * at_node[:, PROFILE_LOSS])
    )
    sci = float(
        np.sum(
            density**2
            * square
            * at_node[:, PROFILE_SQUARE]
            * spans._sum_by_group(rho)
            * np.arcsinh(argument)
        )
    )
    return ase, channel.prefactor * sci / (4.0 * channel.effective_area**2 * channel.beta)


def _cross_noise(line: LineModel, link: LinkState, channel: _Channel, current_service_id: int) -> float:
    """Cross-channel NSR of the channel on one link."""
    keep = link.service_ids != current_service_id
    if not keep.any():
        return 0.0
    detuning = link.detuning[keep]
    offset = np.abs(detuning - channel.detuning)
    half = link.half_bandwidth[keep]
    beta = line._beta_effective(channel.detuning, detuning)
    area = channel.effective_area + link.effective_area[keep]
    slope = _PI_SQUARED * beta[:, None] * channel.bandwidth / link.effective_loss[keep]

    # Edges of the interferer seen from the centre of the channel under test,
    # without the part that overlaps the channel itself.
    own = 0.5 * channel.bandwidth
    upper = np.maximum(offset + half, own)
    lower = np.maximum(offset - half, own)
    far = np.maximum(half - offset, own)  # other side of an interferer that covers the channel

    def edge(frequency: np.ndarray | float) -> np.ndarray:
        argument = slope * np.reshape(frequency, (-1, 1))
        return argument + np.sqrt(1.0 + argument * argument)

    ratio = edge(upper) / edge(lower) * (edge(far) / edge(own))
    terms = link.weight[keep] * np.log(ratio)
    return float(channel.prefactor * np.sum(np.sum(terms, axis=1) / (area * area * beta)))


def _evaluate_path(
    line: LineModel,
    links: Sequence[LinkState],
    link_start_km: np.ndarray,
    channel: _Channel,
    current_service_id: int,
    nli_scale: float,
    extra_nsr: float,
    limit: float = math.inf,
) -> tuple[float, float, float, float] | None:
    """``(total, ase, nli, worst_link_nli_share)`` of the channel on a path, or
    ``None`` as soon as the accumulated noise exceeds ``limit``: every term is
    non-negative, and those that need no loop over the interferers come first."""
    own = [_own_noise(line, link, float(start), channel) for link, start in zip(links, link_start_km)]
    noise = extra_nsr + sum(ase + nli_scale * sci for ase, sci in own)
    if noise > limit:
        return None
    total_ase = total_nli = worst = 0.0
    for link, (ase, sci) in zip(links, own):
        xci = _cross_noise(line, link, channel, current_service_id)
        noise += nli_scale * xci
        if noise > limit:
            return None
        nli = sci + xci
        total_ase += ase
        total_nli += nli
        if ase + nli > 0.0:
            worst = max(worst, nli / (ase + nli))
    total_nli *= nli_scale
    return total_ase + total_nli + extra_nsr, total_ase, total_nli, worst


def path_noise(
    line: LineModel,
    links: Sequence[LinkState],
    link_start_km: np.ndarray,
    channel_row: np.ndarray,
    *,
    current_service_id: int,
    bandwidth: float,
    launch_power: float,
    cut_phi: float = 0.0,
    nli_scale: float = 1.0,
    extra_nsr: float = 0.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, float, float, float, float]:
    """Noise of one channel on a path.

    Args:
        line: The line model.
        links: State of every link of the path, in route order.
        link_start_km: Distance from the start of the route to each link.
        channel_row: Row of the channel table for the channel's position.
        current_service_id: Interferer to leave out (the channel itself).
        bandwidth: Bandwidth of the channel (Hz).
        launch_power: Its launch power (W), band offset included.
        cut_phi: Its EGN modulation-format constant.
        nli_scale: Factor on the NLI for coherent accumulation.
        extra_nsr: Node and transceiver NSR added to the total.

    Returns:
        Per-link ASE, self-channel and cross-channel NSR, then the path totals:
        NSR, ASE NSR, NLI NSR and the largest share of NLI on a link.
    """
    channel = _Channel(line, np.asarray(channel_row, dtype=np.float64), bandwidth, launch_power, cut_phi)
    own = [_own_noise(line, link, float(start), channel) for link, start in zip(links, link_start_km)]
    link_ase = np.array([ase for ase, _ in own], dtype=np.float64)
    link_sci = np.array([sci for _, sci in own], dtype=np.float64)
    link_xci = np.array(
        [_cross_noise(line, link, channel, current_service_id) for link in links], dtype=np.float64
    )
    totals = _evaluate_path(
        line, links, link_start_km, channel, current_service_id, nli_scale, extra_nsr
    )
    assert totals is not None  # no limit given
    return link_ase, link_sci, link_xci, *totals


def summarize_candidate_starts(
    line: LineModel,
    links: Sequence[LinkState],
    link_start_km: np.ndarray,
    candidate_starts: np.ndarray,
    *,
    current_service_id: int,
    service_num_slots: int,
    bandwidth: float,
    launch_power: float,
    threshold: float,
    cut_phi: float = 0.0,
    nli_scale: float = 1.0,
    extra_nsr: float = 0.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """GSNR check of a lightpath at every candidate start slot.

    The channel table has one row per half slot, so a lightpath of ``n`` slots
    that starts at slot ``s`` is centred at row ``2 s + n``. ``launch_power`` (W)
    is the launch power before the band factor (``CHANNEL_POWER``).

    Returns:
        Threshold check, GSNR margin (dB), share of NLI in the noise and largest
        such share on a link, per candidate.
    """
    count = int(candidate_starts.shape[0])
    meets = np.zeros(count, dtype=np.bool_)
    margin = np.zeros(count, dtype=np.float64)
    share = np.zeros(count, dtype=np.float64)
    worst = np.zeros(count, dtype=np.float64)
    for index, start in enumerate(np.asarray(candidate_starts).tolist()):
        row = line.channels[2 * start + service_num_slots]
        power = launch_power * float(row[CHANNEL_POWER])
        channel = _Channel(line, row, bandwidth, power, cut_phi)
        totals = _evaluate_path(
            line, links, link_start_km, channel, current_service_id, nli_scale, extra_nsr
        )
        assert totals is not None  # no limit given
        total, ase, nli, worst[index] = totals
        share[index] = nli / (ase + nli) if ase + nli > 0.0 else 0.0
        gsnr = 10.0 * math.log10(1.0 / total)
        meets[index] = gsnr >= threshold
        margin[index] = gsnr - threshold
    return meets, margin, share, worst


def first_feasible_start(
    line: LineModel,
    links: Sequence[LinkState],
    link_start_km: np.ndarray,
    candidate_starts: np.ndarray,
    *,
    current_service_id: int,
    service_num_slots: int,
    bandwidth: float,
    launch_power: float,
    threshold: float,
    cut_phi: float = 0.0,
    nli_scale: float = 1.0,
    extra_nsr: float = 0.0,
) -> int:
    """First candidate start, in the given order, that meets the threshold, or -1.

    Same arguments as :func:`summarize_candidate_starts`, and the same decision
    for every candidate. The evaluation stops at the first feasible candidate,
    and that of a candidate as soon as the noise accumulated so far exceeds the
    limit (every term is non-negative), so an infeasible format costs little.
    """
    # The limit only discards candidates that are clearly infeasible; the decision
    # itself is taken in dB, as in ``summarize_candidate_starts``.
    limit = 10.0 ** (-threshold / 10.0) * (1.0 + 1e-9)
    for start in np.asarray(candidate_starts).tolist():
        row = line.channels[2 * start + service_num_slots]
        power = launch_power * float(row[CHANNEL_POWER])
        channel = _Channel(line, row, bandwidth, power, cut_phi)
        totals = _evaluate_path(
            line, links, link_start_km, channel, current_service_id, nli_scale, extra_nsr, limit
        )
        if totals is not None and 10.0 * math.log10(1.0 / totals[0]) >= threshold:
            return int(start)
    return -1


__all__ = [
    "CHANNEL_ATTENUATION",
    "CHANNEL_BAND",
    "CHANNEL_EFFECTIVE_AREA",
    "CHANNEL_FREQUENCY",
    "CHANNEL_GAMMA",
    "CHANNEL_POWER",
    "LineModel",
    "LinkState",
    "N_CHANNEL_FIELDS",
    "N_PROFILE_FIELDS",
    "PROFILE_GAIN",
    "PROFILE_LOSS",
    "PROFILE_SQUARE",
    "RAMAN_STEPS",
    "SpanGroups",
    "first_feasible_start",
    "path_noise",
    "summarize_candidate_starts",
]

# References
# [Lasagni_2023_GeneralizedRamanScattering] C. Lasagni, P. Serena, A. Bononi, and
#     J.-C. Antona, "A Generalized Raman Scattering Model for Real-Time SNR Estimation of
#     Multi-Band Systems," J. Lightw. Technol., vol. 41, no. 11, pp. 3407-3416, 2023,
#     doi: 10.1109/JLT.2023.3250751.
# [Poggiolini_2022_ClosedFormExpressionsUWB] P. Poggiolini and M. Ranjbar-Zefreh, "Closed
#     Form Expressions of the Nonlinear Interference for UWB Systems," in Proc. European
#     Conf. Optical Communication (ECOC), 2022, arXiv:2207.01001.
# [Poggiolini_2026_PolynomialClosedForm] P. Poggiolini, Y. Jiang, Y. Gao, and
#     F. Forghieri, "Polynomial Closed Form Model for Ultra-Wideband Transmission Systems,"
#     J. Lightw. Technol., vol. 44, no. 16, pp. 7100-7117, 2026,
#     doi: 10.1109/JLT.2026.3678322, arXiv:2508.21563.
# [RanjbarZefreh_2020_AccurateClosedFormRealTime] M. Ranjbar Zefreh, F. Forghieri,
#     S. Piciaccia, and P. Poggiolini, "Accurate closed-form real-time EGN model formula
#     leveraging machine-learning over 8500 thoroughly randomized full C-band systems,"
#     J. Lightw. Technol., vol. 38, no. 18, pp. 4987-4999, 2020,
#     doi: 10.1109/JLT.2020.2997395.
