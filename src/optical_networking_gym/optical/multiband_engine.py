"""QoT engine of multi-band scenarios (``ScenarioConfig.band_plan``).

:class:`MultibandQoTEngine` has the interface of
:class:`~optical_networking_gym.optical.qot_engine.QoTEngine` and evaluates the
model of ``kernels/multiband_kernel``: inter-channel stimulated Raman scattering
(ISRS), frequency-dependent fibre parameters, and noise figure and launch power
per band. :func:`make_qot_engine` returns the engine a scenario needs.

What is computed when
---------------------
* Once per engine: the *channel table* (fibre parameters and launch-power factor
  at every possible channel centre, i.e. every half slot) and the Raman coupling
  between the frequency nodes.
* Once per link and change of its lightpaths: a ``LinkState``, i.e. the Raman
  power profile and the NLI weight of every interferer. States are cached by the
  version of the link in the runtime state.
* Per candidate: the kernel's sum over the interferers of each link.

A candidate is evaluated against the *current* state of the links, without its
own effect on the power profile. The difference with the GSNR recomputed right
after its establishment is a few hundredths of a dB (see
``docs/docs/multiband.md`` and the tests).
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any

import numpy as np

from optical_networking_gym.config.band_plan import BandPlan
from optical_networking_gym.config.scenario import ScenarioConfig
from optical_networking_gym.contracts import Modulation
from optical_networking_gym.network.topology import PathRecord, Span, TopologyModel
from optical_networking_gym.runtime.runtime_state import ActiveService, RuntimeState

from .fibre import REFERENCE_FREQUENCY, FibreModel
from .kernels import multiband_kernel as kernel
from .qot_engine import QoTEngine, _CandidateBatchSummary, _modulation_phi, _PreparedPathInputs

# Largest spacing of the frequency nodes of the Raman solver (Hz). The Raman gain
# is smooth on this scale; the resulting error on the span gain is about 0.02 dB
# on a fully lit 20 THz link (tests/qot/test_multiband_raman.py).
RAMAN_NODE_SPACING = 0.5e12

# Service id of the loading channels of ``link_loading="full"``.
_LOADING_CHANNEL_ID = -1


def make_qot_engine(config: ScenarioConfig, topology: TopologyModel) -> QoTEngine:
    """The QoT engine of a scenario: :class:`MultibandQoTEngine` when it has a
    band plan, the single-band :class:`QoTEngine` otherwise."""
    if config.band_plan is None:
        return QoTEngine(config, topology)
    return MultibandQoTEngine(config, topology)


def build_line_model(
    fibre: FibreModel,
    frequencies: np.ndarray,
    *,
    frequency_min: float,
    frequency_max: float,
    cfm2: bool,
    power_factors: np.ndarray | None = None,
    bands: np.ndarray | None = None,
) -> kernel.LineModel:
    """Kernel inputs shared by every link of a network.

    Args:
        fibre: Fibre model.
        frequencies: Possible channel centre frequencies (Hz), one per row of
            the channel table.
        frequency_min, frequency_max: Range covered by the Raman solver (Hz); it
            must contain every channel.
        cfm2: Apply the CFM2 modulation-format factors.
        power_factors: Launch-power factor (linear) of each row (default 1).
        bands: Band index of each row (default 0).
    """
    f = np.asarray(frequencies, dtype=np.float64)
    channels = np.empty((f.shape[0], kernel.N_CHANNEL_FIELDS), dtype=np.float64)
    channels[:, kernel.CHANNEL_FREQUENCY] = f
    channels[:, kernel.CHANNEL_ATTENUATION] = fibre.relative_attenuation(f)
    channels[:, kernel.CHANNEL_EFFECTIVE_AREA] = fibre.relative_effective_area(f)
    channels[:, kernel.CHANNEL_GAMMA] = fibre.gamma_frequency_factor(f)
    channels[:, kernel.CHANNEL_POWER] = 1.0 if power_factors is None else power_factors
    channels[:, kernel.CHANNEL_BAND] = 0.0 if bands is None else bands
    nodes = np.linspace(
        frequency_min,
        frequency_max,
        max(math.ceil((frequency_max - frequency_min) / RAMAN_NODE_SPACING - 1e-9), 1) + 1,
    )
    return kernel.LineModel(
        channels,
        reference_frequency=REFERENCE_FREQUENCY,
        beta2=fibre.beta2,
        beta3=fibre.beta3,
        beta4=fibre.beta4,
        gamma=fibre.nonlinear_coefficient * 1e-3,
        node_start=float(nodes[0]),
        node_spacing=float(nodes[1] - nodes[0]),
        node_attenuation=fibre.relative_attenuation(nodes),
        raman_coupling=fibre.raman_coupling(nodes),
        cfm2=cfm2,
    )


@dataclass(slots=True)
class _Route:
    """State- and topology-independent description of a route, in its canonical
    direction. It depends on the span lengths only, which never change."""

    link_ids: tuple[int, ...]
    link_start_km: np.ndarray
    start_km_by_link: dict[int, float]
    nli_scale: float
    extra_nsr: float


@dataclass(slots=True)
class _PreparedMultibandInputs(_PreparedPathInputs):
    links: list[kernel.LinkState]
    link_start_km: np.ndarray


# Kernel inputs of an established lightpath on one link: channel-table row,
# bandwidth (Hz), launch power (W), EGN constant and accumulated distance (km).
_Interferer = tuple[int, float, float, float, float]


@dataclass(slots=True)
class _CachedLink:
    """State of a link and what it was computed from."""

    state_id: int
    version: int
    interferers: dict[int, tuple[ActiveService, _Interferer]]
    link: kernel.LinkState


class MultibandQoTEngine(QoTEngine):
    """GSNR of lightpaths in a multi-band system (see ``docs/docs/multiband.md``).

    As in the base class, the model is undirected and the GSNR of a route is
    computed once, in its canonical direction.

    Launch powers given to the public methods (``launch_power`` of
    ``summarize_candidate_at`` and similar) are the *nominal* power of the
    request, as returned by ``launch_power_for``; the band offset and tilt, and
    the scaling with the bandwidth if ``launch_power_reference_bandwidth`` is
    set, are applied by :meth:`channel_launch_power`. ``noise_breakdown`` takes
    the power actually launched, like ``ActiveService.launch_power``.
    """

    _supports_band_plan = True

    def __init__(self, config: ScenarioConfig, topology: TopologyModel) -> None:
        if config.band_plan is None:
            raise ValueError("MultibandQoTEngine needs a scenario with a band_plan")
        self.plan: BandPlan = config.band_plan
        self.fibre = FibreModel() if config.fibre is None else config.fibre
        self._validate_topology(topology)
        super().__init__(config, topology)
        self._full_loading = config.link_loading == "full"

        # One row per half slot (row 2 s + n is the centre of a lightpath of n
        # slots that starts at slot s), then one per loading channel.
        half_slot = 0.5 * self.plan.slot_bandwidth
        grid = self.plan.frequency_start + half_slot * np.arange(2 * self.plan.num_slots + 1)
        comb, self._comb_bandwidths = _loading_comb(self.plan, config.loading_channel_bandwidth)
        frequencies = np.concatenate([grid, comb])
        bands, power_factors = _band_parameters(self.plan, frequencies)
        self.line = build_line_model(
            self.fibre,
            frequencies,
            frequency_min=self.plan.frequency_start,
            frequency_max=self.plan.frequency_end,
            cfm2=self._cfm2,
            power_factors=power_factors,
            bands=bands,
        )
        self._power_factors: list[float] = power_factors.tolist()
        self._comb_rows = np.arange(grid.shape[0], frequencies.shape[0], dtype=np.intp)

        self._routes: dict[tuple[int, ...], _Route] = {}
        self._span_groups: dict[int, kernel.SpanGroups] = {}
        self._links: dict[int, _CachedLink] = {}
        self._loaded_links: dict[int, kernel.LinkState] = {}

    # -- physical layer ---------------------------------------------------

    def _validate_topology(self, topology: TopologyModel) -> None:
        for link in topology.links:
            if any(span.gain_ripple is not None for span in link.spans):
                raise ValueError(
                    f"link {link.id} has amplifiers with gain ripple, which the multi-band model does "
                    "not support (it assumes per-channel equalisation in every span); build the "
                    "inventory with gain_ripple_scale=0"
                )

    def _invalidate_links(self, link_ids: set[int]) -> None:
        for link_id in link_ids:
            self._span_groups.pop(link_id, None)
            self._links.pop(link_id, None)
            self._loaded_links.pop(link_id, None)

    def _spans(self, link_id: int) -> kernel.SpanGroups:
        """Spans of a link, those with the same parameters grouped together."""
        cached = self._span_groups.get(link_id)
        if cached is not None:
            return cached
        spans = self.topology.links[link_id].spans
        members: dict[tuple[float, ...], list[int]] = {}
        for index, span in enumerate(spans):
            key = (span.attenuation_db_per_km, span.length_km, span.input_loss_db, span.output_loss_db)
            members.setdefault(key, []).append(index)
        span_group = np.empty(len(spans), dtype=np.intp)
        for group, indices in enumerate(members.values()):
            span_group[indices] = group
        first = [spans[indices[0]] for indices in members.values()]
        groups = kernel.SpanGroups(
            span_group,
            self._link_span_start_km[link_id],
            np.array([2.0 * span.attenuation_normalized for span in first]),
            np.array([span.length_km * 1e3 for span in first]),
            np.array([span.input_loss_linear for span in first]),
            np.array([span.output_loss_linear for span in first]),
            np.array([self._noise_figure_sums([spans[i] for i in indices]) for indices in members.values()]),
        )
        self._span_groups[link_id] = groups
        return groups

    def _noise_figure_sums(self, spans: list[Span]) -> list[float]:
        """Sum over ``spans`` of the linear noise figure, for every band.

        The noise figure of a band is that of the band plan, shifted by the
        deviation of the span from the scenario's nominal noise figure, so that
        inventories and aging (``SpanUpdate.noise_figure_db``) act on all bands.
        """
        nominal = self.config.default_noise_figure_db
        return [
            sum(
                10.0
                ** (
                    (
                        span.noise_figure_db
                        if band.noise_figure_db is None
                        else band.noise_figure_db + (span.noise_figure_db - nominal)
                    )
                    / 10.0
                )
                for span in spans
            )
            for band in self.plan.bands
        ]

    # -- launch power -----------------------------------------------------

    def _density_factor(self, bandwidth: float) -> float:
        """Scaling of the launch power with the bandwidth of the channel."""
        reference = self.config.launch_power_reference_bandwidth
        return 1.0 if reference is None else bandwidth / reference

    def channel_launch_power(
        self, launch_power: float, service_slot_start: int, service_num_slots: int
    ) -> float:
        bandwidth = self.plan.slot_bandwidth * service_num_slots
        band_factor = self._power_factors[2 * service_slot_start + service_num_slots]
        return launch_power * self._density_factor(bandwidth) * band_factor

    # -- link state -------------------------------------------------------

    def _route(self, path: PathRecord) -> _Route:
        cached = self._routes.get(path.link_ids)
        if cached is not None:
            return cached
        link_ids = self._canonical_link_ids(path)
        lengths = np.array([self._link_length_km[link_id] for link_id in link_ids], dtype=np.float64)
        starts = np.concatenate(([0.0], np.cumsum(lengths[:-1])))
        nli_scale, add, express, drop, transceiver = self._compute_path_terms(link_ids)
        route = _Route(
            link_ids=link_ids,
            link_start_km=starts,
            start_km_by_link=dict(zip(link_ids, starts.tolist())),
            nli_scale=nli_scale,
            extra_nsr=add + express + drop + transceiver,
        )
        self._routes[path.link_ids] = route
        return route

    def link_state(self, state: RuntimeState, link_id: int) -> kernel.LinkState:
        """Power profile and interferers of a link in the runtime state: its
        lightpaths, or the static comb with ``link_loading="full"``."""
        if self._full_loading:
            loaded = self._loaded_links.get(link_id)
            if loaded is None:
                loaded = self._loaded_links[link_id] = self._load_link(link_id)
            return loaded

        version = int(state.link_versions[link_id])
        cached = self._links.get(link_id)
        if cached is not None and cached.version == version and cached.state_id == state.state_id:
            return cached.link

        # The kernel inputs of a lightpath do not change while it is established,
        # so only the lightpaths added since the last refresh are read. The
        # service object is compared, not its id, which may have been reused.
        known = {} if cached is None else cached.interferers
        interferers: dict[int, tuple[ActiveService, _Interferer]] = {}
        for service_id in sorted(state.link_active_service_ids[link_id]):
            service = state.active_services_by_id[service_id]
            entry = known.get(service_id)
            if entry is None or entry[0] is not service:
                entry = (service, self._interferer(service, link_id))
            interferers[service_id] = entry
        table = np.array([entry[1] for entry in interferers.values()], dtype=np.float64).reshape(-1, 5)
        link = kernel.LinkState(
            self.line,
            self._spans(link_id),
            np.fromiter(interferers, dtype=np.int64, count=len(interferers)),
            table[:, 0].astype(np.intp),
            table[:, 1],
            table[:, 2],
            table[:, 3],
            table[:, 4],
        )
        self._links[link_id] = _CachedLink(state.state_id, version, interferers, link)
        return link

    def _interferer(self, service: ActiveService, link_id: int) -> _Interferer:
        if service.modulation is None:
            raise ValueError(f"active service {service.service_id} is missing modulation for QoT evaluation")
        start, count = service.service_slot_start, service.service_num_slots
        power = service.launch_power
        if power <= 0.0:
            power = self.channel_launch_power(self._launch_power, start, count)
        return (
            2 * start + count,
            count * self.plan.slot_bandwidth,
            power,
            0.0 if self._gaussian_signals else _modulation_phi(service.modulation),
            self._route(service.path).start_km_by_link[link_id],
        )

    def _load_link(self, link_id: int) -> kernel.LinkState:
        """State of a fully lit link: adjacent loading channels over every band,
        with the power density of a channel of ``loading_channel_bandwidth``
        launched at the scenario's power. They carry noise, i.e. Gaussian
        signals (``Phi = 0``)."""
        count = self._comb_rows.shape[0]
        width = self.config.loading_channel_bandwidth
        density = self._launch_power * self._density_factor(width) / width
        band_factor = self.line.channels[self._comb_rows, kernel.CHANNEL_POWER]
        return kernel.LinkState(
            self.line,
            self._spans(link_id),
            np.full(count, _LOADING_CHANNEL_ID, dtype=np.int64),
            self._comb_rows,
            self._comb_bandwidths,
            density * self._comb_bandwidths * band_factor,
            np.zeros(count),
            np.zeros(count),
        )

    # -- evaluation hooks of the base class -------------------------------

    def _prepare_candidate_summary_inputs(
        self, state: RuntimeState, path: PathRecord
    ) -> _PreparedMultibandInputs:
        route = self._route(path)
        return _PreparedMultibandInputs(
            nli_scale=route.nli_scale,
            extra_nsr=route.extra_nsr,
            links=[self.link_state(state, link_id) for link_id in route.link_ids],
            link_start_km=route.link_start_km,
        )

    def _channel_row(self, center_frequency: float) -> np.ndarray:
        """Channel-table row of a centre frequency, computed when the frequency
        is not on the half-slot grid."""
        position = 2.0 * (center_frequency - self.plan.frequency_start) / self.plan.slot_bandwidth
        row = round(position)
        if 0 <= row <= 2 * self.plan.num_slots and abs(position - row) < 1e-6:
            return self.line.channels[row]
        frequency = np.array([center_frequency], dtype=np.float64)
        bands, power_factors = _band_parameters(self.plan, frequency)
        values = np.empty(kernel.N_CHANNEL_FIELDS, dtype=np.float64)
        values[kernel.CHANNEL_FREQUENCY] = center_frequency
        values[kernel.CHANNEL_ATTENUATION] = self.fibre.relative_attenuation(frequency)[0]
        values[kernel.CHANNEL_EFFECTIVE_AREA] = self.fibre.relative_effective_area(frequency)[0]
        values[kernel.CHANNEL_GAMMA] = self.fibre.gamma_frequency_factor(frequency)[0]
        values[kernel.CHANNEL_POWER] = power_factors[0]
        values[kernel.CHANNEL_BAND] = bands[0]
        return values

    def _channel_noise(
        self,
        prepared: _PreparedPathInputs,
        *,
        service_id: int,
        center_frequency: float,
        bandwidth: float,
        launch_power: float,
        modulation: Modulation | None,
        split_nli: bool = False,
    ) -> tuple[Any, ...]:
        assert isinstance(prepared, _PreparedMultibandInputs)
        link_ase, link_sci, link_xci, total, ase, nli, worst = kernel.path_noise(
            self.line,
            prepared.links,
            prepared.link_start_km,
            self._channel_row(center_frequency),
            current_service_id=service_id,
            bandwidth=bandwidth,
            launch_power=launch_power,
            cut_phi=self._cut_phi(modulation),
            nli_scale=prepared.nli_scale,
            extra_nsr=prepared.extra_nsr,
        )
        link_nli = link_sci + link_xci
        result = (link_ase + link_nli, link_ase, link_nli, total, ase, nli, worst)
        return (*result, link_sci, link_xci) if split_nli else result

    def _summarize_candidate_starts_prepared(
        self,
        *,
        prepared_inputs: _PreparedPathInputs,
        service_id: int,
        service_num_slots: int,
        candidate_starts: np.ndarray | list[int] | tuple[int, ...],
        threshold: float,
        launch_power: float | None = None,
        path: PathRecord | None = None,
        modulation: Modulation | None = None,
    ) -> _CandidateBatchSummary:
        meets_threshold, osnr_margin, nli_share, worst_link_nli_share = kernel.summarize_candidate_starts(
            self.line,
            candidate_starts=np.asarray(candidate_starts, dtype=np.int32),
            **self._batch_arguments(
                prepared_inputs, service_id, service_num_slots, threshold, launch_power, modulation
            ),
        )
        return _CandidateBatchSummary(
            meets_threshold=meets_threshold,
            osnr_margin=osnr_margin,
            nli_share=nli_share,
            worst_link_nli_share=worst_link_nli_share,
        )

    def first_feasible_start(
        self,
        *,
        state: RuntimeState,
        service_id: int,
        path: PathRecord,
        modulation: Modulation,
        service_num_slots: int,
        candidate_starts: Any,
        launch_power: float | None = None,
    ) -> int | None:
        start = kernel.first_feasible_start(
            self.line,
            candidate_starts=np.asarray(candidate_starts, dtype=np.int32),
            **self._batch_arguments(
                self._prepare_candidate_summary_inputs(state, path),
                service_id,
                service_num_slots,
                modulation.minimum_osnr + self.config.margin,
                launch_power,
                modulation,
            ),
        )
        return None if start < 0 else start

    def _batch_arguments(
        self,
        prepared: _PreparedPathInputs,
        service_id: int,
        service_num_slots: int,
        threshold: float,
        launch_power: float | None,
        modulation: Modulation | None,
    ) -> dict[str, Any]:
        """Arguments shared by the kernel functions that evaluate many starts."""
        assert isinstance(prepared, _PreparedMultibandInputs)
        bandwidth = self.plan.slot_bandwidth * service_num_slots
        nominal_power = self._launch_power if launch_power is None else launch_power
        return {
            "links": prepared.links,
            "link_start_km": prepared.link_start_km,
            "current_service_id": service_id,
            "service_num_slots": service_num_slots,
            "bandwidth": bandwidth,
            # The kernel applies the band factor of each candidate.
            "launch_power": nominal_power * self._density_factor(bandwidth),
            "threshold": threshold,
            "cut_phi": self._cut_phi(modulation),
            "nli_scale": prepared.nli_scale,
            "extra_nsr": prepared.extra_nsr,
        }


def _loading_comb(plan: BandPlan, bandwidth: float) -> tuple[np.ndarray, np.ndarray]:
    """Centre frequencies and bandwidths of adjacent loading channels that fill
    every band; the last one of a band is cut at the band edge."""
    centres: list[float] = []
    widths: list[float] = []
    for band in plan.bands:
        lower, upper = plan.band_edges(band.name)
        count = math.ceil((upper - lower) / bandwidth - 1e-9)
        for index in range(count):
            start = lower + index * bandwidth
            end = min(start + bandwidth, upper)
            centres.append(0.5 * (start + end))
            widths.append(end - start)
    return np.array(centres, dtype=np.float64), np.array(widths, dtype=np.float64)


def _band_parameters(plan: BandPlan, frequencies: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Band index and launch-power factor (linear) at each frequency. Positions
    in a guard gap take the band below it; no lightpath is centred there."""
    bands = np.zeros(frequencies.shape[0], dtype=np.int64)
    factors = np.empty(frequencies.shape[0], dtype=np.float64)
    for index, band in enumerate(plan.bands):
        lower, _ = plan.band_edges(band.name)
        inside = (frequencies >= lower) if index else np.ones_like(frequencies, dtype=np.bool_)
        detuning_thz = (frequencies[inside] - plan.band_centre(band.name)) / 1e12
        bands[inside] = index
        factors[inside] = 10.0 ** (
            (band.launch_power_offset_db + band.launch_power_tilt_db_per_thz * detuning_thz) / 10.0
        )
    return bands, factors


__all__ = ["MultibandQoTEngine", "RAMAN_NODE_SPACING", "build_line_model", "make_qot_engine"]
