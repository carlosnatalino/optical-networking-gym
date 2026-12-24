from __future__ import annotations

from collections.abc import Iterable, Iterator, Sequence
from dataclasses import dataclass, replace
import math

import numpy as np

from optical_networking_gym.contracts import (
    Modulation,
    QoTRequest,
    QoTResult,
    ServiceQoTUpdate,
    ServiceRequest,
)
from .cfm2 import ABS_BETA2_PS2_PER_KM, PHI_BY_SPECTRAL_EFFICIENCY, rho_interferer
from .crosstalk import CrosstalkModel, make_crosstalk_model, ratio_to_db
from .kernels.qot_kernel import path_noise, summarize_candidate_starts
from optical_networking_gym.network.allocation import core_path_at, core_paths_at
from optical_networking_gym.runtime.runtime_state import ActiveService, RuntimeState
from optical_networking_gym.network.topology import PathRecord, Span, TopologyModel
from optical_networking_gym.config.scenario import ScenarioConfig


# Candidates evaluated at once at the start of ``QoTEngine.first_feasible_start``. A kernel
# call costs as much as a few candidates, so evaluating one at a time would not be faster.
_FIRST_BATCH_SIZE = 4


def dbm_to_watt(power_dbm: float) -> float:
    """Convert a power in dBm to watts."""
    return float(10 ** ((power_dbm - 30.0) / 10.0))


def _osnr_db_to_nsr(osnr_db: float | None) -> float:
    return 0.0 if osnr_db is None else float(10 ** (-osnr_db / 10.0))


def _xt_limit(modulation: Modulation) -> float:
    """Largest crosstalk a format tolerates (``Modulation.inband_xt``), linear."""
    return float(10 ** (modulation.inband_xt / 10.0))


def _modulation_phi(modulation: Modulation) -> float:
    """EGN constant ``Phi`` of a modulation format (by spectral efficiency)."""
    phi = PHI_BY_SPECTRAL_EFFICIENCY.get(modulation.spectral_efficiency)
    if phi is None:
        raise ValueError(
            f"no EGN Phi constant for modulation {modulation.name!r} "
            f"(spectral efficiency {modulation.spectral_efficiency})"
        )
    return phi


@dataclass(slots=True)
class _LinkInterferenceCache:
    """Interferers of one core of one link."""

    version: int
    service_ids: np.ndarray
    center_frequencies: np.ndarray
    bandwidths: np.ndarray
    phi_modulation: np.ndarray
    launch_powers: np.ndarray
    # CFM2 XCI factors, row-major ``(n_spans_link, n_services)`` flattened
    # (empty unless ``nli_modulation_correction == "cfm2"``).
    rho: np.ndarray


@dataclass(slots=True)
class _PathSummaryStaticInputs:
    """State-independent inputs of a route, cached by its link sequence and
    laid out in the route's canonical direction (see ``QoTEngine``)."""

    link_ids: tuple[int, ...]
    span_offsets: np.ndarray
    span_lengths: np.ndarray
    span_attenuation: np.ndarray
    span_noise_figure: np.ndarray
    span_input_loss: np.ndarray
    span_output_loss: np.ndarray
    span_power_offset_db: np.ndarray
    # Path constants (see ``QoTEngine._compute_path_terms``).
    terms: tuple[float, float, float, float, float]
    extra_nsr: float
    no_running_offsets: np.ndarray
    # CFM2 only (``None`` otherwise): distance (km) from the start of the
    # route, in its canonical direction, to the start of every link.
    link_start_km: dict[int, float] | None


@dataclass(slots=True)
class _PreparedCandidateSummaryInputs:
    nli_scale: float
    extra_nsr: float
    span_offsets: np.ndarray
    span_lengths: np.ndarray
    span_attenuation: np.ndarray
    span_noise_figure: np.ndarray
    span_input_loss: np.ndarray
    span_output_loss: np.ndarray
    span_power_offset_db: np.ndarray
    running_offsets: np.ndarray
    running_service_ids: np.ndarray
    running_center_frequencies: np.ndarray
    running_bandwidths: np.ndarray
    running_phi_modulation: np.ndarray
    running_launch_powers: np.ndarray
    running_rho: np.ndarray


@dataclass(frozen=True, slots=True)
class _Placement:
    """Where a lightpath of a multi-core network lies: the core of every link of
    ``path.link_ids``, and its slots on the grid of a core."""

    cores: tuple[int, ...]
    slot_start: int
    num_slots: int


class _PreparedCores:
    """Kernel inputs of a route of a multi-core network, one set per core path, prepared
    when the first candidate on it is evaluated (only the lightpaths in the same core of
    a link interfere nonlinearly)."""

    __slots__ = ("_engine", "_by_cores", "path", "state")

    def __init__(self, engine: QoTEngine, state: RuntimeState, path: PathRecord) -> None:
        self._engine = engine
        self._by_cores: dict[tuple[int, ...], _PreparedCandidateSummaryInputs] = {}
        self.state = state
        self.path = path

    def on(self, cores: tuple[int, ...]) -> _PreparedCandidateSummaryInputs:
        """Inputs of the core path ``cores`` (one core per link of ``path.link_ids``)."""
        prepared = self._by_cores.get(cores)
        if prepared is None:
            prepared = self._engine._prepare_core_path_inputs(self.state, self.path, cores)
            self._by_cores[cores] = prepared
        return prepared


@dataclass(frozen=True, slots=True)
class QoTCandidateSummary:
    osnr: float
    ase: float
    nli: float
    meets_threshold: bool
    osnr_margin: float
    nli_share: float
    worst_link_nli_share: float
    # Inter-core crosstalk (dB, -inf without any) and its distance to the threshold of
    # the format (+inf unless ``ScenarioConfig.xt_constraint`` has one).
    xt_db: float = -math.inf
    xt_margin_db: float = math.inf


@dataclass(frozen=True, slots=True)
class LightpathNoiseBreakdown:
    """Noise-to-signal ratios (linear) of one lightpath, per network element.

    The GSNR is ``-10 log10(total_nsr)`` with
    ``total_nsr = sum(link_ase_nsr) + sum(link_nli_nsr) + coherent_excess_nsr
    + roadm_add_nsr + roadm_express_nsr + roadm_drop_nsr + transceiver_nsr
    + nli_correction_nsr + sum(link_xt_nsr)``. The last term is left out when the
    scenario keeps the crosstalk out of the GSNR (``xt_constraint="threshold"``).

    NLI is clipped at 0 per span: with the default closed-form EGN XCI
    correction (``nli_modulation_correction="egn_xci"``) the corrected NLI of a
    span can in principle be negative, and the clipped remainder is kept in
    ``nli_correction_nsr`` so the sum stays exact. With ``"cfm2"`` or ``"gn"``
    every term is non-negative, the clip never triggers and
    ``nli_correction_nsr`` is 0 up to floating-point rounding, so the per-link
    sums are exact as they stand.

    Attributes:
        link_ids: Links of the route in its canonical direction (from the
            endpoint with the lower node index; see ``QoTEngine``).
        link_ase_nsr: ASE contribution of each link (incoherent sum of spans).
        link_nli_nsr: NLI contribution of each link (incoherent GN/EGN).
        link_sci_nsr, link_xci_nsr: Self-channel (SCI) and cross-channel (XCI)
            parts of the NLI of each link, before the clip:
            ``link_sci_nsr + link_xci_nsr`` equals ``link_nli_nsr`` up to
            rounding whenever no span is clipped. XCI is 0 without interferers.
        coherent_excess_nsr: Extra NLI from coherent accumulation over the path,
            ``(N_spans**epsilon - 1) * sum(raw link NLI)``.
        roadm_add_nsr, roadm_drop_nsr: Add and drop ROADM terms.
        roadm_express_nsr: Sum of the express terms of intermediate nodes.
        transceiver_nsr: Transceiver (back-to-back) term.
        nli_correction_nsr: Negative-NLI remainder (see above), usually 0.
        total_nsr: Path total.
        n_spans: Number of spans of the path.
        link_xt_nsr: Inter-core crosstalk contribution of each link (0 without a
            multi-core fibre).
    """

    link_ids: tuple[int, ...]
    link_ase_nsr: np.ndarray
    link_nli_nsr: np.ndarray
    link_sci_nsr: np.ndarray
    link_xci_nsr: np.ndarray
    coherent_excess_nsr: float
    roadm_add_nsr: float
    roadm_express_nsr: float
    roadm_drop_nsr: float
    transceiver_nsr: float
    nli_correction_nsr: float
    total_nsr: float
    n_spans: int
    link_xt_nsr: np.ndarray

    @property
    def gsnr_db(self) -> float:
        return float(10.0 * math.log10(1.0 / self.total_nsr))

    @property
    def xt_db(self) -> float:
        """Inter-core crosstalk of the path (dB, ``-inf`` without any)."""
        return ratio_to_db(float(np.sum(self.link_xt_nsr)))


@dataclass(slots=True)
class _MetricsSummary:
    osnr: float
    ase: float
    nli: float
    total_nli_share: float
    worst_link_nli_share: float
    # Crosstalk over the signal power: mean, and the value that is compared with the
    # threshold of the format (linear, 0 if it does not apply).
    crosstalk: float = 0.0
    peak_crosstalk: float = 0.0


@dataclass(frozen=True, slots=True)
class _CandidateBatchSummary:
    meets_threshold: np.ndarray
    osnr_margin: np.ndarray
    nli_share: np.ndarray
    worst_link_nli_share: np.ndarray


class QoTEngine:
    """GSNR of lightpaths (closed-form GN/EGN model; see ``docs/physical_layer.md``).

    The physical model is undirected. Lightpaths are bidirectional (spectrum is
    reserved on a link for both directions), and the GSNR of a route is
    computed once, in its canonical direction: from the endpoint with the lower
    node index to the other, which is the direction of the topology's
    k-shortest path records. A route and its reverse therefore get the same
    GSNR, whatever the source of the request. Only the CFM2 correction would
    depend on the direction (through the dispersion accumulated since the
    transmitter); that dependence is deliberately disregarded.

    With a multi-core fibre, ASE and NLI are those of the core a lightpath uses, with the
    lightpaths of that core as interferers, and the crosstalk from the adjacent cores
    (``optical/crosstalk.py``) adds to them. ``service_slot_start`` is an entry of the slot
    axis of a link, so it selects the core too. With core switching it is a slot of the
    common grid, and the core of every link follows from the scenario's rule and the
    runtime state unless ``cores`` is given.
    """

    def __init__(self, config: ScenarioConfig, topology: TopologyModel) -> None:
        self.config = config
        self.topology = topology
        self._include_nli = config.qot_constraint == "ASE+NLI"
        self._include_running_service_interference = (
            bool(config.measure_disruptions)
            if config.nli_include_interferers is None
            else bool(config.nli_include_interferers)
        )
        self._interferer_psd_actual = config.nli_interferer_psd == "actual"
        # Modulation-format correction (see ``ScenarioConfig.nli_modulation_correction``).
        self._cfm2 = config.nli_modulation_correction == "cfm2"
        self._gaussian_signals = config.nli_modulation_correction == "gn"
        self._launch_power = dbm_to_watt(config.launch_power_dbm)
        self._empty_service_ids = np.empty(0, dtype=np.int32)
        self._empty_float_values = np.empty(0, dtype=np.float64)
        self._link_span_lengths_km = tuple(
            np.array([span.length_km for span in link.spans], dtype=np.float64)
            for link in topology.links
        )
        # CFM2: distance from the start of each link to the input of each span,
        # and link lengths, for the dispersion accumulated by every channel.
        self._link_span_start_km = tuple(
            np.concatenate(([0.0], np.cumsum(lengths[:-1]))) for lengths in self._link_span_lengths_km
        )
        self._link_length_km = tuple(float(np.sum(lengths)) for lengths in self._link_span_lengths_km)
        self._slot_center_frequencies = config.frequency_start + config.frequency_slot_bandwidth * (
            np.arange(config.num_spectrum_resources, dtype=np.float64) + 0.5
        )
        # Multi-core fibres. Every span has a fan-in before and a fan-out after the fibre.
        self._num_cores = config.num_cores
        fibre = config.resolved_multicore_fibre
        self._fan_in_out_loss = (
            1.0 if fibre is None else float(10 ** (fibre.fan_in_out_loss_db / 10.0))
        )
        # ``None`` when no lightpath has crosstalk (single-core fibres among others).
        self.crosstalk: CrosstalkModel | None = make_crosstalk_model(config, topology)
        self._xt_as_noise = "noise" in config.xt_constraint
        self._xt_threshold = self.crosstalk is not None and "threshold" in config.xt_constraint
        # Per-link span parameters, indexed by link id. Lists, so that
        # ``set_topology`` can replace the entries of the links that change.
        self._link_span_attenuation_normalized: list[np.ndarray] = []
        self._link_span_noise_figure_normalized: list[np.ndarray] = []
        self._link_span_input_loss: list[np.ndarray] = []
        self._link_span_output_loss: list[np.ndarray] = []
        self._link_span_power_offset_db: list[np.ndarray] = []
        for link in topology.links:
            self._append_link_span_arrays(link.spans)
        self._any_power_offsets = any(offsets.shape[1] > 0 for offsets in self._link_span_power_offset_db)
        # Result of ``_interference_adds_noise`` for the current topology.
        self._xci_is_positive: bool | None = None
        # Incremented by every ``set_topology`` call, so that results cached
        # outside the engine (request analyses) can tell physical layers apart.
        self.topology_version = 0
        self._link_interference_cache: dict[int, _LinkInterferenceCache] = {}
        # Keyed by the link sequence, not ``PathRecord.id``: a path's QoT inputs
        # depend only on its links, and ids are not unique outside the
        # topology's k-shortest paths (sub-paths, external planners).
        self._path_summary_static_cache: dict[tuple[int, ...], _PathSummaryStaticInputs] = {}
        # Keys of the cached routes through each link, so that ``set_topology``
        # evicts only the routes it affects. May hold already-evicted keys.
        self._cached_routes_by_link: list[set[tuple[int, ...]]] = [set() for _ in topology.links]

    def _link_span_arrays(
        self, spans: tuple[Span, ...]
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Attenuation, NF, input/output loss (linear) and gain-ripple power
        offsets of the spans of one link, as the kernel consumes them."""
        fan_in_out = self._fan_in_out_loss
        return (
            np.array([span.attenuation_normalized for span in spans], dtype=np.float64),
            np.array([span.noise_figure_normalized for span in spans], dtype=np.float64),
            np.array([span.input_loss_linear * fan_in_out for span in spans], dtype=np.float64),
            np.array([span.output_loss_linear * fan_in_out for span in spans], dtype=np.float64),
            self._span_power_offsets(spans),
        )

    def _append_link_span_arrays(self, spans: tuple[Span, ...]) -> None:
        attenuation, noise_figure, input_loss, output_loss, power_offset_db = self._link_span_arrays(spans)
        self._link_span_attenuation_normalized.append(attenuation)
        self._link_span_noise_figure_normalized.append(noise_figure)
        self._link_span_input_loss.append(input_loss)
        self._link_span_output_loss.append(output_loss)
        self._link_span_power_offset_db.append(power_offset_db)

    def set_topology(
        self,
        topology: TopologyModel,
        *,
        changed_link_ids: Iterable[int] | None = None,
    ) -> None:
        """Adopt a topology that differs from the current one only in span
        parameters (fibre loss, amplifier NF, lumped losses, gain ripple), e.g.
        one returned by ``TopologyModel.with_span_updates``.

        Only the links in ``changed_link_ids`` (all links when ``None``) are
        re-read, and only the cached routes that use one of them are
        invalidated, so the cost is proportional to the change. The engine
        then computes exactly what a new ``QoTEngine`` built on ``topology``
        would. The per-link interferer cache is kept: it depends only on the
        services and the span lengths.

        Raises:
            ValueError: If the link ids, span counts or span lengths differ
                from the current topology's, or a changed link id is unknown.
        """
        if len(topology.links) != len(self.topology.links):
            raise ValueError(
                f"topology has {len(topology.links)} links, expected {len(self.topology.links)}"
            )
        for link, current, lengths in zip(topology.links, self.topology.links, self._link_span_lengths_km):
            if link is current:  # shared by ``with_span_updates``
                continue
            if link.id != current.id:
                raise ValueError(f"link id {link.id} does not match the current topology ({current.id})")
            if len(link.spans) != lengths.shape[0] or any(
                span.length_km != length for span, length in zip(link.spans, lengths.tolist())
            ):
                raise ValueError(f"link {link.id} has different span lengths than the current topology")
        if changed_link_ids is None:
            changed = set(range(len(topology.links)))
        else:
            changed = {int(link_id) for link_id in changed_link_ids}
            for link_id in changed:
                if not 0 <= link_id < len(topology.links):
                    raise ValueError(f"unknown link id {link_id}")

        self.topology = topology
        self.topology_version += 1
        if not changed:
            return
        self._xci_is_positive = None
        for link_id in changed:
            (
                self._link_span_attenuation_normalized[link_id],
                self._link_span_noise_figure_normalized[link_id],
                self._link_span_input_loss[link_id],
                self._link_span_output_loss[link_id],
                self._link_span_power_offset_db[link_id],
            ) = self._link_span_arrays(topology.links[link_id].spans)
        any_power_offsets = any(offsets.shape[1] > 0 for offsets in self._link_span_power_offset_db)
        # Toggling the gain-ripple offsets changes the layout of every route.
        if any_power_offsets != self._any_power_offsets or len(changed) == len(topology.links):
            self._any_power_offsets = any_power_offsets
            self._path_summary_static_cache.clear()
            for routes in self._cached_routes_by_link:
                routes.clear()
            return
        cache = self._path_summary_static_cache
        for link_id in changed:
            routes = self._cached_routes_by_link[link_id]
            for key in routes:
                cache.pop(key, None)
            routes.clear()

    def _span_power_offsets(self, spans: tuple[Span, ...]) -> np.ndarray:
        """Channel-power offset (dB) at each span input due to EDFA gain ripple.

        The power of a channel entering span ``s`` deviates from its launch
        power by the accumulated ripple of the amplifiers of spans ``0..s-1`` of
        the same link; per-channel power equalisation at the ROADM resets the
        deviation at every link boundary [Mahajan_2020_ModelingEDFAGain]. Returns a
        ``(n_spans, n_slots)`` array, or ``(n_spans, 0)`` when every amplifier
        of the link has a flat gain (so the kernel skips the lookup).
        """
        if all(span.gain_ripple is None for span in spans):
            return np.zeros((len(spans), 0), dtype=np.float64)
        offsets = np.zeros((len(spans), self._slot_center_frequencies.shape[0]), dtype=np.float64)
        for index, span in enumerate(spans[:-1]):
            ripple = (
                span.gain_ripple.at(self._slot_center_frequencies)
                if span.gain_ripple is not None
                else 0.0
            )
            offsets[index + 1] = offsets[index] + ripple
        return offsets

    def _path_terms(self, path: PathRecord) -> tuple[float, float, float, float, float]:
        """Path constants: (nli_scale, add, express-total, drop, transceiver) NSR."""
        return self._path_summary_static_inputs(path).terms

    def _compute_path_terms(self, link_ids: tuple[int, ...]) -> tuple[float, float, float, float, float]:
        """Path constants: (nli_scale, add, express-total, drop, transceiver) NSR.

        ``nli_scale = N_spans**epsilon`` models coherent NLI accumulation, since
        the NLI of ``N`` identical spans grows as ``N**(1+epsilon)`` instead of
        ``N`` [Poggiolini_2012_GNModelNonLinear]. Node terms are constant-OSNR
        contributions, as GNPy's ROADM ``add_drop_osnr`` and transceiver
        ``tx_osnr`` [Curri_2022_GNPyModelPhysical]; a path of ``n`` links has
        ``n - 1`` express nodes.
        """
        config = self.config
        n_spans = sum(int(self._link_span_lengths_km[link_id].shape[0]) for link_id in link_ids)
        nli_scale = float(n_spans**config.nli_coherence_epsilon) if n_spans > 0 else 1.0
        n_express = max(len(link_ids) - 1, 0)
        return (
            nli_scale,
            _osnr_db_to_nsr(config.roadm_add_osnr_db),
            n_express * _osnr_db_to_nsr(config.roadm_express_osnr_db),
            _osnr_db_to_nsr(config.roadm_drop_osnr_db),
            _osnr_db_to_nsr(config.transceiver_osnr_db),
        )

    def _cut_phi(self, modulation: Modulation | None) -> float:
        """``Phi`` of the channel under test, used only by CFM2 (0 otherwise)."""
        if not self._cfm2:
            return 0.0
        if modulation is None:
            raise ValueError("the CFM2 modulation-format correction needs the lightpath's modulation")
        return _modulation_phi(modulation)

    @staticmethod
    def _canonical_link_ids(path: PathRecord) -> tuple[int, ...]:
        """Links of ``path`` in its canonical direction (lower-index endpoint
        first). The topology's path records already are canonical."""
        node_indices = path.node_indices
        if len(node_indices) > 1 and node_indices[0] > node_indices[-1]:
            return tuple(reversed(path.link_ids))
        return path.link_ids

    def _link_start_km(self, path: PathRecord, link_id: int) -> float:
        """Distance (km) from the start of the route, in its canonical
        direction, to the start of ``link_id`` (CFM2 accumulated dispersion)."""
        starts = self._path_summary_static_inputs(path).link_start_km
        assert starts is not None  # CFM2 only
        return starts[link_id]

    def noise_breakdown(
        self,
        state: RuntimeState,
        *,
        path: PathRecord | None = None,
        service_id: int,
        center_frequency: float,
        bandwidth: float,
        launch_power: float,
        modulation: Modulation | None = None,
        link_ids: Sequence[int] | None = None,
        cores: int | Sequence[int] | None = None,
    ) -> LightpathNoiseBreakdown:
        """Per-element noise breakdown of a channel on a path (Cython kernel).

        The route is either ``path`` or, for an arbitrary route that is not one
        of the topology's k-shortest paths, ``link_ids``: its links in order
        (either direction; the engine is undirected, so the result is the same
        for a route and its reverse, and the per-link arrays follow the
        canonical direction). ``modulation`` is the channel's format; it is required only by the CFM2
        modulation-format correction. With multi-core fibres, ``cores`` is the core of the
        channel (or of the channel on each link, in the order of the route), and the
        channel must lie on the slot grid.
        """
        if (path is None) == (link_ids is None):
            raise ValueError("pass exactly one of path and link_ids")
        if path is None:
            assert link_ids is not None
            path = self.topology.path_from_link_ids(link_ids)
        link_xt = np.zeros(len(path.link_ids), dtype=np.float64)
        if self._num_cores == 1:
            prepared = self._prepare_candidate_summary_inputs(state, path)
        else:
            placement = self._channel_placement(path, center_frequency, bandwidth, cores)
            prepared = self._prepare_core_path_inputs(state, path, placement.cores)
            if self.crosstalk is not None:
                hops = zip(
                    self._canonical_link_ids(path), self._canonical_cores(path, placement.cores)
                )
                for index, hop in enumerate(hops):
                    link_xt[index] = self.crosstalk.mean(
                        state,
                        hop[:1],
                        hop[1:],
                        [placement.slot_start],
                        placement.num_slots,
                        launch_power,
                    )[0]
        assert isinstance(prepared, _PreparedCandidateSummaryInputs)
        extra_nsr = prepared.extra_nsr
        if self._xt_as_noise and self.crosstalk is not None:
            extra_nsr += float(np.sum(link_xt))
        nli_scale, add, express, drop, transceiver = self._path_terms(path)
        link_gsnr, link_ase, link_nli, total, _, _, _, link_sci, link_xci = path_noise(
            prepared.span_offsets,
            prepared.span_lengths,
            prepared.span_attenuation,
            prepared.span_noise_figure,
            prepared.span_input_loss,
            prepared.span_output_loss,
            prepared.span_power_offset_db,
            prepared.running_offsets,
            prepared.running_service_ids,
            prepared.running_center_frequencies,
            prepared.running_bandwidths,
            prepared.running_phi_modulation,
            prepared.running_launch_powers,
            current_service_id=service_id,
            center_frequency=center_frequency,
            bandwidth=bandwidth,
            launch_power=launch_power,
            include_nli=self._include_nli,
            frequency_start=self.config.frequency_start,
            frequency_slot_bandwidth=self.config.frequency_slot_bandwidth,
            interferer_psd_actual=self._interferer_psd_actual,
            nli_scale=nli_scale,
            extra_nsr=extra_nsr,
            cfm2=self._cfm2,
            cut_phi=self._cut_phi(modulation),
            running_rho=prepared.running_rho,
            split_nli=True,
        )
        raw_nli_total = float(np.sum(link_gsnr - link_ase))
        return LightpathNoiseBreakdown(
            link_ids=self._path_summary_static_inputs(path).link_ids,
            link_ase_nsr=link_ase,
            link_nli_nsr=link_nli,
            link_sci_nsr=link_sci,
            link_xci_nsr=link_xci,
            coherent_excess_nsr=(nli_scale - 1.0) * raw_nli_total,
            roadm_add_nsr=add,
            roadm_express_nsr=express,
            roadm_drop_nsr=drop,
            transceiver_nsr=transceiver,
            nli_correction_nsr=raw_nli_total - float(np.sum(link_nli)),
            total_nsr=float(total),
            n_spans=int(prepared.span_lengths.shape[0]),
            link_xt_nsr=link_xt,
        )

    def service_noise_breakdown(self, state: RuntimeState, service_id: int) -> LightpathNoiseBreakdown:
        """Noise breakdown of an established service in the current state."""
        service = state.active_services_by_id[service_id]
        return self.noise_breakdown(
            state,
            path=service.path,
            service_id=service.service_id,
            center_frequency=service.center_frequency,
            bandwidth=service.bandwidth,
            launch_power=service.launch_power if service.launch_power > 0.0 else self._launch_power,
            modulation=service.modulation,
            cores=service.cores,
        )

    # -- multi-core fibres ------------------------------------------------

    def _placement(
        self,
        state: RuntimeState,
        path: PathRecord,
        service_slot_start: int,
        service_num_slots: int,
        cores: tuple[int, ...] | None = None,
    ) -> _Placement | None:
        """Cores and slots of a lightpath (``None`` with single-core fibres)."""
        if self._num_cores == 1:
            return None
        core, slot_start = self.config.core_and_slot(service_slot_start)
        if self.config.core_switching is None:
            cores = (core,) * len(path.link_ids)
        elif cores is None:
            cores = core_path_at(state, path, service_slot_start, service_num_slots)
        return _Placement(cores, slot_start, service_num_slots)

    def _channel_placement(
        self,
        path: PathRecord,
        center_frequency: float,
        bandwidth: float,
        cores: int | Sequence[int] | None,
    ) -> _Placement:
        """:class:`_Placement` of a channel given by its frequency."""
        if cores is None:
            raise ValueError("with multi-core fibres, pass the core(s) of the channel")
        if isinstance(cores, (int, np.integer)):
            cores = (int(cores),) * len(path.link_ids)
        core_path = tuple(cores)
        if len(core_path) != len(path.link_ids):
            raise ValueError("cores must hold one core per link of the route")
        slot = self.config.frequency_slot_bandwidth
        width = bandwidth / slot
        start = (center_frequency - self.config.frequency_start) / slot - 0.5 * width
        if abs(width - round(width)) > 1e-6 or abs(start - round(start)) > 1e-6:
            raise ValueError("the multi-core model needs a channel that lies on the slot grid")
        return _Placement(core_path, round(start), round(width))

    @staticmethod
    def _canonical_cores(path: PathRecord, cores: tuple[int, ...]) -> tuple[int, ...]:
        """``cores`` in the canonical direction of the route (see ``_canonical_link_ids``)."""
        node_indices = path.node_indices
        if len(node_indices) > 1 and node_indices[0] > node_indices[-1]:
            return tuple(reversed(cores))
        return cores

    def _crosstalk_at(
        self,
        state: RuntimeState,
        path: PathRecord,
        cores: tuple[int, ...],
        starts: np.ndarray | Sequence[int],
        num_slots: int,
        launch_power: float,
    ) -> tuple[np.ndarray, np.ndarray | None]:
        """Mean crosstalk (linear) of a lightpath at each start slot of the grid of a core
        and, if the scenario compares it with a threshold, the value to compare."""
        assert self.crosstalk is not None
        link_ids = self._canonical_link_ids(path)
        canonical_cores = self._canonical_cores(path, cores)
        mean = self.crosstalk.mean(
            state, link_ids, canonical_cores, starts, num_slots, launch_power
        )
        peak = None
        if self._xt_threshold:
            peak = self.crosstalk.peak(state, link_ids, canonical_cores, starts, num_slots)
        return mean, peak

    def candidate_xt_db(self, state: RuntimeState, candidate: QoTRequest) -> float:
        """Inter-core crosstalk (dB) of a candidate lightpath in the current state, also
        when the scenario does not evaluate the GSNR (``-inf`` without crosstalk)."""
        placement = self._placement(
            state,
            candidate.path,
            candidate.service_slot_start,
            candidate.service_num_slots,
            candidate.cores,
        )
        if self.crosstalk is None or placement is None:
            return -math.inf
        mean, _ = self._crosstalk_at(
            state,
            candidate.path,
            placement.cores,
            [placement.slot_start],
            placement.num_slots,
            candidate.launch_power,
        )
        return ratio_to_db(float(mean[0]))

    def crosstalk_at_starts(
        self,
        state: RuntimeState,
        *,
        path: PathRecord,
        service_num_slots: int,
        candidate_starts: np.ndarray,
        launch_power: float,
    ) -> np.ndarray:
        """Mean inter-core crosstalk (linear, 0 without any) of a lightpath of the given
        launch power (W) at each start slot."""
        starts = np.asarray(candidate_starts, dtype=np.int32)
        result = np.zeros(starts.shape[0], dtype=np.float64)
        if self.crosstalk is not None:
            for cores, positions, slots in self._split_by_cores(
                state, path, starts, service_num_slots
            ):
                result[positions] = self.crosstalk.mean(
                    state,
                    self._canonical_link_ids(path),
                    self._canonical_cores(path, cores),
                    slots,
                    service_num_slots,
                    launch_power,
                )
        return result

    def meets_xt_threshold(
        self,
        state: RuntimeState,
        *,
        path: PathRecord,
        modulation: Modulation,
        service_num_slots: int,
        candidate_starts: np.ndarray,
    ) -> np.ndarray:
        """Whether the crosstalk of a lightpath stays within ``Modulation.inband_xt`` at
        each start slot. Always true unless ``ScenarioConfig.xt_constraint`` has a
        threshold."""
        starts = np.asarray(candidate_starts, dtype=np.int32)
        feasible = np.ones(starts.shape[0], dtype=np.bool_)
        if not self._xt_threshold:
            return feasible
        assert self.crosstalk is not None
        limit = _xt_limit(modulation)
        link_ids = self._canonical_link_ids(path)
        for cores, positions, slots in self._split_by_cores(state, path, starts, service_num_slots):
            peak = self.crosstalk.peak(
                state, link_ids, self._canonical_cores(path, cores), slots, service_num_slots
            )
            feasible[positions] = peak <= limit
        return feasible

    def _split_by_cores(
        self, state: RuntimeState, path: PathRecord, starts: np.ndarray, num_slots: int
    ) -> Iterator[tuple[tuple[int, ...], np.ndarray, np.ndarray]]:
        """Start slots grouped by the core path of a lightpath there: the core path, the
        positions of the group in ``starts`` and its slots on the grid of a core."""
        slots_per_core = self.config.num_spectrum_resources
        if self.config.core_switching is None:
            cores_at = starts // slots_per_core
            for core in np.unique(cores_at).tolist():
                positions = np.flatnonzero(cores_at == core)
                yield (
                    (core,) * len(path.link_ids),
                    positions,
                    starts[positions] - core * slots_per_core,
                )
            return
        core_paths, group = np.unique(
            core_paths_at(state, path, starts, num_slots), axis=0, return_inverse=True
        )
        for index, core_path in enumerate(core_paths.tolist()):
            positions = np.flatnonzero(group.reshape(-1) == index)
            yield tuple(core_path), positions, starts[positions]

    def launch_power_for(self, request: ServiceRequest) -> float:
        """Launch power (W) of a request: its own value, else the scenario default."""
        if request.launch_power_dbm is None:
            return self._launch_power
        return dbm_to_watt(request.launch_power_dbm)

    def build_candidate(
        self,
        request: ServiceRequest,
        path: PathRecord,
        modulation: Modulation,
        service_slot_start: int,
        service_num_slots: int,
        cores: tuple[int, ...] | None = None,
    ) -> QoTRequest:
        """A candidate lightpath with its frequency, bandwidth and launch power. ``cores``
        fixes the core of every link with core switching (see the class docstring)."""
        bandwidth = self.config.frequency_slot_bandwidth * service_num_slots
        center_frequency = self._center_frequency(service_slot_start, service_num_slots)
        return QoTRequest(
            request=request,
            path=path,
            modulation=modulation,
            service_slot_start=service_slot_start,
            service_num_slots=service_num_slots,
            center_frequency=center_frequency,
            bandwidth=bandwidth,
            launch_power=self.launch_power_for(request),
            cores=cores,
        )

    def _center_frequency(self, service_slot_start: int, service_num_slots: int) -> float:
        """Centre frequency (Hz) of a lightpath. All the cores have the same grid."""
        slot_start = service_slot_start
        if self._num_cores > 1:
            _, slot_start = self.config.core_and_slot(service_slot_start)
        return (
            self.config.frequency_start
            + self.config.frequency_slot_bandwidth * slot_start
            + self.config.frequency_slot_bandwidth * (service_num_slots / 2.0)
        )

    def _candidate_metrics(self, state: RuntimeState, candidate: QoTRequest) -> _MetricsSummary:
        return self._calculate_metrics(
            path=candidate.path,
            service_id=candidate.service_id,
            center_frequency=candidate.center_frequency,
            bandwidth=candidate.bandwidth,
            launch_power=candidate.launch_power,
            state=state,
            modulation=candidate.modulation,
            placement=None
            if self._num_cores == 1
            else self._placement(
                state,
                candidate.path,
                candidate.service_slot_start,
                candidate.service_num_slots,
                candidate.cores,
            ),
        )

    def _xt_margin_db(self, modulation: Modulation, metrics: _MetricsSummary) -> float:
        """Distance (dB) of the crosstalk to the threshold of the format, if any. It is
        negative exactly when the crosstalk is above the threshold."""
        if not self._xt_threshold:
            return math.inf
        return -ratio_to_db(metrics.peak_crosstalk / _xt_limit(modulation))

    def _candidate_summary(
        self, modulation: Modulation, metrics: _MetricsSummary
    ) -> QoTCandidateSummary:
        threshold = modulation.minimum_osnr + self.config.margin
        xt_margin_db = self._xt_margin_db(modulation, metrics)
        return QoTCandidateSummary(
            osnr=metrics.osnr,
            ase=metrics.ase,
            nli=metrics.nli,
            meets_threshold=metrics.osnr >= threshold and xt_margin_db >= 0.0,
            osnr_margin=metrics.osnr - threshold,
            nli_share=metrics.total_nli_share,
            worst_link_nli_share=metrics.worst_link_nli_share,
            xt_db=ratio_to_db(metrics.crosstalk),
            xt_margin_db=xt_margin_db,
        )

    def evaluate_candidate(self, state: RuntimeState, candidate: QoTRequest) -> QoTResult:
        metrics = self._candidate_metrics(state, candidate)
        return QoTResult(
            osnr=metrics.osnr,
            ase=metrics.ase,
            nli=metrics.nli,
            meets_threshold=self._meets_threshold(
                candidate.path, candidate.modulation, metrics.osnr
            )
            and self._xt_margin_db(candidate.modulation, metrics) >= 0.0,
            xt_db=ratio_to_db(metrics.crosstalk),
        )

    def summarize_candidate(
        self, state: RuntimeState, candidate: QoTRequest
    ) -> QoTCandidateSummary:
        return self._candidate_summary(
            candidate.modulation, self._candidate_metrics(state, candidate)
        )

    def summarize_candidate_at(
        self,
        *,
        state: RuntimeState,
        service_id: int,
        path: PathRecord,
        modulation: Modulation,
        service_slot_start: int,
        service_num_slots: int,
        launch_power: float | None = None,
    ) -> QoTCandidateSummary:
        metrics = self._calculate_metrics(
            path=path,
            service_id=service_id,
            center_frequency=self._center_frequency(service_slot_start, service_num_slots),
            bandwidth=self.config.frequency_slot_bandwidth * service_num_slots,
            launch_power=self._launch_power if launch_power is None else launch_power,
            state=state,
            modulation=modulation,
            placement=self._placement(state, path, service_slot_start, service_num_slots),
        )
        return self._candidate_summary(modulation, metrics)

    def summarize_candidates_at(
        self,
        *,
        state: RuntimeState,
        service_id: int,
        path: PathRecord,
        candidates: Sequence[tuple[Modulation, int, int]],
        launch_power: float | None = None,
    ) -> list[QoTCandidateSummary]:
        """``summarize_candidate_at`` for several candidates of one route.

        ``candidates`` holds ``(modulation, service_slot_start,
        service_num_slots)`` tuples. The route's interferers are prepared once
        for all of them, and each result is bit-identical to the
        corresponding ``summarize_candidate_at`` call.
        """
        prepared = self._prepare_candidate_summary_inputs(state, path)
        power = self._launch_power if launch_power is None else launch_power
        summaries: list[QoTCandidateSummary] = []
        for modulation, service_slot_start, service_num_slots in candidates:
            metrics = self._metrics_from_prepared(
                prepared,
                service_id=service_id,
                center_frequency=self._center_frequency(service_slot_start, service_num_slots),
                bandwidth=self.config.frequency_slot_bandwidth * service_num_slots,
                launch_power=power,
                modulation=modulation,
                placement=self._placement(state, path, service_slot_start, service_num_slots),
            )
            summaries.append(self._candidate_summary(modulation, metrics))
        return summaries

    def summarize_candidate_starts(
        self,
        *,
        state: RuntimeState,
        service_id: int,
        path: PathRecord,
        modulation: Modulation,
        service_num_slots: int,
        candidate_starts: np.ndarray | list[int] | tuple[int, ...],
        launch_power: float | None = None,
    ) -> _CandidateBatchSummary:
        prepared_inputs = self._prepare_candidate_summary_inputs(state, path)
        return self._summarize_candidate_starts_prepared(
            prepared_inputs=prepared_inputs,
            service_id=service_id,
            service_num_slots=service_num_slots,
            candidate_starts=candidate_starts,
            threshold=modulation.minimum_osnr + self.config.margin,
            launch_power=launch_power,
            path=path,
            modulation=modulation,
        )

    def first_feasible_start(
        self,
        *,
        state: RuntimeState,
        service_id: int,
        path: PathRecord,
        modulation: Modulation,
        service_num_slots: int,
        candidate_starts: np.ndarray | Sequence[int],
        launch_power: float | None = None,
        extra_margin_db: float = 0.0,
    ) -> int | None:
        """First of ``candidate_starts``, in the given order, that meets the QoT constraint
        of the scenario with ``modulation``, or ``None``.

        The candidates are evaluated in batches of growing size and the evaluation stops
        at the first feasible one, so a first-fit policy that calls it does not pay for the
        QoT of every start slot. A format that the route could not carry in an empty
        network is discarded after the first batch. ``launch_power`` is the power (W) of
        the request, as in :meth:`summarize_candidate_at`. ``extra_margin_db`` is a GSNR
        margin on top of that of the scenario.
        """
        starts = np.asarray(candidate_starts, dtype=np.int32)
        reach_only = self.config.qot_constraint == "DIST"
        if starts.shape[0] == 0 or (reach_only and path.length_km > modulation.maximum_length):
            return None
        prepared = None if reach_only else self._prepare_candidate_summary_inputs(state, path)
        begin, size = 0, _FIRST_BATCH_SIZE
        while begin < starts.shape[0]:
            batch = starts[begin : begin + size]
            if prepared is None:
                feasible = self.meets_xt_threshold(
                    state,
                    path=path,
                    modulation=modulation,
                    service_num_slots=service_num_slots,
                    candidate_starts=batch,
                )
            else:
                feasible = self._summarize_candidate_starts_prepared(
                    prepared_inputs=prepared,
                    service_id=service_id,
                    service_num_slots=service_num_slots,
                    candidate_starts=batch,
                    threshold=modulation.minimum_osnr + self.config.margin + extra_margin_db,
                    launch_power=launch_power,
                    path=path,
                    modulation=modulation,
                ).meets_threshold
            if feasible.any():
                return int(batch[int(np.argmax(feasible))])
            if (
                begin == 0
                and prepared is not None
                and self._interference_adds_noise()
                and not self.feasible_in_empty_network(
                    path=path,
                    modulation=modulation,
                    service_num_slots=service_num_slots,
                    launch_power=launch_power,
                )
            ):
                return None
            begin += size
            size *= 2
        return None

    def feasible_in_empty_network(
        self,
        *,
        path: PathRecord,
        modulation: Modulation,
        service_num_slots: int,
        launch_power: float | None = None,
    ) -> bool:
        """Whether a lightpath could be established somewhere on the grid without any other
        lightpath, and hence without crosstalk, in the network."""
        if self.config.qot_constraint == "DIST":
            return path.length_km <= modulation.maximum_length
        static_inputs = self._path_summary_static_inputs(path)
        last_start = self.config.num_spectrum_resources - service_num_slots
        # Without gain ripple only the ASE depends on the slot, and it grows with the
        # frequency, so the first slot is the best one.
        starts = np.arange(last_start + 1 if self._any_power_offsets else 1, dtype=np.int32)
        return bool(
            self._run_batch_kernel(
                self._without_interferers(static_inputs),
                service_id=-1,
                service_num_slots=service_num_slots,
                starts=starts,
                threshold=modulation.minimum_osnr + self.config.margin,
                launch_power=launch_power,
                modulation=modulation,
            ).meets_threshold.any()
        )

    def _interference_adds_noise(self) -> bool:
        """Whether no interferer can lower the noise of a channel, i.e. its XCI term is
        non-negative for every width and spacing on the grid.

        It always is with ``"cfm2"`` and ``"gn"``. The default ``"egn_xci"`` correction
        subtracts ``Phi (B / |df|) (5/3) L_eff / L_s`` from the term, which can exceed it
        for spans much shorter than the usual ones.
        """
        if not self._include_running_service_interference or not self._include_nli:
            return True
        if self.config.nli_modulation_correction != "egn_xci":
            return True
        if self._xci_is_positive is None:
            attenuation = np.concatenate(self._link_span_attenuation_normalized)
            length = np.concatenate(self._link_span_lengths_km) * 1e3
            effective_length = (1.0 - np.exp(-2.0 * attenuation * length)) / (2.0 * attenuation)
            correction = 5.0 / 3.0 * float(np.max(effective_length / length))
            # The term grows with the asymptotic effective length 1 / (2 alpha), so the
            # span with the highest loss is the worst case. Phi is at most 1.
            scale = math.pi**2 * ABS_BETA2_PS2_PER_KM * 1e-27 / (2.0 * float(np.max(attenuation)))
            slot = self.config.frequency_slot_bandwidth
            width = slot * np.arange(1, self.config.num_spectrum_resources + 1)[:, None]
            # Closest spacing: a channel of one slot next to the interferer.
            spacing = 0.5 * (width + slot) + 0.5 * slot * np.arange(
                2 * self.config.num_spectrum_resources
            )
            term = np.arcsinh(scale * width * (spacing + 0.5 * width)) - np.arcsinh(
                scale * width * (spacing - 0.5 * width)
            )
            self._xci_is_positive = bool(np.all(term >= correction * width / spacing))
        return self._xci_is_positive

    def _without_interferers(
        self, static_inputs: _PathSummaryStaticInputs
    ) -> _PreparedCandidateSummaryInputs:
        return _PreparedCandidateSummaryInputs(
            nli_scale=static_inputs.terms[0],
            extra_nsr=static_inputs.extra_nsr,
            span_offsets=static_inputs.span_offsets,
            span_lengths=static_inputs.span_lengths,
            span_attenuation=static_inputs.span_attenuation,
            span_noise_figure=static_inputs.span_noise_figure,
            span_input_loss=static_inputs.span_input_loss,
            span_output_loss=static_inputs.span_output_loss,
            span_power_offset_db=static_inputs.span_power_offset_db,
            running_offsets=static_inputs.no_running_offsets,
            running_service_ids=self._empty_service_ids,
            running_center_frequencies=self._empty_float_values,
            running_bandwidths=self._empty_float_values,
            running_phi_modulation=self._empty_float_values,
            running_launch_powers=self._empty_float_values,
            running_rho=self._empty_float_values,
        )

    def _prepare_candidate_summary_inputs(
        self,
        state: RuntimeState,
        path: PathRecord,
    ) -> _PreparedCandidateSummaryInputs | _PreparedCores:
        """Inputs of a route in the current state, prepared once for all its candidates."""
        if self._num_cores > 1:
            return _PreparedCores(self, state, path)
        static_inputs = self._path_summary_static_inputs(path)
        if not self._include_running_service_interference:
            return self._without_interferers(static_inputs)
        return self._with_interferers(
            static_inputs,
            [
                self._link_running_service_arrays(state, link_id)
                for link_id in static_inputs.link_ids
            ],
        )

    def _prepare_core_path_inputs(
        self, state: RuntimeState, path: PathRecord, cores: tuple[int, ...]
    ) -> _PreparedCandidateSummaryInputs:
        """Kernel inputs of a route that uses core ``cores[k]`` of ``path.link_ids[k]``."""
        static_inputs = self._path_summary_static_inputs(path)
        if not self._include_running_service_interference:
            return self._without_interferers(static_inputs)
        return self._with_interferers(
            static_inputs,
            [
                self._link_running_service_arrays(state, link_id, core)
                for link_id, core in zip(static_inputs.link_ids, self._canonical_cores(path, cores))
            ],
        )

    def _with_interferers(
        self,
        static_inputs: _PathSummaryStaticInputs,
        running_descriptors: list[_LinkInterferenceCache],
    ) -> _PreparedCandidateSummaryInputs:
        """Kernel inputs of a route with the interferers of each of its links."""
        running_offsets = np.zeros(len(running_descriptors) + 1, dtype=np.int32)
        total_running = 0
        for link_index, descriptor in enumerate(running_descriptors, start=1):
            total_running += int(descriptor.service_ids.shape[0])
            running_offsets[link_index] = total_running

        running_service_ids = np.empty(total_running, dtype=np.int32)
        running_center_frequencies = np.empty(total_running, dtype=np.float64)
        running_bandwidths = np.empty(total_running, dtype=np.float64)
        running_phi_modulation = np.empty(total_running, dtype=np.float64)
        running_launch_powers = np.empty(total_running, dtype=np.float64)
        running_rho = (
            np.concatenate([descriptor.rho for descriptor in running_descriptors])
            if self._cfm2
            else self._empty_float_values
        )

        cursor = 0
        for descriptor in running_descriptors:
            count = int(descriptor.service_ids.shape[0])
            if count == 0:
                continue
            next_cursor = cursor + count
            running_service_ids[cursor:next_cursor] = descriptor.service_ids
            running_center_frequencies[cursor:next_cursor] = descriptor.center_frequencies
            running_bandwidths[cursor:next_cursor] = descriptor.bandwidths
            running_phi_modulation[cursor:next_cursor] = descriptor.phi_modulation
            running_launch_powers[cursor:next_cursor] = descriptor.launch_powers
            cursor = next_cursor

        return _PreparedCandidateSummaryInputs(
            nli_scale=static_inputs.terms[0],
            extra_nsr=static_inputs.extra_nsr,
            span_offsets=static_inputs.span_offsets,
            span_lengths=static_inputs.span_lengths,
            span_attenuation=static_inputs.span_attenuation,
            span_noise_figure=static_inputs.span_noise_figure,
            span_input_loss=static_inputs.span_input_loss,
            span_output_loss=static_inputs.span_output_loss,
            span_power_offset_db=static_inputs.span_power_offset_db,
            running_offsets=running_offsets,
            running_service_ids=running_service_ids,
            running_center_frequencies=running_center_frequencies,
            running_bandwidths=running_bandwidths,
            running_phi_modulation=running_phi_modulation,
            running_launch_powers=running_launch_powers,
            running_rho=running_rho,
        )

    def _summarize_candidate_starts_prepared(
        self,
        *,
        prepared_inputs: _PreparedCandidateSummaryInputs | _PreparedCores,
        service_id: int,
        service_num_slots: int,
        candidate_starts: np.ndarray | list[int] | tuple[int, ...],
        threshold: float,
        launch_power: float | None = None,
        path: PathRecord | None = None,
        modulation: Modulation | None = None,
    ) -> _CandidateBatchSummary:
        starts = np.asarray(candidate_starts, dtype=np.int32)
        if starts.ndim != 1:
            raise ValueError("candidate_starts must be 1D")
        if starts.size == 0:
            empty_bool = np.zeros(0, dtype=np.bool_)
            empty_float = np.zeros(0, dtype=np.float32)
            return _CandidateBatchSummary(
                meets_threshold=empty_bool,
                osnr_margin=empty_float,
                nli_share=empty_float.copy(),
                worst_link_nli_share=empty_float.copy(),
            )
        if isinstance(prepared_inputs, _PreparedCores):
            return self._summarize_multicore_starts(
                prepared_inputs,
                service_id=service_id,
                service_num_slots=service_num_slots,
                starts=starts,
                threshold=threshold,
                launch_power=self._launch_power if launch_power is None else launch_power,
                modulation=modulation,
            )
        return self._run_batch_kernel(
            prepared_inputs,
            service_id=service_id,
            service_num_slots=service_num_slots,
            starts=starts,
            threshold=threshold,
            launch_power=launch_power,
            modulation=modulation,
            path_terms=path is not None,
        )

    def _summarize_multicore_starts(
        self,
        prepared: _PreparedCores,
        *,
        service_id: int,
        service_num_slots: int,
        starts: np.ndarray,
        threshold: float,
        launch_power: float,
        modulation: Modulation | None,
    ) -> _CandidateBatchSummary:
        """Batch evaluation with multi-core fibres: one kernel call per core path, with
        the crosstalk of every candidate as an additional noise term."""
        count = starts.shape[0]
        result = _CandidateBatchSummary(
            meets_threshold=np.zeros(count, dtype=np.bool_),
            osnr_margin=np.zeros(count, dtype=np.float64),
            nli_share=np.zeros(count, dtype=np.float64),
            worst_link_nli_share=np.zeros(count, dtype=np.float64),
        )
        for cores, positions, slots in self._split_by_cores(
            prepared.state, prepared.path, starts, service_num_slots
        ):
            mean = peak = None
            if self.crosstalk is not None:
                mean, peak = self._crosstalk_at(
                    prepared.state, prepared.path, cores, slots, service_num_slots, launch_power
                )
            batch = self._run_batch_kernel(
                prepared.on(cores),
                service_id=service_id,
                service_num_slots=service_num_slots,
                starts=slots.astype(np.int32, copy=False),
                threshold=threshold,
                launch_power=launch_power,
                modulation=modulation,
                candidate_nsr=mean if self._xt_as_noise else None,
            )
            feasible = batch.meets_threshold
            if peak is not None:
                if modulation is None:
                    raise ValueError(
                        "the crosstalk threshold needs the modulation of the lightpath"
                    )
                feasible = feasible & (peak <= _xt_limit(modulation))
            result.meets_threshold[positions] = feasible
            result.osnr_margin[positions] = batch.osnr_margin
            result.nli_share[positions] = batch.nli_share
            result.worst_link_nli_share[positions] = batch.worst_link_nli_share
        return result

    def _run_batch_kernel(
        self,
        prepared_inputs: _PreparedCandidateSummaryInputs,
        *,
        service_id: int,
        service_num_slots: int,
        starts: np.ndarray,
        threshold: float,
        launch_power: float | None,
        modulation: Modulation | None,
        path_terms: bool = True,
        candidate_nsr: np.ndarray | None = None,
        frequency_offset: float = 0.0,
    ) -> _CandidateBatchSummary:
        """Kernel call for start slots of one grid. ``candidate_nsr`` is an additional NSR
        of every candidate; ``path_terms=False`` leaves out the node terms and the
        coherent accumulation; ``frequency_offset`` (Hz) shifts all the candidates."""
        nli_scale, extra_nsr = (
            (prepared_inputs.nli_scale, prepared_inputs.extra_nsr) if path_terms else (1.0, 0.0)
        )
        # The per-candidate term is passed only when there is one, so that scenarios
        # without crosstalk make exactly the kernel call they made before it existed
        # (and keep working with a compiled kernel that has not been rebuilt yet).
        crosstalk: dict[str, np.ndarray] = {} if candidate_nsr is None else {"candidate_nsr": candidate_nsr}
        meets_threshold, osnr_margin, nli_share, worst_link_nli_share = summarize_candidate_starts(
            prepared_inputs.span_offsets,
            prepared_inputs.span_lengths,
            prepared_inputs.span_attenuation,
            prepared_inputs.span_noise_figure,
            prepared_inputs.running_offsets,
            prepared_inputs.running_service_ids,
            prepared_inputs.running_center_frequencies,
            prepared_inputs.running_bandwidths,
            prepared_inputs.running_phi_modulation,
            starts,
            current_service_id=service_id,
            frequency_start=self.config.frequency_start + frequency_offset,
            frequency_slot_bandwidth=self.config.frequency_slot_bandwidth,
            service_num_slots=service_num_slots,
            launch_power=self._launch_power if launch_power is None else launch_power,
            threshold=threshold,
            include_nli=self._include_nli,
            span_input_loss=prepared_inputs.span_input_loss,
            span_output_loss=prepared_inputs.span_output_loss,
            span_power_offset_db=prepared_inputs.span_power_offset_db,
            running_launch_powers=prepared_inputs.running_launch_powers,
            interferer_psd_actual=self._interferer_psd_actual,
            nli_scale=nli_scale,
            extra_nsr=extra_nsr,
            cfm2=self._cfm2,
            cut_phi=self._cut_phi(modulation),
            running_rho=prepared_inputs.running_rho,
            **crosstalk,
        )
        return _CandidateBatchSummary(
            meets_threshold=meets_threshold,
            osnr_margin=osnr_margin,
            nli_share=nli_share,
            worst_link_nli_share=worst_link_nli_share,
        )

    def _path_summary_static_inputs(self, path: PathRecord) -> _PathSummaryStaticInputs:
        cached = self._path_summary_static_cache.get(path.link_ids)
        if cached is not None:
            return cached

        link_ids = self._canonical_link_ids(path)
        span_offsets = np.zeros(len(link_ids) + 1, dtype=np.int32)
        total_spans = 0
        for link_index, link_id in enumerate(link_ids, start=1):
            total_spans += int(self._link_span_lengths_km[link_id].shape[0])
            span_offsets[link_index] = total_spans

        span_lengths = np.empty(total_spans, dtype=np.float64)
        span_attenuation = np.empty(total_spans, dtype=np.float64)
        span_noise_figure = np.empty(total_spans, dtype=np.float64)
        span_input_loss = np.empty(total_spans, dtype=np.float64)
        span_output_loss = np.empty(total_spans, dtype=np.float64)
        offset_columns = self._slot_center_frequencies.shape[0] if self._any_power_offsets else 0
        span_power_offset_db = np.zeros((total_spans, offset_columns), dtype=np.float64)

        cursor = 0
        for link_id in link_ids:
            link_span_lengths = self._link_span_lengths_km[link_id]
            count = int(link_span_lengths.shape[0])
            next_cursor = cursor + count
            span_lengths[cursor:next_cursor] = link_span_lengths
            span_attenuation[cursor:next_cursor] = self._link_span_attenuation_normalized[link_id]
            span_noise_figure[cursor:next_cursor] = self._link_span_noise_figure_normalized[link_id]
            span_input_loss[cursor:next_cursor] = self._link_span_input_loss[link_id]
            span_output_loss[cursor:next_cursor] = self._link_span_output_loss[link_id]
            link_offsets = self._link_span_power_offset_db[link_id]
            if offset_columns and link_offsets.shape[1]:
                span_power_offset_db[cursor:next_cursor, :] = link_offsets
            cursor = next_cursor

        terms = self._compute_path_terms(link_ids)
        link_start_km: dict[int, float] | None = None
        if self._cfm2:
            link_start_km = {}
            distance_km = 0.0
            for link_id in link_ids:
                link_start_km[link_id] = distance_km
                distance_km += self._link_length_km[link_id]
        static_inputs = _PathSummaryStaticInputs(
            link_ids=link_ids,
            span_offsets=span_offsets,
            span_lengths=span_lengths,
            span_attenuation=span_attenuation,
            span_noise_figure=span_noise_figure,
            span_input_loss=span_input_loss,
            span_output_loss=span_output_loss,
            span_power_offset_db=span_power_offset_db,
            terms=terms,
            extra_nsr=terms[1] + terms[2] + terms[3] + terms[4],
            no_running_offsets=np.zeros(len(link_ids) + 1, dtype=np.int32),
            link_start_km=link_start_km,
        )
        self._path_summary_static_cache[path.link_ids] = static_inputs
        for link_id in link_ids:
            self._cached_routes_by_link[link_id].add(path.link_ids)
        return static_inputs

    def recompute_service(self, state: RuntimeState, service_id: int) -> ServiceQoTUpdate:
        service = state.active_services_by_id[service_id]
        if service.modulation is None:
            raise ValueError(f"service_id {service_id} does not have modulation data for QoT")
        metrics = self._calculate_metrics(
            path=service.path,
            service_id=service.service_id,
            center_frequency=service.center_frequency,
            bandwidth=service.bandwidth,
            launch_power=service.launch_power,
            state=state,
            modulation=service.modulation,
            placement=None
            if self._num_cores == 1
            else self._placement(
                state,
                service.path,
                service.service_slot_start,
                service.service_num_slots,
                service.cores,
            ),
        )
        if self.crosstalk is None:
            return ServiceQoTUpdate(service_id, metrics.osnr, metrics.ase, metrics.nli)
        return ServiceQoTUpdate(
            service_id=service_id,
            osnr=metrics.osnr,
            ase=metrics.ase,
            nli=metrics.nli,
            xt_db=ratio_to_db(metrics.crosstalk),
            xt_margin_db=self._xt_margin_db(service.modulation, metrics),
        )

    def service_margin_db(self, modulation: Modulation, update: ServiceQoTUpdate) -> float:
        """Distance (dB) of an established lightpath to its QoT limit, negative when it
        fails: its GSNR margin or, if smaller, its crosstalk margin when the scenario has a
        crosstalk threshold. With ``qot_constraint="DIST"`` the threshold is the only limit
        that depends on the state of the network, so it alone counts."""
        margin = update.osnr - (modulation.minimum_osnr + self.config.margin)
        if not self._xt_threshold:
            return margin
        if self.config.qot_constraint == "DIST":
            return update.xt_margin_db
        return min(margin, update.xt_margin_db)

    def refresh_services(
        self,
        state: RuntimeState,
        service_ids: tuple[int, ...] | list[int],
    ) -> tuple[ServiceQoTUpdate, ...]:
        return tuple(self.recompute_service(state, service_id) for service_id in service_ids)

    def starts_harming(
        self,
        state: RuntimeState,
        service_id: int,
        *,
        path: PathRecord,
        modulation: Modulation,
        service_num_slots: int,
        candidate_starts: np.ndarray,
        launch_power: float | None = None,
    ) -> np.ndarray:
        """Start slots at which a new lightpath would push the GSNR of the established
        lightpath ``service_id`` below its limit.

        It screens all the start slots of a path and format at once, without changing the
        state. The model is additive in the interferers, so the noise of the established
        lightpath is its current noise plus the NLI and the crosstalk that the new one
        causes on its own. The screen is exact up to rounding, except that it leaves out
        the NLI when amplifiers have gain ripple.
        """
        service = state.active_services_by_id[service_id]
        starts = np.asarray(candidate_starts, dtype=np.int32)
        if service.modulation is None:
            raise ValueError(f"service_id {service_id} does not have modulation data for QoT")
        power = self._launch_power if launch_power is None else launch_power
        limit = service.modulation.minimum_osnr + self.config.margin
        headroom = 10.0 ** (-limit / 10.0) - 10.0 ** (
            -self.recompute_service(state, service_id).osnr / 10.0
        )

        added = np.zeros(starts.shape[0], dtype=np.float64)
        for cores, positions, slots in self._split_by_cores(state, path, starts, service_num_slots):
            added[positions] = self._added_nli(
                service, path, cores, modulation, service_num_slots, slots, power
            )
            if self.crosstalk is not None and self._xt_as_noise:
                added[positions] += self.crosstalk.added_to(
                    service,
                    path.link_ids,
                    cores,
                    slots,
                    service_num_slots,
                    power,
                    self._launch_power,
                )
        return added > headroom

    def _added_nli(
        self,
        service: ActiveService,
        path: PathRecord,
        cores: tuple[int, ...],
        modulation: Modulation,
        num_slots: int,
        slots: np.ndarray,
        launch_power: float,
    ) -> np.ndarray:
        """NLI (NSR) that a new lightpath on a core path, at each slot of ``slots``, adds to
        an established one through the links and cores that both use."""
        assert service.modulation is not None
        links = self._canonical_link_ids(service.path)
        core_of_link = dict(zip(path.link_ids, cores))
        shared = [
            core_of_link.get(link) == core
            for link, core in zip(links, self._canonical_cores(service.path, service.cores))
        ]
        count = sum(shared)
        if count == 0 or not self._include_nli or not self._include_running_service_interference:
            return np.zeros(slots.shape[0])
        if self._any_power_offsets:
            return np.zeros(slots.shape[0])
        # The kernel moves the channel under test and keeps its interferers in place, and
        # here it is the interferer that moves. The XCI depends on the two frequencies only
        # through their distance, so the channel is put where the new lightpath would be,
        # and the new lightpath where the channel is. The rest of the noise cancels out.
        bandwidth = self.config.frequency_slot_bandwidth
        alone = self._without_interferers(self._path_summary_static_inputs(service.path))
        together = replace(
            alone,
            running_offsets=np.cumsum([0, *shared], dtype=np.int32),
            running_service_ids=np.full(count, -2, dtype=np.int32),
            running_center_frequencies=np.full(count, service.center_frequency),
            running_bandwidths=np.full(count, bandwidth * num_slots),
            running_phi_modulation=np.full(
                count, 0.0 if self._gaussian_signals else _modulation_phi(modulation)
            ),
            running_launch_powers=np.full(count, launch_power),
            running_rho=self._empty_float_values
            if not self._cfm2
            else np.concatenate(
                [
                    self._interferer_rho(path, link, modulation)
                    for link, used in zip(links, shared)
                    if used
                ]
            ),
        )
        noise = [
            10.0
            ** (
                -self._run_batch_kernel(
                    prepared,
                    service_id=-1,
                    service_num_slots=service.service_num_slots,
                    starts=slots.astype(np.int32, copy=False),
                    threshold=0.0,
                    launch_power=service.launch_power
                    if service.launch_power > 0.0
                    else self._launch_power,
                    modulation=service.modulation,
                    frequency_offset=0.5 * bandwidth * (num_slots - service.service_num_slots),
                ).osnr_margin
                / 10.0
            )
            for prepared in (alone, together)
        ]
        return noise[1] - noise[0]

    def _interferer_rho(self, path: PathRecord, link_id: int, modulation: Modulation) -> np.ndarray:
        """CFM2 factor of an interferer on route ``path`` in every span of a link."""
        distance_km = self._link_span_start_km[link_id] + self._link_start_km(path, link_id)
        return np.asarray(
            rho_interferer(
                np.float64(_modulation_phi(modulation)), ABS_BETA2_PS2_PER_KM * distance_km
            )
        )

    def impacted_service_ids(
        self,
        state: RuntimeState,
        path: PathRecord,
        *,
        exclude_service_id: int | None = None,
    ) -> tuple[int, ...]:
        impacted: set[int] = set()
        for link_id in path.link_ids:
            impacted.update(state.link_active_service_ids[link_id])
        if exclude_service_id is not None:
            impacted.discard(exclude_service_id)
        return tuple(sorted(impacted))

    def services_impacted_by(self, state: RuntimeState, service: ActiveService) -> tuple[int, ...]:
        """Lightpaths whose QoT the arrival or departure of ``service`` can change.

        They are those that share a link with it. With multi-core fibres they are the ones
        in the same core of a link, through the NLI, and those that share slots in an
        adjacent core, through the crosstalk (unless it does not follow the traffic).
        """
        if self._num_cores == 1:
            return self.impacted_service_ids(
                state, service.path, exclude_service_id=service.service_id
            )
        _, slot_start = self.config.core_and_slot(service.service_slot_start)
        impacted: set[int] = set()
        for link_id, core in zip(service.link_ids, service.cores):
            impacted.update(state.link_core_service_ids[link_id][core])
            if self.crosstalk is not None:
                impacted.update(
                    self.crosstalk.coupled_service_ids(
                        state, link_id, core, slot_start, service.service_num_slots
                    )
                )
        impacted.discard(service.service_id)
        return tuple(sorted(impacted))

    def _meets_threshold(self, path: PathRecord, modulation: Modulation, osnr: float) -> bool:
        if self.config.qot_constraint == "DIST":
            return path.length_km <= modulation.maximum_length
        return osnr >= modulation.minimum_osnr + self.config.margin

    def _calculate_metrics(
        self,
        *,
        path: PathRecord,
        service_id: int,
        center_frequency: float,
        bandwidth: float,
        launch_power: float,
        state: RuntimeState,
        modulation: Modulation | None,
        placement: _Placement | None = None,
    ) -> _MetricsSummary:
        return self._metrics_from_prepared(
            self._prepare_candidate_summary_inputs(state, path),
            service_id=service_id,
            center_frequency=center_frequency,
            bandwidth=bandwidth,
            launch_power=launch_power,
            modulation=modulation,
            placement=placement,
        )

    def _metrics_from_prepared(
        self,
        prepared: _PreparedCandidateSummaryInputs | _PreparedCores,
        *,
        service_id: int,
        center_frequency: float,
        bandwidth: float,
        launch_power: float,
        modulation: Modulation | None,
        placement: _Placement | None = None,
    ) -> _MetricsSummary:
        crosstalk = peak_crosstalk = extra_nsr = 0.0
        if placement is not None:
            assert isinstance(prepared, _PreparedCores)
            if self.crosstalk is not None:
                mean, peak = self._crosstalk_at(
                    prepared.state,
                    prepared.path,
                    placement.cores,
                    [placement.slot_start],
                    placement.num_slots,
                    launch_power,
                )
                crosstalk = float(mean[0])
                peak_crosstalk = 0.0 if peak is None else float(peak[0])
                extra_nsr = crosstalk if self._xt_as_noise else 0.0
            prepared = prepared.on(placement.cores)
        assert isinstance(prepared, _PreparedCandidateSummaryInputs)
        _, _, _, acc_gsnr, acc_ase, acc_nli, worst_link_nli_share = path_noise(
            prepared.span_offsets,
            prepared.span_lengths,
            prepared.span_attenuation,
            prepared.span_noise_figure,
            prepared.span_input_loss,
            prepared.span_output_loss,
            prepared.span_power_offset_db,
            prepared.running_offsets,
            prepared.running_service_ids,
            prepared.running_center_frequencies,
            prepared.running_bandwidths,
            prepared.running_phi_modulation,
            prepared.running_launch_powers,
            current_service_id=service_id,
            center_frequency=center_frequency,
            bandwidth=bandwidth,
            launch_power=launch_power,
            include_nli=self._include_nli,
            frequency_start=self.config.frequency_start,
            frequency_slot_bandwidth=self.config.frequency_slot_bandwidth,
            interferer_psd_actual=self._interferer_psd_actual,
            nli_scale=prepared.nli_scale,
            extra_nsr=prepared.extra_nsr + extra_nsr,
            cfm2=self._cfm2,
            cut_phi=self._cut_phi(modulation),
            running_rho=prepared.running_rho,
        )

        osnr = 10.0 * math.log10(1.0 / acc_gsnr)
        ase = 10.0 * math.log10(1.0 / acc_ase)
        nli = 10.0 * math.log10(1.0 / acc_nli) if acc_nli > 0.0 else 0.0
        total_nli_share = acc_nli / (acc_ase + acc_nli) if (acc_ase > 0.0 or acc_nli > 0.0) else 0.0
        return _MetricsSummary(
            osnr=osnr,
            ase=ase,
            nli=nli,
            total_nli_share=total_nli_share,
            worst_link_nli_share=worst_link_nli_share,
            crosstalk=crosstalk,
            peak_crosstalk=peak_crosstalk,
        )

    def _link_running_service_arrays(
        self,
        state: RuntimeState,
        link_id: int,
        core: int = 0,
    ) -> _LinkInterferenceCache:
        """Lightpaths in one core of a link, as the kernel consumes them."""
        if self._num_cores == 1:
            version = int(state.link_versions[link_id])
            cache_key = link_id
        else:
            version = int(state.link_core_versions[link_id, core])
            cache_key = link_id * self._num_cores + core
        cached = self._link_interference_cache.get(cache_key)
        if cached is not None and cached.version == version:
            return cached

        service_ids = tuple(sorted(state.link_core_service_ids[link_id][core]))
        if not service_ids:
            cache = _LinkInterferenceCache(
                version=version,
                service_ids=np.empty(0, dtype=np.int32),
                center_frequencies=np.empty(0, dtype=np.float64),
                bandwidths=np.empty(0, dtype=np.float64),
                phi_modulation=np.empty(0, dtype=np.float64),
                launch_powers=np.empty(0, dtype=np.float64),
                rho=np.empty(0, dtype=np.float64),
            )
            self._link_interference_cache[cache_key] = cache
            return cache

        center_frequencies = np.empty(len(service_ids), dtype=np.float64)
        bandwidths = np.empty(len(service_ids), dtype=np.float64)
        phi_modulation = np.empty(len(service_ids), dtype=np.float64)
        launch_powers = np.empty(len(service_ids), dtype=np.float64)
        numeric_service_ids = np.empty(len(service_ids), dtype=np.int32)
        start_distance_km = np.empty(len(service_ids), dtype=np.float64) if self._cfm2 else None

        for index, running_service_id in enumerate(service_ids):
            running_service = state.active_services_by_id[running_service_id]
            if running_service.modulation is None:
                raise ValueError(
                    f"active service {running_service_id} is missing modulation for QoT evaluation"
                )
            numeric_service_ids[index] = running_service_id
            center_frequencies[index] = running_service.center_frequency
            bandwidths[index] = running_service.bandwidth
            phi_modulation[index] = _modulation_phi(running_service.modulation)
            if start_distance_km is not None:
                start_distance_km[index] = self._link_start_km(running_service.path, link_id)
            launch_powers[index] = (
                running_service.launch_power if running_service.launch_power > 0.0 else self._launch_power
            )

        rho = np.empty(0, dtype=np.float64)
        if start_distance_km is not None:
            # CFM2 XCI factor of every (span, interferer) pair of the link. It
            # does not depend on the channel under test, so it is computed once
            # per link state; dispersion is accumulated from each interferer's
            # own route start, in the route's canonical direction.
            span_distance_km = self._link_span_start_km[link_id][:, None] + start_distance_km[None, :]
            rho = np.ascontiguousarray(
                rho_interferer(phi_modulation[None, :], ABS_BETA2_PS2_PER_KM * span_distance_km).ravel()
            )
        if self._gaussian_signals:
            phi_modulation[:] = 0.0

        cache = _LinkInterferenceCache(
            version=version,
            service_ids=numeric_service_ids,
            center_frequencies=center_frequencies,
            bandwidths=bandwidths,
            phi_modulation=phi_modulation,
            launch_powers=launch_powers,
            rho=rho,
        )
        self._link_interference_cache[cache_key] = cache
        return cache
