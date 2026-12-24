from __future__ import annotations

from dataclasses import dataclass
import math
import numbers
from pathlib import Path

from collections.abc import Sequence

import numpy as np

from optical_networking_gym.contracts.enums import MaskMode, RewardProfile, TrafficMode
from optical_networking_gym.contracts.modulation import Modulation
from optical_networking_gym.optical.fibre import FibreModel

from .band_plan import BandPlan


_VALID_QOT_CONSTRAINTS = frozenset({"ASE+NLI", "DIST"})
_VALID_INTERFERER_PSD_MODES = frozenset({"cut", "actual"})
_VALID_NLI_MODULATION_CORRECTIONS = frozenset({"egn_xci", "cfm2", "gn"})
_VALID_ANALYSIS_DETAILS = frozenset({"full", "resources"})
_VALID_LINK_LOADINGS = frozenset({"actual", "full"})

DEFAULT_FREQUENCY_START = 3e8 / 1565e-9
# Channel grid of most multi-band network studies (64 GBd on 75 GHz), e.g.
# [Correia_2023_CLSBandOpticalNetwork] and [Teng_2025_DRLAssistedQoTAware] (see
# config/band_plan.py for the references).
DEFAULT_LOADING_CHANNEL_BANDWIDTH = 75e9


@dataclass(frozen=True, slots=True)
class ScenarioConfig:
    scenario_id: str
    topology_id: str
    k_paths: int
    num_spectrum_resources: int
    topology_dir: str | Path | None = None
    episode_length: int = 1_000
    max_span_length_km: float = 100.0
    default_attenuation_db_per_km: float = 0.2
    default_noise_figure_db: float = 4.5
    traffic_mode: TrafficMode = TrafficMode.DYNAMIC
    traffic_source: object | None = None
    bit_rates: tuple[int, ...] | None = None
    bit_rate_probabilities: tuple[float, ...] | None = None
    load: float = 300.0
    mean_holding_time: float = 100.0
    mean_inter_arrival_time: float | None = None
    static_traffic_path: str | Path | None = None
    mask_mode: MaskMode = MaskMode.RESOURCE_AND_QOT
    reward_profile: RewardProfile = RewardProfile.BALANCED
    qot_constraint: str = "ASE+NLI"
    measure_disruptions: bool = False
    drop_on_disruption: bool = False
    # Width of one frequency slot in GHz. It is derived from
    # ``frequency_slot_bandwidth`` (the single source of truth, in Hz) when
    # ``None``; when given, it must equal ``frequency_slot_bandwidth / 1e9``.
    # It sets the slots a request needs, ceil(bit_rate / (spectral_efficiency
    # x channel_width)), while the slot grid and the QoT use
    # ``frequency_slot_bandwidth``.
    channel_width: float | None = None
    # Lower edge of slot 0 (Hz). With a ``band_plan``, leave the default to take
    # it from the plan.
    frequency_start: float = DEFAULT_FREQUENCY_START
    frequency_slot_bandwidth: float = 12.5e9
    launch_power_dbm: float = 0.0
    # Optional per-request launch powers (dBm): when set, every dynamic request
    # draws its launch power uniformly from these values with a dedicated RNG
    # stream (``launch_power_seed``), independent of the traffic RNG.
    launch_power_dbm_choices: tuple[float, ...] | None = None
    launch_power_seed: int | None = None
    # NLI interferer power spectral density: "cut" assumes every interferer has
    # the channel-under-test PSD (historical behaviour); "actual" uses each
    # interferer's own launch power and bandwidth.
    nli_interferer_psd: str = "cut"
    # Whether NLI includes cross-channel interference from established services.
    # ``None`` keeps the historical coupling to ``measure_disruptions``.
    nli_include_interferers: bool | None = None
    # Coherent NLI accumulation: the path NLI is multiplied by N_spans**epsilon
    # (0 = incoherent GN model).
    nli_coherence_epsilon: float = 0.0
    # Modulation-format correction of the closed-form GN model:
    # "egn_xci" (historical) subtracts the closed-form EGN XCI correction of
    # each interferer (Poggiolini et al., JLT 2015), so only the interferers'
    # formats matter; "cfm2" multiplies the SCI term by rho_CUT and every XCI
    # term by rho_nch (Ranjbar Zefreh et al., JLT 2020; see optical/cfm2.py),
    # so the lightpath's own format also changes its GSNR; "gn" applies no
    # correction (Gaussian signals).
    nli_modulation_correction: str = "egn_xci"
    # Constant-OSNR node contributions (dB); ``None`` disables each term. The
    # add (first node), drop (last node) and express (intermediate nodes) ROADM
    # terms and the transceiver term are added as NSR to every lightpath.
    roadm_add_osnr_db: float | None = None
    roadm_drop_osnr_db: float | None = None
    roadm_express_osnr_db: float | None = None
    transceiver_osnr_db: float | None = None
    margin: float = 0.0
    # Total spectrum (Hz): ``num_spectrum_resources x frequency_slot_bandwidth``
    # when ``None``; when given, it must equal that product.
    bandwidth: float | None = None
    modulations: tuple[Modulation, ...] = ()
    modulations_to_consider: int | None = None
    enable_observation: bool = True
    enable_action_mask: bool = True
    include_mask_in_info: bool = True
    # What the RequestAnalysisEngine computes for each request. "full" computes
    # everything. "resources" computes only the paths, formats, required slots
    # and resource-valid starts, plus the QoT arrays when the mask mode is
    # RESOURCE_AND_QOT with a GSNR constraint; the fragmentation damage, link
    # metrics, route cuts/RSS and free-run statistics are zero-filled. It
    # requires enable_observation=False, and the fragmentation terms of
    # StepTransition (fragmentation_*) and of the reward are then 0. A build
    # that asks for inspection (Observation.build_snapshot) is always full.
    analysis_detail: str = "full"
    capture_traffic_table: bool = False
    capture_step_trace: bool = False
    # Maximum number of request analyses kept in memory by the RequestAnalysisEngine
    # (least recently used are evicted first). -1 keeps every analysis (the behaviour of
    # 0.3.0 and earlier); 0 disables the cache. The cache only memoizes: results do not
    # depend on this value.
    request_buffer_limit: int = 8
    seed: int | None = None
    # Multi-band systems (see docs/docs/multiband.md). A band plan defines the
    # slot grid (``num_spectrum_resources`` must equal ``band_plan.num_slots``),
    # reserves the guard gaps between bands, and selects the multi-band QoT model
    # (inter-channel stimulated Raman scattering, frequency-dependent fibre,
    # per-band noise figure and launch power). ``None`` keeps the single-band
    # model with constant fibre parameters. The options below need a band plan.
    band_plan: BandPlan | None = None
    # Frequency-dependent fibre parameters; ``None`` uses ``FibreModel()``.
    fibre: FibreModel | None = None
    # Which channels cause Raman scattering and NLI on a link: "actual" uses the
    # lightpaths established on it, so the GSNR of a lightpath changes with the
    # traffic; "full" assumes that every link is always fully lit (idle channels
    # filled with noise), so the GSNR does not depend on the traffic state.
    link_loading: str = "actual"
    # Width (Hz) of the loading channels of link_loading="full". Each one carries
    # the scenario's launch power, so it sets the power density of the comb.
    loading_channel_bandwidth: float = DEFAULT_LOADING_CHANNEL_BANDWIDTH
    # ``None``: the launch power is per lightpath, whatever its width. When set
    # (Hz), the launch power is that of a channel of this bandwidth and scales
    # with the width of the lightpath (constant power spectral density).
    launch_power_reference_bandwidth: float | None = None

    def __post_init__(self) -> None:
        if not self.scenario_id:
            raise ValueError("scenario_id must be a non-empty string")
        if not self.topology_id:
            raise ValueError("topology_id must be a non-empty string")
        if self.k_paths <= 0:
            raise ValueError("k_paths must be positive")
        if self.num_spectrum_resources <= 0:
            raise ValueError("num_spectrum_resources must be positive")
        if self.episode_length <= 0:
            raise ValueError("episode_length must be positive")
        if self.max_span_length_km <= 0:
            raise ValueError("max_span_length_km must be positive")
        if self.default_attenuation_db_per_km <= 0:
            raise ValueError("default_attenuation_db_per_km must be positive")
        if self.default_noise_figure_db <= 0:
            raise ValueError("default_noise_figure_db must be positive")
        if self.frequency_slot_bandwidth <= 0:
            raise ValueError("frequency_slot_bandwidth must be positive")
        if self.channel_width is None:
            object.__setattr__(self, "channel_width", self.frequency_slot_bandwidth / 1e9)
        elif not math.isclose(self.channel_width * 1e9, self.frequency_slot_bandwidth, rel_tol=1e-9):
            raise ValueError(
                "channel_width (GHz) must equal frequency_slot_bandwidth (Hz) / 1e9; "
                "set only frequency_slot_bandwidth"
            )
        if self.link_loading not in _VALID_LINK_LOADINGS:
            raise ValueError("link_loading must be one of: " + ", ".join(sorted(_VALID_LINK_LOADINGS)))
        if self.loading_channel_bandwidth <= 0:
            raise ValueError("loading_channel_bandwidth must be positive")
        if self.launch_power_reference_bandwidth is not None and self.launch_power_reference_bandwidth <= 0:
            raise ValueError("launch_power_reference_bandwidth must be positive when provided")
        if self.nli_interferer_psd not in _VALID_INTERFERER_PSD_MODES:
            raise ValueError(
                "nli_interferer_psd must be one of: " + ", ".join(sorted(_VALID_INTERFERER_PSD_MODES))
            )
        if self.launch_power_dbm_choices is not None:
            choices = tuple(float(value) for value in self.launch_power_dbm_choices)
            if not choices or not all(np.isfinite(choices)):
                raise ValueError("launch_power_dbm_choices must be a non-empty sequence of finite values")
            object.__setattr__(self, "launch_power_dbm_choices", choices)
        if self.launch_power_seed is not None and self.launch_power_seed < 0:
            raise ValueError("launch_power_seed must be non-negative")
        if self.nli_modulation_correction not in _VALID_NLI_MODULATION_CORRECTIONS:
            raise ValueError(
                "nli_modulation_correction must be one of: "
                + ", ".join(sorted(_VALID_NLI_MODULATION_CORRECTIONS))
            )
        self._validate_band_plan()
        if not 0.0 <= self.nli_coherence_epsilon < 1.0:
            raise ValueError("nli_coherence_epsilon must be in [0, 1)")
        for name in (
            "roadm_add_osnr_db",
            "roadm_drop_osnr_db",
            "roadm_express_osnr_db",
            "transceiver_osnr_db",
        ):
            value = getattr(self, name)
            if value is not None and not np.isfinite(value):
                raise ValueError(f"{name} must be finite when provided")
        if self.analysis_detail not in _VALID_ANALYSIS_DETAILS:
            raise ValueError(
                "analysis_detail must be one of: " + ", ".join(sorted(_VALID_ANALYSIS_DETAILS))
            )
        if self.analysis_detail == "resources" and self.enable_observation:
            raise ValueError('analysis_detail="resources" requires enable_observation=False')
        if self.qot_constraint not in _VALID_QOT_CONSTRAINTS:
            raise ValueError(
                "qot_constraint must be one of: " + ", ".join(sorted(_VALID_QOT_CONSTRAINTS))
            )
        grid_bandwidth = self.num_spectrum_resources * self.frequency_slot_bandwidth
        if self.bandwidth is None:
            object.__setattr__(self, "bandwidth", grid_bandwidth)
        elif not math.isclose(self.bandwidth, grid_bandwidth, rel_tol=1e-9):
            raise ValueError(
                "bandwidth (Hz) must equal num_spectrum_resources x frequency_slot_bandwidth; "
                "leave it unset to derive it"
            )
        if self.modulations_to_consider is None:
            object.__setattr__(self, "modulations_to_consider", len(self.modulations))
        elif self.modulations_to_consider < 0:
            raise ValueError("modulations_to_consider must be non-negative")
        elif self.modulations:
            object.__setattr__(
                self,
                "modulations_to_consider",
                min(self.modulations_to_consider, len(self.modulations)),
            )
        if self.mean_holding_time <= 0:
            raise ValueError("mean_holding_time must be positive")
        if self.load <= 0:
            raise ValueError("load must be positive")
        if self.mean_inter_arrival_time is not None and self.mean_inter_arrival_time <= 0:
            raise ValueError("mean_inter_arrival_time must be positive")
        normalized_bit_rates = self._normalize_bit_rates(self.bit_rates)
        object.__setattr__(self, "bit_rates", normalized_bit_rates)
        normalized_probabilities = self._normalize_bit_rate_probabilities(
            normalized_bit_rates,
            self.bit_rate_probabilities,
        )
        object.__setattr__(self, "bit_rate_probabilities", normalized_probabilities)
        if not self.enable_action_mask:
            object.__setattr__(self, "include_mask_in_info", False)
        resolved_static_path = Path(self.static_traffic_path) if self.static_traffic_path is not None else None
        object.__setattr__(self, "static_traffic_path", resolved_static_path)
        if self.topology_dir is not None:
            object.__setattr__(self, "topology_dir", Path(self.topology_dir))
        if self.traffic_source is None:
            object.__setattr__(self, "traffic_source", self._build_default_traffic_source())
        if self.seed is not None and self.seed < 0:
            raise ValueError("seed must be non-negative")
        if (
            not isinstance(self.request_buffer_limit, numbers.Integral)
            or isinstance(self.request_buffer_limit, bool)
            or self.request_buffer_limit < -1
        ):
            raise ValueError("request_buffer_limit must be -1 (unlimited) or a non-negative integer")
        object.__setattr__(self, "request_buffer_limit", int(self.request_buffer_limit))
        if self.traffic_mode is TrafficMode.STATIC and self.traffic_source is None:
            raise ValueError("traffic_source is required when traffic_mode is static")

    def _validate_band_plan(self) -> None:
        """Check the multi-band options against each other and the slot grid."""
        plan = self.band_plan
        if plan is None:
            for name, unset in (
                ("fibre", self.fibre is None),
                ("link_loading", self.link_loading == "actual"),
                (
                    "loading_channel_bandwidth",
                    self.loading_channel_bandwidth == DEFAULT_LOADING_CHANNEL_BANDWIDTH,
                ),
                ("launch_power_reference_bandwidth", self.launch_power_reference_bandwidth is None),
            ):
                if not unset:
                    raise ValueError(f"{name} is an option of the multi-band model and needs a band_plan")
            return
        if self.frequency_start == DEFAULT_FREQUENCY_START:
            object.__setattr__(self, "frequency_start", plan.frequency_start)
        for name, value, expected in (
            ("num_spectrum_resources", self.num_spectrum_resources, plan.num_slots),
            ("frequency_slot_bandwidth", self.frequency_slot_bandwidth, plan.slot_bandwidth),
            ("frequency_start", self.frequency_start, plan.frequency_start),
        ):
            if not math.isclose(value, expected, rel_tol=1e-12):
                raise ValueError(
                    f"{name}={value!r} does not match band plan {plan.name!r}, which needs {expected!r}"
                )
        if self.nli_interferer_psd != "actual":
            raise ValueError(
                'the multi-band model needs nli_interferer_psd="actual": the Raman power transfer '
                "and the per-band launch powers make the power density of every interferer its own"
            )
        if self.nli_modulation_correction not in {"cfm2", "gn"}:
            raise ValueError(
                'the multi-band model supports nli_modulation_correction="cfm2" or "gn"; the closed-form '
                '"egn_xci" correction was derived for constant fibre parameters without Raman scattering'
            )
        if self.nli_include_interferers is False:
            raise ValueError(
                "the multi-band model always includes the interferers of a link; use "
                'link_loading="full" for a GSNR that does not depend on the established lightpaths'
            )
        (self.fibre or FibreModel()).validate_range(plan.frequency_start, plan.frequency_end)

    @property
    def num_usable_slots(self) -> int:
        """Slots that lightpaths can use: the whole grid, or the grid without the
        guard gaps of the band plan."""
        return self.num_spectrum_resources if self.band_plan is None else self.band_plan.num_usable_slots

    def occupied_slot_end(self, service_slot_start: int, service_num_slots: int) -> int:
        """End (exclusive) of the slots reserved by a lightpath: one guard slot
        after it, unless it ends at the last slot of the grid or of its band."""
        if self.band_plan is not None:
            return self.band_plan.occupied_slot_end(service_slot_start, service_num_slots)
        end = service_slot_start + service_num_slots
        return end + 1 if end < self.num_spectrum_resources else end

    @property
    def resolved_channel_width(self) -> float:
        """``channel_width`` after ``__post_init__`` resolution (never ``None``)."""
        value = self.channel_width
        assert value is not None  # resolved in __post_init__
        return value

    @property
    def resolved_modulations_to_consider(self) -> int:
        """``modulations_to_consider`` after ``__post_init__`` resolution (never ``None``)."""
        value = self.modulations_to_consider
        assert value is not None  # resolved in __post_init__
        return value

    def _normalize_bit_rates(self, bit_rates: tuple[int, ...] | None) -> tuple[int, ...]:
        raw_values = (10, 40, 100, 400) if bit_rates is None else bit_rates
        if not isinstance(raw_values, Sequence) or len(raw_values) == 0:
            raise ValueError("bit_rates must be a non-empty sequence")
        return tuple(int(bit_rate) for bit_rate in raw_values)

    def _normalize_bit_rate_probabilities(
        self,
        bit_rates: tuple[int, ...],
        probabilities: tuple[float, ...] | None,
    ) -> tuple[float, ...] | None:
        if probabilities is None:
            return None
        if not isinstance(probabilities, Sequence) or len(probabilities) != len(bit_rates):
            raise ValueError("bit_rate_probabilities must match bit_rates length")
        normalized = tuple(float(probability) for probability in probabilities)
        if any(probability < 0.0 for probability in normalized):
            raise ValueError("bit_rate_probabilities must be non-negative")
        total = sum(normalized)
        if total <= 0.0:
            raise ValueError("bit_rate_probabilities must sum to a positive value")
        return normalized

    def _build_default_traffic_source(self) -> object | None:
        if self.traffic_mode is TrafficMode.STATIC:
            if self.static_traffic_path is not None:
                return self.static_traffic_path
            return None
        traffic_source: dict[str, object] = {
            "bit_rates": self.bit_rates,
            "load": float(self.load),
            "mean_holding_time": float(self.mean_holding_time),
        }
        if self.bit_rate_probabilities is not None:
            traffic_source["bit_rate_probabilities"] = self.bit_rate_probabilities
        if self.mean_inter_arrival_time is not None:
            traffic_source["mean_inter_arrival_time"] = float(self.mean_inter_arrival_time)
        return traffic_source

    def runtime_structure_key(self) -> tuple[object, ...]:
        return (
            self.topology_id,
            self.k_paths,
            self.num_spectrum_resources,
            self.max_span_length_km,
            self.default_attenuation_db_per_km,
            self.default_noise_figure_db,
            self.mask_mode,
            self.reward_profile,
            self.qot_constraint,
            self.measure_disruptions,
            self.drop_on_disruption,
            self.channel_width,
            self.frequency_start,
            self.frequency_slot_bandwidth,
            self.launch_power_dbm,
            self.nli_interferer_psd,
            self.nli_include_interferers,
            self.nli_coherence_epsilon,
            self.nli_modulation_correction,
            self.roadm_add_osnr_db,
            self.roadm_drop_osnr_db,
            self.roadm_express_osnr_db,
            self.transceiver_osnr_db,
            self.margin,
            self.bandwidth,
            self.modulations,
            self.modulations_to_consider,
            self.enable_observation,
            self.enable_action_mask,
            self.include_mask_in_info,
            self.analysis_detail,
            self.band_plan,
            self.fibre,
            self.link_loading,
            self.loading_channel_bandwidth,
            self.launch_power_reference_bandwidth,
        )
