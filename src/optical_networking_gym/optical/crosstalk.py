"""Mean inter-core crosstalk of lightpaths in weakly-coupled multi-core fibres.

Model
-----
The power that couples from a lightpath ``j`` into an adjacent core adds to a lightpath
``i`` as noise. Its mean, over the power of ``i``, is a sum over the links ``e`` of the
route of ``i`` (linear units):

    mu_i = sum_e h(lambda_i) L_e sum_{j adjacent to i on e} w (P_j / P_i) |B_i n B_j| / B_j
    h(lambda) = 10^((xt_db_per_km + xt_margin_db) / 10) * 10^(S (lambda - 1550 nm) / 10)

* ``mu = K h L`` for ``K`` fully lit neighbours of the same power density is the linear
  form of the coupled-power theory, [Hayashi_2013_MulticoreFiberHighcapacity], Eqs. (3.15)
  and (5.9)-(5.10), and Eq. (2) of [Klinkowski_2020_MachineLearningAssisted], whose
  ``XT_REF`` and ``XT_MARGIN`` are ``xt_db_per_km`` and ``xt_margin_db``. The saturating
  form ``K (1 - e^(-(K+1) h L)) / (1 + K e^(-(K+1) h L))`` is within 0.02 dB of it below
  -20 dB of crosstalk and within 0.2 dB at -10 dB, where hardly any format works. The
  linear form is also additive over the links, the cores and the lightpaths, and the
  saturating one is not. Its exponent holds no other factor 2: several papers print
  ``2 h L``, which doubles the crosstalk, see ``config.multicore.xt_db_per_km_from_geometry``.
* The share ``|B_i n B_j| / B_j`` of the power of ``j`` that falls in the band of ``i``
  is Eqs. (5)-(7) of [LacerdaJr_2024_NewAlgorithmMitigate]. The coupling does not change
  the frequency, and the receiver filter removes the rest.
* The wavelength dependence, linear in dB, is Eq. (3.18) of the same thesis.
* ``1 / GSNR = 1 / SNR_ASE + 1 / SNR_NLI + mu`` is its Eq. (5.11), and Eqs. (1)-(4) of
  [Luis_2020_CrosstalkImpactPerformance], which validates it over 3866 km with QPSK. For
  higher-order formats the support is analytical.

A bidirectional lightpath in core ``c`` occupies core ``c`` of one fibre per direction, so
all the cores of a fibre propagate in the same direction and the full crosstalk applies.
Fibre loss does not appear: it is the same for the signal and the crosstalk. Neither does
the launch power when all the lightpaths have the same power density.

:class:`CrosstalkModel` evaluates the model for :class:`~.qot_engine.QoTEngine`. The
references are listed in ``config/multicore.py``.
"""

from __future__ import annotations

from collections.abc import Sequence
import math

import numpy as np

from optical_networking_gym.config.multicore import XT_REFERENCE_WAVELENGTH_NM
from optical_networking_gym.config.scenario import ScenarioConfig
from optical_networking_gym.network.topology import SPEED_OF_LIGHT_M_PER_S, TopologyModel
from optical_networking_gym.runtime.runtime_state import ActiveService, RuntimeState

from .kernels.crosstalk_kernel import CrosstalkKernel


def ratio_to_db(ratio: float) -> float:
    """Power ratio in dB (``-inf`` for 0)."""
    return 10.0 * math.log10(ratio) if ratio > 0.0 else -math.inf


class CrosstalkModel:
    """Inter-core crosstalk of the lightpaths of a multi-core scenario.

    The lit slots of a link are read from the runtime state when its lightpaths change
    and kept as running sums (see ``kernels/crosstalk_kernel``), so evaluating a channel
    costs a few reads per link and adjacent core.

    With ``xt_loading="full"`` every slot of every adjacent core is lit with the power
    density of the channel itself, whatever the traffic.
    """

    def __init__(self, config: ScenarioConfig, topology: TopologyModel) -> None:
        fibre = config.resolved_multicore_fibre
        if fibre is None or not fibre.has_crosstalk or config.xt_loading == "off":
            raise ValueError("the scenario has no inter-core crosstalk")
        self._full = config.xt_loading == "full"
        # As for the NLI (``nli_interferer_psd``): "cut" gives the interferers the power
        # density of the channel under test, so only the number of lit slots matters.
        self._count_slots = self._full or config.nli_interferer_psd == "cut"

        margin = 10.0 ** (config.xt_margin_db / 10.0)
        fibre_xt_per_km = margin * 10.0 ** (fibre.xt_db_per_km / 10.0)
        device_xt = fibre.fan_in_out_xt_db
        device_xt_per_span = 0.0 if device_xt is None else margin * 10.0 ** (device_xt / 10.0)
        lengths = [math.fsum(span.length_km for span in link.spans) for link in topology.links]
        spans = [len(link.spans) for link in topology.links]

        neighbours = [fibre.layout.neighbours(core) for core in range(fibre.num_cores)]
        slots = config.num_spectrum_resources
        # Centre of a channel of n slots that starts at slot s: entry 2 s + n.
        centres = config.frequency_start + 0.5 * config.frequency_slot_bandwidth * np.arange(
            2 * slots + 1
        )
        detuning_nm = SPEED_OF_LIGHT_M_PER_S / centres * 1e9 - XT_REFERENCE_WAVELENGTH_NM
        self._kernel = CrosstalkKernel(
            fibre_xt_per_km * np.array(lengths),
            device_xt_per_span * np.array(spans, dtype=np.float64),
            np.cumsum([0, *map(len, neighbours)]),
            np.array([other for cores in neighbours for other in cores], dtype=np.int32),
            np.array(
                [
                    fibre.layout.adjacency[core][other]
                    for core, cores in enumerate(neighbours)
                    for other in cores
                ]
            ),
            10.0 ** (fibre.xt_slope_db_per_nm * detuning_nm / 10.0),
        )
        if self._full:
            self._kernel.light_all()
        # First slot of every adjacent core on the slot axis of a link.
        self._neighbour_offsets = [slots * np.array(cores, dtype=np.intp) for cores in neighbours]
        self._adjacency = fibre.layout.adjacency
        # Version of every link read last, of one runtime state.
        self._state_id: int | None = None
        self._versions = [-1] * len(topology.links)

    def _refresh(self, state: RuntimeState, link_ids: Sequence[int]) -> None:
        """Read the links whose lightpaths changed since the last call."""
        if self._full:
            return
        if state.state_id != self._state_id:
            self._state_id = state.state_id
            self._versions = [-1] * len(self._versions)
        assert state.slot_power is not None
        for link_id in link_ids:
            version = int(state.link_versions[link_id])
            if self._versions[link_id] != version:
                self._kernel.refresh_link(link_id, state.slot_power[link_id], self._count_slots)
                self._versions[link_id] = version

    def mean(
        self,
        state: RuntimeState,
        link_ids: Sequence[int],
        cores: Sequence[int],
        starts: np.ndarray | Sequence[int],
        num_slots: int,
        launch_power: float,
    ) -> np.ndarray:
        """``mu`` (linear, margin included) of a lightpath of ``num_slots`` slots and
        ``launch_power`` (W) at each start slot of the grid of a core. It uses core
        ``cores[k]`` of ``link_ids[k]``."""
        self._refresh(state, link_ids)
        channel_power = float(num_slots) if self._count_slots else launch_power
        return self._kernel.mean_crosstalk(link_ids, cores, starts, num_slots, channel_power)

    def peak(
        self,
        state: RuntimeState,
        link_ids: Sequence[int],
        cores: Sequence[int],
        starts: np.ndarray | Sequence[int],
        num_slots: int,
    ) -> np.ndarray:
        """Crosstalk that the threshold-based studies compare with the limit of a format:
        ``sum_e h L_e max_s K_{e,s}``, with ``K_{e,s}`` the lit neighbours in slot ``s``
        (linear, margin included).

        This is Eq. (2) of [Klinkowski_2020_MachineLearningAssisted]. It counts lit cores,
        whatever their power, and is never below :meth:`mean` at equal power densities.
        """
        self._refresh(state, link_ids)
        return self._kernel.peak_crosstalk(link_ids, cores, starts, num_slots)

    def added_to(
        self,
        service: ActiveService,
        link_ids: Sequence[int],
        cores: Sequence[int],
        starts: np.ndarray,
        num_slots: int,
        launch_power: float,
        default_power: float,
    ) -> np.ndarray:
        """Mean crosstalk (linear) that a new lightpath, at each start slot of the grid of a
        core, adds to an established one: its term in the sum over the interferers.

        ``default_power`` (W) is the launch power of a service that does not state its own.
        """
        if self._full:
            return np.zeros(starts.shape[0])
        slots = service.service_num_slots
        first = service.service_slot_start % self._kernel.num_slots
        overlap = np.minimum(starts + num_slots, first + slots) - np.maximum(starts, first)
        density_ratio = 1.0 / slots
        if not self._count_slots:
            own_power = service.launch_power if service.launch_power > 0.0 else default_power
            density_ratio = launch_power / num_slots / own_power
        factor = self._kernel.wavelength_factor[2 * first + slots]
        core_of_link = dict(zip(link_ids, cores))
        coupling = sum(
            self._adjacency[core][core_of_link[link]]
            * (self._kernel.link_fibre_xt[link] * factor + self._kernel.link_device_xt[link])
            for link, core in zip(service.path.link_ids, service.cores)
            if link in core_of_link
        )
        return float(coupling) * density_ratio * np.maximum(overlap, 0)

    def coupled_service_ids(
        self, state: RuntimeState, link_id: int, core: int, slot_start: int, num_slots: int
    ) -> set[int]:
        """Lightpaths of the adjacent cores of a link that share some slot with a
        lightpath in ``core``, i.e. those whose crosstalk it changes."""
        if self._full:
            return set()
        assert state.slot_power is not None
        columns = self._neighbour_offsets[core][:, None] + np.arange(
            slot_start, slot_start + num_slots
        )
        lit = state.slot_power[link_id, columns] > 0.0
        return set(state.slot_allocation[link_id, columns][lit].tolist())


def make_crosstalk_model(config: ScenarioConfig, topology: TopologyModel) -> CrosstalkModel | None:
    """The crosstalk model of a scenario, ``None`` if its lightpaths have no crosstalk:
    single-core fibres, ``xt_db_per_km=None`` or ``xt_loading="off"``."""
    fibre = config.resolved_multicore_fibre
    if fibre is None or not fibre.has_crosstalk or config.xt_loading == "off":
        return None
    return CrosstalkModel(config, topology)


__all__ = ["CrosstalkModel", "make_crosstalk_model", "ratio_to_db"]
