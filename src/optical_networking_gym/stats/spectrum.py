"""Spectrum utilisation and fragmentation of a network, overall and per core, and its
exposure to inter-core crosstalk.

The metrics are those of the request analysis (and of the observation), averaged over the
links. In a multi-core network they are computed inside each core and then averaged, the
usual practice of the network studies (e.g.
[Ravipudi_2023_ImpairmentFragmentationawareEnergyefficient], Eqs. (7)-(9)): the boundary
between two cores does not look like fragmentation, and an empty network is not fragmented.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from optical_networking_gym.runtime.request_analysis import (
    _build_link_metrics,
    _build_segment_link_metrics,
    _combine_segments,
)
from optical_networking_gym.runtime.runtime_state import RuntimeState

# Key of the whole network in the result of :func:`spectrum_metrics`.
ALL_CORES = "all"


def core_key(core: int) -> str:
    """Key of a core in the result of :func:`spectrum_metrics`."""
    return f"core_{core}"


@dataclass(frozen=True, slots=True)
class SpectrumMetrics:
    """Spectrum occupation, averaged over the links of the network.

    Attributes:
        utilisation: Share of the usable slots that are reserved, guard slots of
            the lightpaths included.
        utilisation_max: Utilisation of the busiest link.
        entropy: Shannon entropy of the sizes of the free blocks, normalised to
            its maximum for that number of blocks (0 for one block).
        external_fragmentation: ``1 - largest free block / free slots``.
        compactness: Occupied slots over the span they cover (1 is compact).
        free_blocks: Number of free blocks over its largest possible value.
        rss: Root of the sum of squares of the free blocks over their sum (1 for
            one block, lower when fragmented).
    """

    utilisation: float
    utilisation_max: float
    entropy: float
    external_fragmentation: float
    compactness: float
    free_blocks: float
    rss: float

    @classmethod
    def from_link_metrics(cls, link_metrics: np.ndarray) -> SpectrumMetrics:
        """Average the rows of the link metrics of the request analysis."""
        mean = np.asarray(link_metrics, dtype=np.float64).mean(axis=0)
        return cls(
            utilisation=float(mean[0]),
            utilisation_max=float(np.max(link_metrics[:, 0])),
            entropy=float(mean[1]),
            external_fragmentation=float(mean[2]),
            compactness=float(mean[3]),
            free_blocks=float(mean[4]),
            rss=float(mean[5]),
        )


def spectrum_metrics(state: RuntimeState) -> dict[str, SpectrumMetrics]:
    """Current metrics of the network: :data:`ALL_CORES`, the mean over the cores, and with
    multi-core fibres one entry per core (:func:`core_key`)."""
    segments = state.config.link_segments
    if len(segments) == 1:
        link_metrics = _build_link_metrics(state.slot_allocation, state.config.slots_per_link)
        return {ALL_CORES: SpectrumMetrics.from_link_metrics(link_metrics)}
    by_core = _build_segment_link_metrics(state.slot_allocation, segments)
    metrics = {ALL_CORES: SpectrumMetrics.from_link_metrics(_combine_segments(by_core, segments))}
    metrics.update(
        (core_key(core), SpectrumMetrics.from_link_metrics(values))
        for core, values in enumerate(by_core)
    )
    return metrics


def crosstalk_per_slot(state: RuntimeState) -> float:
    """Average number of lit adjacent cores around a lit slot, the "crosstalk per slot" of
    the literature (e.g. [AlvarezdeLima_2024_CrosstalkFragmentationawareSurvivable],
    Eq. (1); [Xiong_2019_MachineLearningApproach], Sec. 5).

    On each link it is the number of pairs of a lit slot and an adjacent core that is lit in
    the same slot, over the number of lit slots; the result is the mean over the links (0
    for a dark one). It measures how well a policy avoids the overlap between adjacent
    cores, without any fibre parameter. Guard slots carry no light and do not count, and
    neither do the weights of the adjacency.
    """
    fibre = state.config.resolved_multicore_fibre
    if fibre is None or state.slot_power is None:
        return 0.0
    lit = state.slot_power.reshape(state.slot_power.shape[0], state.num_cores, -1) > 0.0
    adjacent = np.array(fibre.layout.adjacency) > 0.0
    # Lit adjacent cores around every slot of every core.
    lit_neighbours = np.einsum("cd,ldn->lcn", adjacent.astype(np.int32), lit.astype(np.int32))
    exposed = np.sum(lit_neighbours * lit, axis=(1, 2))
    lit_slots = np.sum(lit, axis=(1, 2))
    return float(np.mean(np.where(lit_slots > 0, exposed / np.maximum(lit_slots, 1), 0.0)))


__all__ = ["ALL_CORES", "SpectrumMetrics", "core_key", "crosstalk_per_slot", "spectrum_metrics"]

# References
# [AlvarezdeLima_2024_CrosstalkFragmentationawareSurvivable] L. Alvarez de Lima and
#     G. Sousa Pavani, "Crosstalk- and Fragmentation-Aware Survivable Routing, Modulation,
#     Space, and Spectrum Assignment Using Ant Colony Optimization," Comput. Netw.,
#     vol. 249, art. 110513, 2024, doi: 10.1016/j.comnet.2024.110513.
# [Ravipudi_2023_ImpairmentFragmentationawareEnergyefficient] see config/multicore.py.
# [Xiong_2019_MachineLearningApproach] Y. Xiong, Y. Yang, Y. Ye, and G. N. Rouskas, "A
#     Machine Learning Approach to Mitigating Fragmentation and Crosstalk in Space Division
#     Multiplexing Elastic Optical Networks," Opt. Fiber Technol., vol. 50, pp. 99-107,
#     2019, doi: 10.1016/j.yofte.2019.03.001.
