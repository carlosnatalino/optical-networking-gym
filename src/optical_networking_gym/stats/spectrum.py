"""Spectrum utilisation and fragmentation of a network, overall and per band.

The metrics are those of the request analysis (and of the observation), averaged
over the links. In a multi-band network they are computed inside each band, so
the guard gaps between bands count neither as occupied nor as free and a band
boundary does not look like fragmentation; the overall value is the mean over the
bands weighted by their number of slots.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from optical_networking_gym.runtime.request_analysis import (
    _build_band_link_metrics,
    _build_link_metrics,
    _combine_bands,
)
from optical_networking_gym.runtime.runtime_state import RuntimeState

# Key of the whole network in the result of :func:`spectrum_metrics`.
ALL_BANDS = "all"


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
    """Current metrics of the network: :data:`ALL_BANDS` and one entry per band
    of the scenario's band plan, if any."""
    plan = state.config.band_plan
    if plan is None:
        link_metrics = _build_link_metrics(state.slot_allocation, state.config.num_spectrum_resources)
        return {ALL_BANDS: SpectrumMetrics.from_link_metrics(link_metrics)}
    by_band = _build_band_link_metrics(state.slot_allocation, plan)
    metrics = {ALL_BANDS: SpectrumMetrics.from_link_metrics(_combine_bands(by_band, plan))}
    metrics.update(
        (band.name, SpectrumMetrics.from_link_metrics(values)) for band, values in zip(plan.bands, by_band)
    )
    return metrics


__all__ = ["ALL_BANDS", "SpectrumMetrics", "spectrum_metrics"]
