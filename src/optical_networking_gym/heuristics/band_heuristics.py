"""First-fit heuristics that choose the transmission band.

For every candidate path, and every modulation format from the most to the least
efficient, the heuristic goes through the bands in an order of preference and
takes the first start slot whose GSNR meets the threshold of the format, as in
[Sambo_2020_ProvisioningMultiBand]. The order is either fixed or, with
:data:`BEST_GSNR_FIRST`, set for each path and format by the GSNR of the first
free start slot of each band.

The GSNR is evaluated lazily, candidate by candidate, when the request analysis
does not hold it (``mask_mode=RESOURCE_ONLY``): on a multi-band grid this is much
faster than evaluating every start slot to build the action mask. Use it with
``enable_observation=False``, ``analysis_detail="resources"`` and
``modulations_to_consider`` equal to the number of formats; with fewer, only the
most efficient formats can be selected in that mask mode. With
``mask_mode=RESOURCE_AND_QOT`` the GSNR of the analysis is reused; the decision is
the same when all formats are considered.

Which order is best depends on the traffic, the topology and the launch powers.
C, L, S is the most common order in the literature, but filling the bands with
the best GSNR first leaves none for the lightpaths that need it:
[Sambo_2020_ProvisioningMultiBand] finds L before C better in a C+L system, and
[Jara_2025_MultibandElasticOptical] finds C, L, S, E the worst and E, S, L, C one
of the best of eight strategies.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING

import numpy as np

from optical_networking_gym.config.band_plan import Band
from optical_networking_gym.contracts.enums import MaskMode
from optical_networking_gym.runtime.action_codec import encode_action

from .runtime_heuristics import RuntimeHeuristicContext, build_runtime_heuristic_context

if TYPE_CHECKING:
    from optical_networking_gym.envs.optical_env import OpticalEnv
    from optical_networking_gym.runtime.simulator import Simulator

# ``band_order`` value that sorts the bands by GSNR for each path and format.
BEST_GSNR_FIRST = "best_gsnr"
DEFAULT_BAND_ORDER: tuple[str, ...] = ("C", "L", "S")


def _bands(context: RuntimeHeuristicContext) -> tuple[Band, ...]:
    """Bands of the scenario; the whole grid without a band plan."""
    plan = context.config.band_plan
    if plan is None:
        return (Band("grid", 0, context.config.num_spectrum_resources),)
    return plan.bands


def _ordered_bands(bands: tuple[Band, ...], order: Sequence[str]) -> tuple[Band, ...]:
    """Bands sorted by their position in ``order``. Names the plan does not have
    are skipped, and bands that are not listed come last, by frequency."""
    rank = {name: position for position, name in enumerate(order)}
    return tuple(sorted(bands, key=lambda band: (rank.get(band.name, len(rank)), band.slot_start)))


def _bands_by_gsnr(
    context: RuntimeHeuristicContext,
    path_index: int,
    modulation_offset: int,
    starts_by_band: dict[str, np.ndarray],
) -> list[str]:
    """Bands with a free start slot, by decreasing GSNR at the first one."""
    names = [name for name, starts in starts_by_band.items() if starts.size]
    first_starts = [int(starts_by_band[name][0]) for name in names]
    analysis = context.analysis
    if context.config.mask_mode is MaskMode.RESOURCE_ONLY:
        engine = context.simulator.qot_engine
        slots = int(analysis.required_slots_by_path_mod[path_index, modulation_offset])
        modulation = context.config.modulations[analysis.modulation_indices[modulation_offset]]
        margins = [
            summary.osnr_margin
            for summary in engine.summarize_candidates_at(
                state=context.state,
                service_id=context.request.service_id,
                path=analysis.paths[path_index],
                candidates=[(modulation, start, slots) for start in first_starts],
                launch_power=engine.launch_power_for(context.request),
            )
        ]
    else:
        margins = analysis.osnr_margin_by_start[path_index, modulation_offset, first_starts].tolist()
    return [name for _, name in sorted(zip(margins, names), key=lambda item: -item[0])]


def _first_feasible_start(
    context: RuntimeHeuristicContext, path_index: int, modulation_offset: int, starts: np.ndarray
) -> int | None:
    """First of the free ``starts`` that meets the QoT constraint, if any."""
    analysis = context.analysis
    if context.config.mask_mode is not MaskMode.RESOURCE_ONLY:
        feasible = starts[analysis.qot_valid_starts[path_index, modulation_offset, starts]]
        return int(feasible[0]) if feasible.size else None
    path = analysis.paths[path_index]
    modulation = context.config.modulations[analysis.modulation_indices[modulation_offset]]
    if context.config.qot_constraint == "DIST":
        return int(starts[0]) if path.length_km <= modulation.maximum_length else None
    engine = context.simulator.qot_engine
    return engine.first_feasible_start(
        state=context.state,
        service_id=context.request.service_id,
        path=path,
        modulation=modulation,
        service_num_slots=int(analysis.required_slots_by_path_mod[path_index, modulation_offset]),
        candidate_starts=starts,
        launch_power=engine.launch_power_for(context.request),
    )


def select_band_first_fit_decision(
    source: OpticalEnv | Simulator | RuntimeHeuristicContext,
    *,
    band_order: Sequence[str] | str = DEFAULT_BAND_ORDER,
) -> tuple[int, bool, bool]:
    """Band-aware first fit.

    Args:
        source: Environment, simulator or heuristic context.
        band_order: Band names from the most to the least preferred, or
            :data:`BEST_GSNR_FIRST`. Without a band plan the whole grid is one
            band and the order is irrelevant.

    Returns:
        ``(action, blocked_due_to_resources, blocked_due_to_qot)``. When no
        lightpath can be established the action is the rejection, and the cause
        is the QoT if some path and format had free slots.
    """
    if isinstance(band_order, str) and band_order != BEST_GSNR_FIRST:
        raise ValueError(f"band_order must be a sequence of band names or {BEST_GSNR_FIRST!r}")
    context = build_runtime_heuristic_context(source)
    analysis = context.analysis
    bands = _bands(context)
    if not isinstance(band_order, str):
        bands = _ordered_bands(bands, band_order)
    found_free_slots = False

    for path_index in range(len(analysis.paths)):
        for modulation_offset in range(len(analysis.modulation_indices)):
            free = analysis.resource_valid_starts[path_index, modulation_offset]
            starts_by_band = {band.name: np.flatnonzero(free[band.slots]) + band.slot_start for band in bands}
            if not any(starts.size for starts in starts_by_band.values()):
                continue
            found_free_slots = True
            names: Sequence[str] = tuple(starts_by_band)
            if isinstance(band_order, str):
                names = _bands_by_gsnr(context, path_index, modulation_offset, starts_by_band)
            for name in names:
                starts = starts_by_band[name]
                if not starts.size:
                    continue
                start = _first_feasible_start(context, path_index, modulation_offset, starts)
                if start is not None:
                    action = encode_action(
                        context.config,
                        path_index=path_index,
                        modulation_offset=modulation_offset,
                        initial_slot=start,
                    )
                    return action, False, False
    return context.reject_action, not found_free_slots, found_free_slots


def select_band_first_fit_action(
    source: OpticalEnv | Simulator | RuntimeHeuristicContext,
    *,
    band_order: Sequence[str] | str = DEFAULT_BAND_ORDER,
) -> int:
    """Action of :func:`select_band_first_fit_decision`."""
    action, _, _ = select_band_first_fit_decision(source, band_order=band_order)
    return action


__all__ = [
    "BEST_GSNR_FIRST",
    "DEFAULT_BAND_ORDER",
    "select_band_first_fit_action",
    "select_band_first_fit_decision",
]

# References
# [Jara_2025_MultibandElasticOptical] N. Jara, J. Bermudez, P. Morales, H. Pempelfort,
#     R. Olivares, and A. Leiva, "Multiband Elastic Optical Networks: Comprehensive
#     Insights into Band Resource Management," in Proc. Int. Conf. Optical Network Design
#     and Modeling (ONDM), 2025, doi: 10.23919/ONDM65745.2025.11029339.
# [Sambo_2020_ProvisioningMultiBand] N. Sambo, A. Ferrari, A. Napoli, N. Costa, J. Pedro,
#     B. Sommerkorn-Krombholz, P. Castoldi, and V. Curri, "Provisioning in Multi-Band
#     Optical Networks," J. Lightw. Technol., vol. 38, no. 9, pp. 2598-2605, 2020,
#     doi: 10.1109/JLT.2020.2983227.
